//! The one reading of a generation's tool-call text. Thoughts, calls and the spans of a call's values are read
//! here once, by the served dialect's own value ends (`tool_syntax.closerValueEnd`), so the open-call finder
//! and every think-tag pass agree on which text is structure and which is a call's payload.
const std = @import("std");
const builtin = @import("builtin");
const reply_tags = @import("reply_tags.zig");
const tool_syntax = @import("tool_syntax.zig");
const charge = reply_tags.charge;
const Next = reply_tags.Next;
const Spans = reply_tags.Spans;
const BARE_INVOKE = tool_syntax.BARE_INVOKE;
const FUNCTION_CALLS_TAG = tool_syntax.FUNCTION_CALLS_TAG;

const V16 = @Vector(16, u8);

inline fn maskOf16(v: @Vector(16, bool)) u16 {
    const raw: u16 = @bitCast(v);
    return if (comptime builtin.cpu.arch.endian() == .big) @bitReverse(raw) else raw;
}

/// One call dialect: the openers that may start a call, the closers that end it, and for a dialect whose opener
/// alone is prose, what the text from the opener on must hold for the parser to read a call there.
pub const Family = struct {
    openers: []const []const u8,
    closers: []const []const u8,
    /// Spellings that begin with an opener and are another dialect's closer.
    not_openers: []const []const u8 = &.{},
    reads_as_call: ?*const fn (text: []const u8, at: usize, scan: *Scan) bool = null,
    /// What the text after the opener must hold for the READING to open a call there, where the opener alone is markup
    /// to cut: `I could emit <tool_call> here` is prose to a reader and leaked markup to a cut.
    body_reads: ?*const fn (text: []const u8, at: usize, scan: *Scan) bool = null,
    /// Instead of `reads_as_call` when cutting leaked markup: a malformed opener (a dropped attribute quote) that the
    /// parser declined is still markup, so the cut reads looser than a call does.
    cut_reads: ?*const fn (text: []const u8, at: usize, scan: *Scan) bool = null,
    /// How the dialect writes a parameter value: a closer spelled inside one is the value's text, not the call's close.
    values: tool_syntax.ValueSpans,
    /// Holds calls of other families (`<｜DSML｜tool_calls>`, `<function_calls>`): they are read where they stand,
    /// and the container is a call of its own only when none follows.
    container: bool = false,
    /// A wrapper whose body is `<function=…>` is whole at the function's own close once the model ended the
    /// generation itself: the wrapper's close is optional then.
    body_closers: []const []const u8 = &.{},
    /// The opener is one added token on the models that teach it (`reply_tags.call_opener_tokens`): in the
    /// `.call_token` reading it opens a call only behind the lead `reply_tags.decodeReply` gives that token.
    token_opener: bool = false,
};

const hermes_closers = [_][]const u8{ "</tool_call>", "</tool_calls>", "</tool>", "</tool_request>", "</tool_requests>" };

/// Every dialect `parseToolCallsAs` reads.
pub const families = [_]Family{
    .{ .openers = &.{"<tool_call"}, .closers = &hermes_closers, .not_openers = &.{ "<tool_calls:opensource>", "<tool_call:opensource>" }, .body_reads = wrapperReadsAsCall, .cut_reads = wrapperOpenerShape, .values = .wrapper, .body_closers = &.{"</function>"}, .token_opener = true },
    .{ .openers = &.{ "<tool>", "<tool ", "<tool\t", "<tool\n", "<tool_request" }, .closers = &hermes_closers, .reads_as_call = genericToolTagReadsAsCall, .values = .wrapper, .body_closers = &.{"</function>"} },
    .{
        .openers = &.{ "<｜DSML｜tool_calls", "<｜DSML｜ tool_calls", "<｜DSML｜calls", "<｜DSML｜ calls", "<｜DSML｜function_calls", "<｜DSML｜ function_calls" },
        .closers = &.{ "</｜DSML｜tool_calls>", "</｜DSML｜ tool_calls>", "</｜DSML｜calls>", "</｜DSML｜ calls>", "</｜DSML｜function_calls>", "</｜DSML｜ function_calls>" },
        .values = .dsml,
        .container = true,
    },
    .{ .openers = &.{ "<｜DSML｜invoke", "<｜DSML｜ invoke" }, .closers = &.{ "</｜DSML｜invoke>", "</｜DSML｜ invoke>" }, .body_reads = dsmlInvokeReadsAsCall, .values = .dsml },
    .{ .openers = &.{FUNCTION_CALLS_TAG}, .closers = &.{"</function_calls>"}, .values = .invoke, .container = true },
    .{ .openers = &.{BARE_INVOKE.invoke}, .closers = &.{BARE_INVOKE.invoke_close}, .reads_as_call = invokeReadsAsCall, .values = .invoke },
    .{ .openers = &.{"<function="}, .closers = &.{"</function>"}, .reads_as_call = functionReadsAsCall, .values = .function_tag },
    // `:opensource` wrapper: `arg_key` calls in a `<tool_calls:opensource>` wrapper, or `<tool_call:opensource>` where a pack
    // decodes no plain one. Hermes' `<tool_call` opener gives these up (`not_openers`).
    .{ .openers = &.{ "<tool_calls:opensource>", "<tool_call:opensource>" }, .closers = &.{ "</tool_call:opensource>", "</tool_call>" }, .body_reads = wrapperReadsAsCall, .values = .wrapper, .token_opener = true },
    // Mistral 5 / Tekken v15: `[TOOL_CALLS]NAME([CALL_ID]ID)?[ARGS]{...}` (no closing tag; ends at the balanced JSON object).
    .{ .openers = &.{tool_syntax.MISTRAL_CALL_OPEN}, .closers = &.{}, .body_reads = mistralReadsAsCall, .cut_reads = mistralReadsAsCall, .values = .mistral, .token_opener = true },
};

const mistral_family: *const Family = &families[families.len - 1];

const MistralShape = enum { none, wait, call };

fn mistralReadsAsCall(text: []const u8, at: usize, scan: *Scan) bool {
    return mistralShape(text, at, scan) == .call;
}

/// A name alone may still turn out to be prose. Only a delimiter or a trusted
/// opener token settles the cut before the reply ends.
fn mistralShape(text: []const u8, at: usize, scan: *Scan) MistralShape {
    if (!scan.strict and scan.reading == .call_token) return .call;
    const tail = text[at..];
    if (tail.len <= tool_syntax.MISTRAL_CALL_OPEN.len) return if (scan.complete) .call else .wait;
    const body = std.mem.trimStart(u8, tail[tool_syntax.MISTRAL_CALL_OPEN.len..], " \t\r\n");
    if (body.len == 0) return if (scan.complete) .call else .wait;
    var name: usize = 0;
    while (name < body.len and tool_syntax.isMistralNameByte(body[name])) name += 1;
    if (name == 0) return .none;
    const after = std.mem.trimStart(u8, body[name..], " \t\r\n");
    if (after.len == 0) return if (scan.complete) .call else .wait;
    if (std.mem.startsWith(u8, after, tool_syntax.MISTRAL_ARGS_OPEN) or std.mem.startsWith(u8, after, tool_syntax.MISTRAL_CALL_ID)) return .call;
    if (!scan.complete and after[0] == '[' and
        (std.mem.startsWith(u8, tool_syntax.MISTRAL_ARGS_OPEN, after) or std.mem.startsWith(u8, tool_syntax.MISTRAL_CALL_ID, after))) return .wait;
    return .none;
}

/// How many bytes of a tag's lead stand before the opener of `f` at `at`, or null when the reading takes that opener
/// only as the model's token and plain pieces spell this one.
fn leadBefore(reading: reply_tags.Reading, f: *const Family, text: []const u8, at: usize) ?usize {
    if (reading != .call_token or !f.token_opener) return 0;
    const lead = reply_tags.leadLenBefore(text, at);
    return if (lead > 0) lead else null;
}

/// Whether `<tool_call` at `at` has a valid wrapper-tag continuation (`>`, whitespace, `s` + `>`/ws/`:`, or `:`),
/// rejecting non-opener spellings such as Gemma's `<tool_call|>` or prose `<tool_callfoo>`.
/// While streaming (`!scan.complete`), a bare `<tool_call` or `<tool_calls` at the buffer end waits for its next byte.
fn wrapperOpenerShape(text: []const u8, at: usize, scan: *Scan) bool {
    const tail = text[at..];
    const open = "<tool_call";
    if (tail.len <= open.len) return scan.complete;
    return switch (tail[open.len]) {
        '>', ' ', '\t', '\n', '\r', ':' => true,
        's' => if (tail.len <= open.len + 1) scan.complete else switch (tail[open.len + 1]) {
            '>', ' ', '\t', '\n', '\r', ':' => true,
            else => false,
        },
        else => false,
    };
}

/// A bare `<tool_call>` opens a call when a JSON object, a tag or a tool name followed by its first argument tag
/// leads its body, or the text stops there: `I could emit <tool_call> here` is prose, and so is a mention followed
/// by another opener. Another spelling (`<tool_call name=`, `<tool_calls>`) is a call.
fn wrapperReadsAsCall(text: []const u8, at: usize, _: *Scan) bool {
    const tail = text[at..];
    const open = "<tool_call";
    if (tail.len <= open.len) return true;
    if (tail[open.len] != '>') {
        return switch (tail[open.len]) {
            ' ', '\t', '\n', '\r', ':' => true,
            's' => if (tail.len <= open.len + 1) true else switch (tail[open.len + 1]) {
                '>', ' ', '\t', '\n', '\r', ':' => true,
                else => false,
            },
            else => false,
        };
    }
    const body = std.mem.trimStart(u8, tail[open.len + 1 ..], " \t\r\n");
    if (body.len == 0 or body[0] == '{') return true;
    if (body[0] == '<') return !(std.mem.startsWith(u8, body, "<tool_call") or std.mem.startsWith(u8, body, "<\u{ff5c}DSML"));
    var name: usize = 0;
    while (name < body.len and (std.ascii.isAlphanumeric(body[name]) or body[name] == '_' or body[name] == '-' or body[name] == '.')) name += 1;
    const after = std.mem.trimStart(u8, body[name..], " \t\r\n");
    return name > 0 and (after.len == 0 or std.mem.startsWith(u8, after, "<arg_") or std.mem.startsWith(u8, after, "</"));
}

/// `<tool name="x">{…`, `<tool>{"name":…` and `<tool_request>{…`: the tag's `>` opens a body that is a JSON object or Hermes' function tag.
/// A self-closing `<tool …/>` is a whole call, never an open one.
fn genericToolTagReadsAsCall(text: []const u8, at: usize, _: *Scan) bool {
    const tail = text[at..];
    const gt = std.mem.indexOfScalar(u8, tail[0..@min(tail.len, 256)], '>') orelse return false;
    if (tail[gt - 1] == '/') return false;
    const body = std.mem.trimStart(u8, tail[gt + 1 ..], " \t\n\r");
    if (std.mem.startsWith(u8, body, "{")) return std.mem.startsWith(u8, std.mem.trimStart(u8, body[1..], " \t\n\r"), "\"");
    return std.mem.startsWith(u8, body, "<function=");
}

/// `<｜DSML｜invoke name="x">` with a parameter or its close before the next invoke, or with the text stopping inside
/// it: a mention of the opener in prose has neither.
fn dsmlInvokeReadsAsCall(text: []const u8, at: usize, scan: *Scan) bool {
    const tail = text[at..];
    const gt = std.mem.indexOfScalar(u8, tail[0..@min(tail.len, 512)], '>') orelse return tail.len < 512;
    if ((tool_syntax.dsmlAttr(tail[0..gt], "name") orelse return false).len == 0) return false;
    const from = at + gt + 1;
    const next = earliestOf(scan.dsml_invoke.find(text, from), scan.dsml_invoke_spaced.find(text, from)) orelse return true;
    const own = text[from..next];
    return std.mem.indexOf(u8, own, "<｜DSML｜parameter") != null or std.mem.indexOf(u8, own, "<｜DSML｜ parameter") != null or
        std.mem.indexOf(u8, own, "</｜DSML｜invoke>") != null or std.mem.indexOf(u8, own, "</｜DSML｜ invoke>") != null;
}

/// `<invoke name="x">` with a `<parameter ` of its own before the next `<invoke`: the opener alone is prose.
fn invokeReadsAsCall(text: []const u8, at: usize, _: *Scan) bool {
    const tail = text[at..];
    const after = BARE_INVOKE.invoke.len;
    if (tail.len <= after or !std.ascii.isWhitespace(tail[after])) return false;
    const name = tool_syntax.dsmlAttr(tail[after..@min(tail.len, after + 512)], "name") orelse return false;
    if (name.len == 0) return false;
    const own = tail[after .. std.mem.indexOfPos(u8, tail, after, BARE_INVOKE.invoke) orelse tail.len];
    charge(own.len);
    return std.mem.indexOf(u8, own, BARE_INVOKE.param ++ " ") != null or std.mem.indexOf(u8, own, BARE_INVOKE.invoke_close) != null;
}

/// Hermes' bare `<function=x>` with a `<parameter=`: the opener alone is prose.
fn functionReadsAsCall(text: []const u8, at: usize, scan: *Scan) bool {
    const after = at + "<function=".len;
    return after < text.len and scan.parameter_eq.find(text, after) != null;
}

/// Whether the text at `at`, which starts with an opener of `f`, opens a call there: no other dialect's closer, and the
/// dialect's own reading accepts it.
fn opensCall(f: *const Family, text: []const u8, at: usize, scan: *Scan) bool {
    if (scan.strict or !scan.reading.readsChannel()) for (f.not_openers) |n| if (std.mem.startsWith(u8, text[at..], n)) return false;
    if (!scan.strict) if (f.cut_reads) |reads| return reads(text, at, scan);
    if (f.reads_as_call) |reads| return reads(text, at, scan);
    if (scan.strict) if (f.body_reads) |reads| return reads(text, at, scan);
    return true;
}

/// A call opener found in a text.
pub const Opener = struct {
    /// Where the opener's `<` stands, and the spelling's length.
    at: usize,
    len: usize,
    family: *const Family,
    /// Bytes of the token's lead before `at`: the markup starts there.
    lead: usize = 0,
};

/// Every distinct closer spelling a family ends a call with.
const closer_spellings = blk: {
    var all: [32][]const u8 = undefined;
    var n: usize = 0;
    for (families) |f| for ([_][]const []const u8{ f.closers, f.body_closers }) |list| for (list) |c| {
        var seen = false;
        for (all[0..n]) |x| seen = seen or std.mem.eql(u8, x, c);
        if (!seen) {
            all[n] = c;
            n += 1;
        }
    };
    break :blk all[0..n].*;
};

const opener_count = blk: {
    var n: usize = 0;
    for (families) |f| n += f.openers.len;
    break :blk n;
};

const OpenerEntry = struct { spelling: []const u8, family: *const Family };

/// Every opener spelling with its family, in the order the families list them: the first that matches at a byte wins.
const opener_table = blk: {
    var t: [opener_count]OpenerEntry = undefined;
    var k: usize = 0;
    for (&families) |*f| for (f.openers) |o| {
        t[k] = .{ .spelling = o, .family = f };
        k += 1;
    };
    break :blk t;
};

fn openersWithSecondByte(comptime b: u8) []const OpenerEntry {
    comptime {
        var n: usize = 0;
        for (opener_table) |o| {
            if (o.spelling.len >= 2 and o.spelling[0] == '<' and o.spelling[1] == b) n += 1;
        }
        var out: [n]OpenerEntry = undefined;
        var k: usize = 0;
        for (opener_table) |o| {
            if (o.spelling.len >= 2 and o.spelling[0] == '<' and o.spelling[1] == b) {
                out[k] = o;
                k += 1;
            }
        }
        const final = out;
        return &final;
    }
}

comptime {
    for (opener_table) |o| {
        if (o.spelling.len < 2) @compileError("opener too short: " ++ o.spelling);
        if (o.spelling[0] == '[') {
            if (!std.mem.eql(u8, o.spelling, tool_syntax.MISTRAL_CALL_OPEN)) @compileError("'[' opener must be [TOOL_CALLS]: " ++ o.spelling);
            continue;
        }
        if (o.spelling[0] != '<') @compileError("opener must start with '<' or '[': " ++ o.spelling);
        switch (o.spelling[1]) {
            't' => if (!std.mem.startsWith(u8, o.spelling, "<tool")) @compileError("'t' opener must start with '<tool': " ++ o.spelling),
            0xef => if (!std.mem.startsWith(u8, o.spelling, "<｜DSML｜")) @compileError("0xef opener must start with '<｜DSML｜': " ++ o.spelling),
            'f', 'i' => {},
            else => @compileError("opener_table has unexpected 2nd byte: " ++ o.spelling),
        }
    }
    std.debug.assert(lone_markup.len == 2);
    std.debug.assert(std.mem.eql(u8, lone_markup[0], "<｜DSML｜"));
    std.debug.assert(std.mem.eql(u8, lone_markup[1], "</｜DSML｜"));
}

/// What reading one text keeps forward, so the read is linear in the text: where each opener spelling and each needle
/// an opener's reading looks for next stands, and which inline code span a byte falls in.
pub const Scan = struct {
    lt: Next = .{ .needle = "<" },
    lbracket: Next = .{ .needle = tool_syntax.MISTRAL_CALL_OPEN },
    gt: Next = .{ .needle = ">" },
    closers: [closer_spellings.len]Next,
    opensource_container_close: Next = .{ .needle = "</tool_calls:opensource>" },
    xml_tool_close: Next = .{ .needle = "</tool_" },
    arg_value: Next = .{ .needle = "<arg_value" },
    parameter_eq: Next = .{ .needle = "<parameter=" },
    call_tag: Next = .{ .needle = "<tool_call" },
    dsml_invoke: Next = .{ .needle = "<｜DSML｜invoke" },
    dsml_invoke_spaced: Next = .{ .needle = "<｜DSML｜ invoke" },
    spans: Spans = .{},
    /// Reading a text for calls (the default) or looking for leaked markup to cut: the cut takes an opener alone as
    /// markup, quoted in a code span or not, whatever follows it.
    strict: bool = true,
    /// False while streaming (`MarkupCut.sendable`): an incomplete opener at the buffer end (`<function`) waits rather
    /// than committing an irreversible cut before its next byte arrives.
    complete: bool = true,
    /// Which openers the text's reading takes (`leadBefore`).
    reading: reply_tags.Reading,

    pub fn init(reading: reply_tags.Reading) Scan {
        var scan: Scan = .{ .closers = undefined, .reading = reading };
        for (closer_spellings, 0..) |c, i| scan.closers[i] = .{ .needle = c };
        return scan;
    }

    fn closer(self: *Scan, spelling: []const u8) *Next {
        for (&self.closers) |*n| if (std.mem.eql(u8, n.needle, spelling)) return n;
        unreachable;
    }

    fn quoted(self: *Scan, text: []const u8, at: usize) bool {
        return self.spans.read(text, at, true) == .inside;
    }
};

/// Check whether a call opener starts strictly at byte offset `at` (which must hold `'<'` or `'['`).
/// Dispatches via a comptime-derived 2nd-byte `switch` so non-tool `<` bytes reject in O(1).
fn openerAt(text: []const u8, at: usize, scan: *Scan) ?Opener {
    if (at + 1 >= text.len) return null;
    if (text[at] == '[') {
        if (!std.mem.startsWith(u8, text[at..], tool_syntax.MISTRAL_CALL_OPEN)) return null;
        const lead = leadBefore(scan.reading, mistral_family, text, at) orelse return null;
        if (opensCall(mistral_family, text, at, scan)) {
            return .{ .at = at, .len = tool_syntax.MISTRAL_CALL_OPEN.len, .family = mistral_family, .lead = lead };
        }
        return null;
    }
    if (text[at] != '<') return null;
    const b1 = text[at + 1];
    const bucket: []const OpenerEntry = switch (b1) {
        't' => blk: {
            if (!std.mem.startsWith(u8, text[at..], "<tool")) return null;
            break :blk comptime openersWithSecondByte('t');
        },
        0xef => blk: {
            if (!std.mem.startsWith(u8, text[at..], "<｜DSML｜")) return null;
            break :blk comptime openersWithSecondByte(0xef);
        },
        'f' => comptime openersWithSecondByte('f'),
        'i' => comptime openersWithSecondByte('i'),
        else => return null,
    };
    for (bucket) |o| {
        if (!std.mem.startsWith(u8, text[at..], o.spelling)) continue;
        const lead = leadBefore(scan.reading, o.family, text, at) orelse continue;
        if (opensCall(o.family, text, at, scan)) return .{ .at = at, .len = o.spelling.len, .family = o.family, .lead = lead };
    }
    return null;
}

fn nextCandidate(text: []const u8, p: usize, scan: *Scan) ?usize {
    const lt = scan.lt.find(text, p);
    // `[TOOL_CALLS]` contains no `<`, so any match starting before `a` fits wholly inside `text[0..a]`.
    // Bounding `lbracket` by `a` keeps prefix queries (`firstOutsideCalls`, `markupScanIn`) strictly O(a).
    const lb = if (lt) |a| scan.lbracket.findBefore(text, p, a) else scan.lbracket.find(text, p);
    if (lt) |a| return if (lb) |b| @min(a, b) else a;
    return lb;
}

/// The first call opener at or after `from`.
pub fn nextOpener(text: []const u8, from: usize, scan: *Scan) ?Opener {
    var p = from;
    while (nextCandidate(text, p, scan)) |at| : (p = at + 1) {
        if (openerAt(text, at, scan)) |o| return o;
    }
    return null;
}

/// Where a call ends: just past its closer, or, for a call that lost a close, where the next
/// call opens.
const End = struct { at: usize, lost: bool = false };

/// Where the call of `f` that opens at `at` ends: its first closer outside every parameter value, as the parser
/// ends it. A closer a value is still open at, that the next call's opener follows, belongs to a call that lost
/// its value's close: the value never runs across a call. Null when the text stops before an end. `model_ended`
/// is the model's own end of the generation: a wrapper whose function closed is whole then.
fn callEnd(f: *const Family, text: []const u8, at: usize, model_ended: bool, scan: *Scan) ?End {
    if (f.values == .mistral) {
        const span = tool_syntax.mistralCallSpan(text, at);
        if (span) |s| if (s.end) |end| return .{ .at = end };
        const p_start = if (span) |s| s.args_start else at + tool_syntax.MISTRAL_CALL_OPEN.len;
        if (span != null and p_start < text.len and text[p_start] == '{') {
            var in_string = false;
            var escape = false;
            var i = p_start;
            while (i < text.len) {
                if (in_string) {
                    if (escape) {
                        escape = false;
                        i += 1;
                        continue;
                    }
                    const next = std.mem.indexOfAnyPos(u8, text, i, "\"\\") orelse return null;
                    i = next + 1;
                    if (text[next] == '\\') escape = true else in_string = false;
                    continue;
                }
                const next = std.mem.indexOfAnyPos(u8, text, i, "\"[") orelse return null;
                if (text[next] == '"') {
                    in_string = true;
                    i = next + 1;
                    continue;
                }
                if (openerAt(text, next, scan)) |o| return .{ .at = o.at - o.lead, .lost = true };
                i = next + 1;
            }
            return null;
        }
        var p = p_start;
        while (scan.lbracket.find(text, p)) |cand| : (p = cand + 1) {
            if (openerAt(text, cand, scan)) |o| return .{ .at = o.at - o.lead, .lost = true };
        }
        return null;
    }
    const best = callClosedBefore(f, text, at, text.len, model_ended, scan);
    if (f.values == .wrapper) {
        if (nextArgCallOpener(text, at, if (best) |b| b.at else text.len, scan)) |next| return .{ .at = next, .lost = true };
    }
    return best;
}

/// First real closer of `f` (`f.closers` or `f.body_closers`) that ends at or before `max_end`.
/// Uses `scan`'s forward-cached `Next` cursors bounded to `max_end` so scanning many quoted openers in one long span stays linear.
fn callClosedBefore(f: *const Family, text: []const u8, at: usize, max_end: usize, model_ended: bool, scan: *Scan) ?End {
    if (f.values == .mistral) {
        const end = tool_syntax.mistralCallEnd(text, at) orelse return null;
        return if (end <= max_end) .{ .at = end } else null;
    }
    var best: ?End = null;
    for (f.closers) |c| best = earlierEnd(best, firstEndBefore(f, text, at, c, max_end, best, scan));
    if (model_ended and f.body_closers.len > 0 and bodyIsFunction(text, at)) {
        for (f.body_closers) |c| best = earlierEnd(best, firstEndBefore(f, text, at, c, max_end, best, scan));
    }
    return best;
}

/// Where the `<arg_key>` call that opens at `at` stops because another call with arguments opens before `limit`,
/// whether a value is still open there or the call only lost its own close: a call never runs across a call. A call
/// that spells no `<arg_key>` (`<tool_call>x</tool_call>`) in its value does not end it. The `:opensource` wrapper ends at its
/// second call: its first stands in its body.
fn nextArgCallOpener(text: []const u8, at: usize, limit: usize, scan: *Scan) ?usize {
    const body = argKeysBody(text, at) orelse return null;
    var p = at + 1;
    while (scan.call_tag.findBefore(text, p, limit)) |q| : (p = q + 1) {
        if (q >= limit) return null;
        const start = q - (leadBefore(scan.reading, &families[0], text, q) orelse continue);
        if (start != body and opensArgKeyCall(text, q)) return start;
    }
    return null;
}

/// Where the body of the call that opens at `at` starts when it is an `<arg_key>` body or `:opensource` wrapper around
/// calls, not a JSON object or Hermes' function tag.
fn argKeysBody(text: []const u8, at: usize) ?usize {
    const gt = std.mem.indexOfScalarPos(u8, text, at, '>') orelse return null;
    charge(gt - at);
    const body = skipSpace(text, gt + 1);
    const rest = text[body..];
    return if (std.mem.startsWith(u8, rest, "{") or std.mem.startsWith(u8, rest, "<function=")) null else body;
}

/// `<tool_call>NAME<arg_key` at `q`: a call that carries an argument.
fn opensArgKeyCall(text: []const u8, q: usize) bool {
    var i = q + (reply_tags.callTagLenAt(text[q..], "<tool_call") orelse return false);
    i = skipSpace(text, i);
    const name_at = i;
    while (i < text.len and (std.ascii.isAlphanumeric(text[i]) or text[i] == '_' or text[i] == '-' or text[i] == '.')) i += 1;
    return i > name_at and std.mem.startsWith(u8, text[skipSpace(text, i)..], "<arg_key");
}

fn earliestOf(a: ?usize, b: ?usize) ?usize {
    const x = a orelse return b;
    const y = b orelse return a;
    return @min(x, y);
}

fn earlierEnd(a: ?End, b: ?End) ?End {
    const x = a orelse return b;
    const y = b orelse return a;
    return if (y.at < x.at) y else x;
}

/// The first end of the call at `at` that `closer` makes at or before `max_end`, unless `best` ends it sooner. A closer
/// a value spells is skipped with the rest of that value (`closerValueEnd`): the value is judged once, however many
/// closers it spells.
fn firstEndBefore(f: *const Family, text: []const u8, at: usize, closer: []const u8, max_end: usize, best: ?End, scan: *Scan) ?End {
    const limit = if (best) |b| @min(b.at, max_end) else max_end;
    const next = scan.closer(closer);
    const exact = valueQuotesAreExact(f, text, at);
    var closer_cursor = tool_syntax.CloserCursor.init(scan.reading, f.values, text, at);
    var p = at;
    var prev_c = at;
    var inside_until: usize = 0;
    while (next.findBefore(text, p, limit)) |c| {
        if (c + closer.len > limit) return null;
        p = c + 1;
        if (c >= inside_until) {
            charge(c -| prev_c);
            prev_c = c;
            inside_until = closer_cursor.valueEndAt(text, c) orelse return .{ .at = c + closer.len };
            charge(@min(inside_until, text.len) -| c);
        }
        if (exact) {
            p = @max(p, inside_until);
        } else if (nextCallAfterClosers(f, text, c + closer.len, scan)) |after| {
            return if (after <= limit) .{ .at = after, .lost = true } else null;
        }
    }
    return null;
}

/// Whether a value of the call at `at` ends where its quotes say (a JSON string): such a value
/// is never judged by the call that follows it.
fn valueQuotesAreExact(f: *const Family, text: []const u8, at: usize) bool {
    return switch (f.values) {
        .wrapper => blk: {
            const gt = std.mem.indexOfScalarPos(u8, text, at, '>') orelse break :blk false;
            charge(gt - at);
            break :blk std.mem.startsWith(u8, std.mem.trimStart(u8, text[gt + 1 ..], " \t\r\n"), "{");
        },
        else => false,
    };
}

/// Where the next call opens when only whitespace and closers of `f` stand between `from` and it.
fn nextCallAfterClosers(f: *const Family, text: []const u8, from: usize, scan: *Scan) ?usize {
    var p = skipSpace(text, from);
    while (closerAt(f, text, p)) |c| p = skipSpace(text, p + c.len);
    const at = p + reply_tags.leadLenAt(text, p);
    for (&families) |*g| {
        if (g.values != f.values) continue;
        if (scan.reading == .call_token and f.token_opener and !g.token_opener) continue;
        for (g.openers) |o| {
            if (!std.mem.startsWith(u8, text[at..], o)) continue;
            if ((leadBefore(scan.reading, g, text, at) orelse continue) != at - p) continue;
            if (opensCall(g, text, at, scan)) return p;
        }
    }
    return null;
}

fn closerAt(f: *const Family, text: []const u8, p: usize) ?[]const u8 {
    for (f.closers) |c| if (std.mem.startsWith(u8, text[p..], c)) return c;
    for (f.body_closers) |c| if (std.mem.startsWith(u8, text[p..], c)) return c;
    return null;
}

fn skipSpace(text: []const u8, from: usize) usize {
    var i = from;
    while (i < text.len and std.ascii.isWhitespace(text[i])) i += 1;
    return i;
}

/// Whether the wrapper that opens at `at` carries Hermes' `<function=` body.
fn bodyIsFunction(text: []const u8, at: usize) bool {
    const gt = std.mem.indexOfScalarPos(u8, text, at, '>') orelse return false;
    charge(gt - at);
    return std.mem.startsWith(u8, std.mem.trimStart(u8, text[gt + 1 ..], " \t\r\n"), "<function=");
}

/// A call of the text and where it ends (null: the text stops inside it).
/// `lost`: the call lost the close of its last value, so it ends where the next call opens.
pub const Call = struct {
    /// Where the call's markup starts (the lead of a token opener included) and how long its opener runs from there.
    start: usize,
    open_len: usize,
    end: ?usize,
    lost: bool = false,
    family: *const Family,
};

pub const ThinkOpen = struct { pos: usize, after: usize, is_think_style: bool };

/// Earliest think/thought opener at or after `from` (either tag family).
pub fn nextThinkOpen(reading: reply_tags.Reading, text: []const u8, from: usize) ?ThinkOpen {
    var tags: reply_tags.Tags = .{ .reading = reading };
    return nextThinkOpenIn(&tags, text, from);
}

/// `nextThinkOpen` over the searches `tags` keeps for this text.
pub fn nextThinkOpenIn(tags: *reply_tags.Tags, text: []const u8, from: usize) ?ThinkOpen {
    var scan = Scan.init(tags.reading);
    var thought_open = ThoughtOpenCursor.init(tags.reading, tags.opened);
    return nextThinkOpenInWith(tags, text, from, &scan, &thought_open);
}

fn nextThinkOpenInWith(tags: *reply_tags.Tags, text: []const u8, from: usize, scan: *Scan, thought_open: *ThoughtOpenCursor) ?ThinkOpen {
    const chan = if (firstOutsideCallsWith(text, from, true, tags, .channel_thought, scan, thought_open)) |c| c.pos else null;
    const think = firstOutsideCallsWith(text, from, true, tags, .think_open, scan, thought_open);
    if (chan == null and think == null) return null;
    if (think == null or (chan != null and chan.? < think.?.pos)) {
        return .{ .pos = chan.?, .after = chan.? + "<|channel>thought".len, .is_think_style = false };
    }
    return .{ .pos = think.?.pos, .after = think.?.pos + think.?.len, .is_think_style = true };
}

/// The calls of a text, in order, outside every thought that closed. A thought still open at the end of the text
/// holds calls as the rest of the text does; the one the prompt opened ends at its first close.
pub const Reader = struct {
    text: []const u8,
    pos: usize = 0,
    started: bool = false,
    model_ended: bool,
    scan: Scan,
    outside_scan: Scan,
    thought_open: ThoughtOpenCursor,
    tags: reply_tags.Tags,
    /// The first thought opener at or after `think_from`, asked once and kept while the reading stands between the two.
    think: ?ThinkOpen = null,
    think_from: usize = 0,
    think_known: bool = false,

    pub fn init(reading: reply_tags.Reading, text: []const u8, model_ended: bool) Reader {
        return .{
            .text = text,
            .model_ended = model_ended,
            .scan = Scan.init(reading),
            .outside_scan = Scan.init(reading),
            .thought_open = ThoughtOpenCursor.init(reading, false),
            .tags = .{ .reading = reading },
        };
    }

    /// `init` for a text that starts inside a thought the prompt opened when `opened`.
    pub fn initIn(reading: reply_tags.Reading, opened: bool, text: []const u8, model_ended: bool) Reader {
        var r = init(reading, text, model_ended);
        r.tags.opened = opened;
        r.thought_open.opened = opened;
        return r;
    }

    /// Where the thought the text starts with ends, or 0: the calls of the text stand after it.
    pub fn leadingThought(self: *Reader) usize {
        if (!self.started) {
            self.started = true;
            if (leadingThoughtEndWith(self.text, self.model_ended, &self.tags, &self.outside_scan, &self.thought_open)) |end| self.pos = end;
        }
        return self.pos;
    }

    /// The first thought opener at or after the reading's place that no call spans. A thought is found once for the calls
    /// the reading steps over on its way to it, never once per call.
    fn thinkOpen(self: *Reader) ?ThinkOpen {
        const stale = !self.think_known or self.pos < self.think_from or (if (self.think) |t| self.pos > t.pos else false);
        if (stale) {
            self.think = nextThinkOpenInWith(&self.tags, self.text, self.pos, &self.outside_scan, &self.thought_open);
            self.think_from = self.pos;
            self.think_known = true;
        }
        return self.think;
    }

    pub fn next(self: *Reader) ?Call {
        if (!self.started) {
            self.started = true;
            if (leadingThoughtEndWith(self.text, self.model_ended, &self.tags, &self.outside_scan, &self.thought_open)) |end| self.pos = end;
        }
        while (true) {
            const opener = nextOpener(self.text, self.pos, &self.scan);
            if (self.thinkOpen()) |t| {
                if (opener == null or t.pos < opener.?.at) {
                    const style: Style = if (t.is_think_style) .think else .channel;
                    self.pos = if (thoughtCloseWith(self.text, t.after, self.model_ended, style, &self.tags, &self.outside_scan, &self.thought_open)) |c| c.pos + c.len else t.after;
                    continue;
                }
            }
            const o = opener orelse return null;
            switch (readAt(self.text, o, self.model_ended, &self.scan)) {
                .call => |c| {
                    self.pos = c.end orelse self.text.len;
                    return c;
                },
                .enter => self.pos = o.at + o.len,
                .mention => self.pos = o.at + o.len,
            }
        }
    }
};

const Step = union(enum) {
    call: Call,
    /// A container with calls inside: they are read where they stand.
    enter,
    /// An opener quoted in an inline code span that no closer follows: a model explaining its format, not a call.
    mention,
};

/// What the opener `o` starts, read as the parser reads it. Only an unfinished call quoted in a code span is a mention:
/// a call that ends is a call wherever it is written.
fn readAt(text: []const u8, o: Opener, model_ended: bool, scan: *Scan) Step {
    const end = callEnd(o.family, text, o.at, model_ended, scan);
    if (o.family.container) {
        const inner = nextOpener(text, o.at + o.len, scan);
        const whole = end != null or model_ended;
        if (inner != null and whole and (end == null or inner.?.at < end.?.at)) return .enter;
    }
    if (end == null and scan.strict and scan.quoted(text, o.at)) return .mention;
    return .{ .call = .{ .start = o.at - o.lead, .open_len = o.len + o.lead, .end = if (end) |e| e.at else null, .lost = if (end) |e| e.lost else false, .family = o.family } };
}

/// The first call of the text at or after `from`, read as `Reader` reads it but with no thought skipped.
fn nextCall(text: []const u8, from: usize, model_ended: bool, scan: *Scan) ?Call {
    var pos = from;
    while (nextOpener(text, pos, scan)) |o| switch (readAt(text, o, model_ended, scan)) {
        .call => |c| return c,
        .enter, .mention => pos = o.at + o.len,
    };
    return null;
}

/// A call the generation did not finish: it stops inside the call, or lost the close of its last value.
pub const Defect = struct { start: usize, end: usize };

/// The unfinished calls of the text, in order: the parser reads the text without them and the reply names the first.
pub fn defects(reading: reply_tags.Reading, opened: bool, allocator: std.mem.Allocator, text: []const u8, model_ended: bool) ![]Defect {
    var out = std.ArrayList(Defect).empty;
    errdefer out.deinit(allocator);
    var reader = Reader.initIn(reading, opened, text, model_ended);
    while (reader.next()) |c| {
        if (c.end == null) try out.append(allocator, .{ .start = c.start, .end = text.len });
        if (c.lost) try out.append(allocator, .{ .start = c.start, .end = c.end.? });
    }
    return out.toOwnedSlice(allocator);
}

const Style = enum { any, think, channel };

/// The first `tag` at or after `from` that no call's value holds: a think or channel tag inside a call is the call's
/// payload, wherever its closer stands.
pub fn outsideCalls(reading: reply_tags.Reading, opened: bool, text: []const u8, from: usize, tag: reply_tags.Tag) ?reply_tags.TagAt {
    var tags: reply_tags.Tags = .{ .reading = reading, .opened = opened };
    return firstOutsideCalls(text, from, true, &tags, tag);
}

/// A thought's close at or after `from` that no call spans: a call that opens before it and ends after it holds it
/// as payload, and so does a call the text stops inside unless a thought is open where it starts: that thought's text may
/// mention an opener.
fn thoughtCloseWith(text: []const u8, from: usize, model_ended: bool, style: Style, tags: *reply_tags.Tags, scan: *Scan, thought_open: *ThoughtOpenCursor) ?reply_tags.TagAt {
    const think = if (style == .channel) null else firstOutsideCallsWith(text, from, model_ended, tags, .think_close, scan, thought_open);
    const channel = if (style == .think) null else firstOutsideCallsWith(text, from, model_ended, tags, .channel_close, scan, thought_open);
    const t = think orelse return channel;
    const c = channel orelse return t;
    return if (c.pos < t.pos) c else t;
}

/// The first `tag` of `tags` (the searches of this one text) at or after `from` that no call spans: a call that opens
/// before it and ends after it holds it as payload.
pub fn firstOutsideCalls(text: []const u8, from: usize, model_ended: bool, tags: *reply_tags.Tags, tag: reply_tags.Tag) ?reply_tags.TagAt {
    var scan = Scan.init(tags.reading);
    var thought_open = ThoughtOpenCursor.init(tags.reading, tags.opened);
    return firstOutsideCallsWith(text, from, model_ended, tags, tag, &scan, &thought_open);
}

/// `firstOutsideCalls` reusing caller-persisted `scan` and `thought_open` cursors so walking multiple thought blocks
/// across one text stays O(N) total.
pub fn firstOutsideCallsWith(
    text: []const u8,
    from: usize,
    model_ended: bool,
    tags: *reply_tags.Tags,
    tag: reply_tags.Tag,
    scan: *Scan,
    thought_open: *ThoughtOpenCursor,
) ?reply_tags.TagAt {
    var i = from;
    var q = from;
    while (tags.find(tag, text, i)) |m| {
        while (true) {
            const c = nextCall(text, q, model_ended, scan) orelse return m;
            if (c.start >= m.pos) return m;
            const end = c.end orelse {
                // A thought's own text may mention an opener; a call cut outside any thought holds every tag after it.
                if (!thought_open.isOpenAt(text, c.start)) return null;
                q = c.start + c.open_len;
                continue;
            };
            if (end > m.pos) {
                // Where think tags are tokens the parse decides inside a thought: a call that opens in one ends before
                // its close or is the thought's text, so an opener the thought mentions never takes the close.
                if (tags.reading != .text and thought_open.isOpenAt(text, c.start)) {
                    q = c.start + c.open_len;
                    continue;
                }
                q = end;
                i = end;
                break;
            }
            q = end;
        }
    }
    return null;
}

/// Monotonic forward cursor answering whether a thought has opened and not closed by rising `at` positions,
/// by the tags alone (`opened`: the text starts inside one). Keeps open/close `Tags` separate so `Spans`
/// never rewinds across alternating lookaheads, guaranteeing O(N) total work across all openers in a text.
pub const ThoughtOpenCursor = struct {
    reading: reply_tags.Reading,
    opened: bool,
    open_tags: reply_tags.Tags,
    close_tags: reply_tags.Tags,
    open: ?usize = null,
    close: ?usize = null,
    pos: [4]usize = .{ 0, 0, 0, 0 },
    peek: [4]?reply_tags.TagAt = .{ null, null, null, null },
    peeked: [4]bool = .{ false, false, false, false },
    last_at: usize = 0,

    pub fn init(reading: reply_tags.Reading, opened: bool) ThoughtOpenCursor {
        return .{
            .reading = reading,
            .opened = opened,
            .open_tags = .{ .reading = reading },
            .close_tags = .{ .reading = reading },
        };
    }

    pub fn isOpenAt(self: *ThoughtOpenCursor, text: []const u8, at: usize) bool {
        if (at < self.last_at) {
            self.* = ThoughtOpenCursor.init(self.reading, self.opened);
        }
        self.last_at = at;
        const kinds = [_]reply_tags.Tag{ .think_open, .think_close, .channel_thought, .channel_close };
        inline for (kinds, 0..) |kind, idx| {
            const is_open = kind == .think_open or kind == .channel_thought;
            const t_tags = if (is_open) &self.open_tags else &self.close_tags;
            while (true) {
                if (!self.peeked[idx]) {
                    self.peek[idx] = t_tags.find(kind, text, self.pos[idx]);
                    self.peeked[idx] = true;
                }
                const t = self.peek[idx] orelse break;
                if (t.pos >= at) break;
                if (is_open) {
                    self.open = @max(self.open orelse 0, t.pos);
                } else {
                    self.close = @max(self.close orelse 0, t.pos);
                }
                self.pos[idx] = t.pos + t.len;
                self.peeked[idx] = false;
            }
        }
        // Only where think tags are tokens: as text, a close a call's value spells could not be told from the thought's.
        const o = self.open orelse return self.opened and self.reading != .text and self.close == null;
        return self.close == null or self.close.? < o;
    }
};

/// Where the thought the text starts with ends (just past its close): a close before any opener is the template-opened
/// thought's.
fn leadingThoughtEndWith(text: []const u8, model_ended: bool, tags: *reply_tags.Tags, scan: *Scan, thought_open: *ThoughtOpenCursor) ?usize {
    const c = thoughtCloseWith(text, 0, model_ended, .any, tags, scan, thought_open) orelse return null;
    if (nextThinkOpenInWith(tags, text, 0, scan, thought_open)) |o| if (o.pos < c.pos) return null;
    return c.pos + c.len;
}

/// Strip a leading closed thought block from `text`, matching the closer to the opener family
/// (mirroring `think_tags.splitThinkBlockKeepingMarkup`): `<think>` strips only to `.think_close`;
/// `<|channel>thought` strips only to `.channel_close`; template-opened text (no explicit leading
/// opener) strips to whichever closer appears earliest outside calls.
pub fn stripLeadingThought(reading: reply_tags.Reading, text: []const u8) []const u8 {
    var tags: reply_tags.Tags = .{ .reading = reading };
    const trimmed = std.mem.trimStart(u8, text, " \t\r\n");
    const pad = text.len - trimmed.len;
    if (reply_tags.thinkOpenLenAt(reading, trimmed)) |open_len| {
        if (firstOutsideCalls(text, pad + open_len, true, &tags, .think_close)) |close| {
            return std.mem.trimStart(u8, text[close.pos + close.len ..], "\n ");
        }
        return text;
    }
    if (reading.readsChannel() and std.mem.startsWith(u8, trimmed, "<|channel>thought")) {
        if (firstOutsideCalls(text, pad + "<|channel>thought".len, true, &tags, .channel_close)) |end| {
            return std.mem.trimStart(u8, text[end.pos + end.len ..], "\n ");
        }
        return text;
    }
    const chan_close = firstOutsideCalls(text, 0, true, &tags, .channel_close);
    const think_close = firstOutsideCalls(text, 0, true, &tags, .think_close);
    const close = if (chan_close) |cc|
        (if (think_close) |tc| (if (tc.pos < cc.pos) tc else cc) else cc)
    else
        think_close;
    if (close) |c| return std.mem.trimStart(u8, text[c.pos + c.len ..], "\n ");
    return text;
}

/// `text` with every call the reading finds that `keep` does not accept blanked to spaces (the bytes keep their
/// places), or null when nothing is blanked: a family's parser then reads only its own calls, and a value that spells
/// another family's markup never decides the call. The caller frees the copy.
pub fn maskedExcept(reading: reply_tags.Reading, allocator: std.mem.Allocator, text: []const u8, keep: *const fn (text: []const u8, call: Call) bool) !?[]u8 {
    var out: ?[]u8 = null;
    errdefer if (out) |o| allocator.free(o);
    var reader = Reader.init(reading, text, true);
    while (reader.next()) |c| {
        if (keep(text, c)) continue;
        if (out == null) out = try allocator.dupe(u8, text);
        @memset(out.?[c.start .. c.end orelse text.len], ' ');
    }
    return out;
}

/// A call of DeepSeek's DSML dialect.
pub fn isDsmlCall(_: []const u8, call: Call) bool {
    return call.family.values == .dsml;
}

/// A call of Mistral 5's `[TOOL_CALLS]NAME([CALL_ID]ID)?[ARGS]{...}` dialect.
pub fn isMistralCall(_: []const u8, call: Call) bool {
    return call.family.values == .mistral;
}

/// A call of GLM's `<tool_call>NAME<arg_key>…` dialect: a bare `<tool_call>` whose body is neither JSON nor a
/// `<function=` tag.
pub fn isArgKeyCall(text: []const u8, call: Call) bool {
    if (!(call.family.values == .wrapper and call.family.token_opener)) return false;
    const gt = std.mem.indexOfScalarPos(u8, text, call.start, '>') orelse return true;
    const body = std.mem.trimStart(u8, text[gt + 1 ..], " \t\r\n");
    return !(std.mem.startsWith(u8, body, "{") or std.mem.startsWith(u8, body, "<function="));
}

/// Markup no call dialect owns that is never prose: DeepSeek's DSML tags and a closer of theirs with no opener.
pub const lone_markup = [_][]const u8{ "<｜DSML｜", "</｜DSML｜" };

/// Outcome of scanning `text` for leaked call markup.
pub const MarkupScan = union(enum) {
    /// No leaked markup (and no unresolved inline code span hiding an unfinished candidate).
    none,
    /// Definite leaked call markup begins at this byte offset (including any `tag_lead`).
    cut: usize,
    /// More bytes must resolve a possible [TOOL_CALLS] header or an open inline code span.
    wait: usize,
};

/// Whether `[at, span_close)` holds only the opener tag itself (or an unclosed prefix with no `>`), so a closer
/// appearing after `span_close` (e.g. ``The opener is `<tool_call>` and closer is `</tool_call>`.``) never turns
/// the quoted opener into a call. Uses `scan.gt` so repeated `>`-less openers inside one long span stay O(1).
fn spanHoldsOnlyOpener(text: []const u8, at: usize, span_close: usize, scan: *Scan) bool {
    if (text[at] == '[') {
        const rb = std.mem.indexOfScalarPos(u8, text[0..span_close], at, ']') orelse return true;
        return std.mem.indexOfNone(u8, text[rb + 1 .. span_close], " \t\r") == null;
    }
    const gt = scan.gt.findBefore(text, at, span_close) orelse return true;
    if (gt >= span_close) return true;
    return std.mem.indexOfNone(u8, text[gt + 1 .. span_close], " \t\r") == null;
}

/// Where unparsed call markup starts in `text`: the first call opener of any family the reading takes (one whose opener
/// alone is prose counts where its own reading holds, a wrapper's opener always) or DSML markup; null with none.
/// An unfinished opener (or lone DSML marker) quoted inside a paired inline code span on the same line is a mention
/// and is skipped; a complete closed call inside backticks or markup after an unpaired backtick still cuts.
pub fn markupStart(reading: reply_tags.Reading, text: []const u8) ?usize {
    return switch (markupScanIn(reading, text, true)) {
        .cut => |at| at,
        .none, .wait => null,
    };
}

/// Hold ambiguous candidates so the stream never latches a cut on a prose mention.
pub fn markupScanStreaming(reading: reply_tags.Reading, text: []const u8) MarkupScan {
    return markupScanIn(reading, text, false);
}

fn markupScanIn(reading: reply_tags.Reading, text: []const u8, complete: bool) MarkupScan {
    var scan = Scan.init(reading);
    scan.strict = false;
    scan.complete = complete;

    // Neither '<' nor '[' can belong to a tag lead, so subtracting the lead
    // preserves candidate order. The first cut or wait wins across all families.
    var p: usize = 0;
    while (nextCandidate(text, p, &scan)) |at| : (p = at + 1) {
        if (at + 1 >= text.len) break;
        if (text[at] == '[') {
            if (!std.mem.startsWith(u8, text[at..], tool_syntax.MISTRAL_CALL_OPEN)) continue;
            const lead = leadBefore(reading, mistral_family, text, at) orelse continue;
            const start = at - lead;
            switch (mistralShape(text, at, &scan)) {
                .none => continue,
                .wait => switch (scan.spans.read(text, at, complete)) {
                    .inside => continue,
                    .outside, .unresolved => return .{ .wait = start },
                },
                .call => {},
            }
            switch (scan.spans.read(text, at, complete)) {
                .outside => return .{ .cut = start },
                .inside => {
                    const span_close = scan.spans.currentClose() orelse text.len;
                    if (!spanHoldsOnlyOpener(text, at, span_close, &scan) and callClosedBefore(mistral_family, text, at, span_close, true, &scan) != null) {
                        return .{ .cut = start };
                    }
                },
                .unresolved => return .{ .wait = start },
            }
            continue;
        }
        switch (text[at + 1]) {
            '/' => {
                if (!std.mem.startsWith(u8, text[at..], "</｜DSML｜")) continue;
                switch (scan.spans.read(text, at, complete)) {
                    .outside => return .{ .cut = at },
                    .inside => {},
                    .unresolved => return .{ .wait = at },
                }
            },
            0xef => {
                if (!std.mem.startsWith(u8, text[at..], "<｜DSML｜")) continue;
                if (openerAt(text, at, &scan)) |o| {
                    const start = o.at - o.lead;
                    switch (scan.spans.read(text, o.at, complete)) {
                        .outside => return .{ .cut = start },
                        .inside => {
                            const span_close = scan.spans.currentClose() orelse text.len;
                            if (!spanHoldsOnlyOpener(text, o.at, span_close, &scan) and callClosedBefore(o.family, text, o.at, span_close, true, &scan) != null) {
                                return .{ .cut = start };
                            }
                        },
                        .unresolved => return .{ .wait = start },
                    }
                } else {
                    switch (scan.spans.read(text, at, complete)) {
                        .outside => return .{ .cut = at },
                        .inside => {},
                        .unresolved => return .{ .wait = at },
                    }
                }
            },
            't' => {
                if (!std.mem.startsWith(u8, text[at..], "<tool")) continue;
                if (openerAt(text, at, &scan)) |o| {
                    const start = o.at - o.lead;
                    switch (scan.spans.read(text, o.at, complete)) {
                        .outside => return .{ .cut = start },
                        .inside => {
                            const span_close = scan.spans.currentClose() orelse text.len;
                            if (!spanHoldsOnlyOpener(text, o.at, span_close, &scan) and callClosedBefore(o.family, text, o.at, span_close, true, &scan) != null) {
                                return .{ .cut = start };
                            }
                        },
                        .unresolved => return .{ .wait = start },
                    }
                } else if (std.mem.startsWith(u8, text[at..], "<tool_") and isXmlElementToolTagAt(text, at, &scan)) {
                    switch (scan.spans.read(text, at, complete)) {
                        .outside => return .{ .cut = at },
                        .inside => {},
                        .unresolved => return .{ .wait = at },
                    }
                }
            },
            'f', 'i' => {
                const o = openerAt(text, at, &scan) orelse continue;
                const start = o.at - o.lead;
                switch (scan.spans.read(text, o.at, complete)) {
                    .outside => return .{ .cut = start },
                    .inside => {
                        const span_close = scan.spans.currentClose() orelse text.len;
                        if (!spanHoldsOnlyOpener(text, o.at, span_close, &scan) and callClosedBefore(o.family, text, o.at, span_close, true, &scan) != null) {
                            return .{ .cut = start };
                        }
                    },
                    .unresolved => return .{ .wait = start },
                }
            },
            else => {},
        }
    }
    return .none;
}

const xml_tag_reserved_names = [_][]const u8{
    "output", "outputs", "result",  "results",  "response", "responses", "error", "errors", "name",
    "call",   "calls",   "request", "requests",
};

fn isXmlElementToolTagAt(text: []const u8, at: usize, scan: *Scan) bool {
    const slice = text[at..];
    const name_start = "<tool_".len;
    if (slice.len <= name_start) return false;
    var name_end = name_start;
    while (name_end < slice.len and (std.ascii.isAlphanumeric(slice[name_end]) or slice[name_end] == '_')) : (name_end += 1) {}
    if (name_end == name_start or name_end >= slice.len or slice[name_end] != '>') return false;
    const tool_name = slice[name_start..name_end];
    for (xml_tag_reserved_names) |reserved| {
        if (std.ascii.eqlIgnoreCase(tool_name, reserved)) return false;
    }
    // Precheck the first non-whitespace byte after `>` before scanning for `</tool_NAME>`:
    // if it is neither `{` nor `<`, no trimmed body before `</tool_NAME>` can start with `{` or `<`.
    const body_start = name_end + 1;
    var first_non_ws = body_start;
    while (first_non_ws < slice.len and (slice[first_non_ws] == ' ' or slice[first_non_ws] == '\t' or slice[first_non_ws] == '\n' or slice[first_non_ws] == '\r')) : (first_non_ws += 1) {}
    if (first_non_ws >= slice.len) return false;
    const first_ch = slice[first_non_ws];
    if (first_ch != '{' and first_ch != '<') return false;
    var close_buf: [72]u8 = undefined;
    if (tool_name.len + "</tool_>".len > close_buf.len) return false;
    const close_tag = std.fmt.bufPrint(&close_buf, "</tool_{s}>", .{tool_name}) catch return false;
    const first_close_at = scan.xml_tool_close.find(text, at + first_non_ws) orelse return false;
    const close_abs = std.mem.indexOfPos(u8, text, first_close_at, close_tag) orelse return false;
    return close_abs > at + first_non_ws;
}

fn isOwnOpener(reading: reply_tags.Reading, o: Opener) bool {
    return switch (reading) {
        .text, .token => true,
        .call_token => o.lead > 0,
        .dsml => o.family.values == .dsml,
    };
}

const ContainerScan = enum { found, none, nested };

fn isOpensourceContainer(text: []const u8, o: Opener) bool {
    return std.mem.eql(u8, text[o.at .. o.at + o.len], "<tool_calls:opensource>");
}

fn isThoughtContainer(text: []const u8, o: Opener) bool {
    return o.family.container or isOpensourceContainer(text, o);
}

/// First `</tool_calls:opensource>` outside any argument value after the wrapper at `at`.
/// Uses `scan`'s forward-cached `Next` cursors so repeated `<tool_calls:opensource>` openers stay O(N).
fn opensourceContainerEnd(reading: reply_tags.Reading, text: []const u8, at: usize, scan: *Scan) ?usize {
    const closer = "</tool_calls:opensource>";
    const after_open = at + "<tool_calls:opensource>".len;
    var p = after_open;
    var inside_until: usize = 0;
    const body = std.mem.trimStart(u8, text[after_open..], " \t\r\n");
    const may_have_json_or_fn = std.mem.startsWith(u8, body, "{") or std.mem.startsWith(u8, body, "<function=");
    var closer_cursor = tool_syntax.CloserCursor.init(reading, .wrapper, text, at);
    while (scan.opensource_container_close.find(text, p)) |c| {
        p = c + 1;
        if (c >= inside_until) {
            const need_value_check = may_have_json_or_fn or blk: {
                const av = scan.arg_value.findBefore(text, after_open, c) orelse break :blk false;
                break :blk av < c;
            };
            if (!need_value_check) return c + closer.len;
            inside_until = closer_cursor.valueEndAt(text, c) orelse return c + closer.len;
            charge(@min(inside_until, text.len) -| c);
        }
        p = @max(p, @min(inside_until, text.len));
    }
    return null;
}

/// Whether `body` immediately opens a complete (`!c.lost`) non-container own call.
/// Checks strictly at `body` (plus any leading `tag_lead`) in O(1) and shares `scan` with the caller.
fn immediateOwnCallComplete(reading: reply_tags.Reading, text: []const u8, body: usize, scan: *Scan) bool {
    const at = body + reply_tags.leadLenAt(text, body);
    const inner = openerAt(text, at, scan) orelse return false;
    if (inner.at - inner.lead != body or isThoughtContainer(text, inner) or !isOwnOpener(reading, inner)) return false;
    return switch (readAt(text, inner, false, scan)) {
        .call => |c| c.end != null and !c.lost,
        .enter, .mention => false,
    };
}

/// Whether `slice`, the body of a closed `own` container of `container`, holds at least one complete non-container call
/// of the model's own dialect; returns `.nested` if another opener of `container` appears first (an earlier mention
/// matched a later container's closer).
fn scanContainerForOwnCall(reading: reply_tags.Reading, container: *const Family, slice: []const u8) ContainerScan {
    var scan = Scan.init(reading);
    var pos: usize = 0;
    while (nextOpener(slice, pos, &scan)) |o| {
        if (isThoughtContainer(slice, o)) {
            if (o.family == container) return .nested;
            pos = o.at + o.len;
            continue;
        }
        switch (readAt(slice, o, false, &scan)) {
            .call => |c| {
                const own = isOwnOpener(reading, o);
                const closed_in_span = scan.spans.read(slice, o.at, true) != .inside or
                    (c.end != null and c.end.? <= (scan.spans.currentClose() orelse slice.len));
                if (own and c.end != null and !c.lost and closed_in_span) return .found;
                pos = if (own) o.at + o.len else c.end orelse o.at + o.len;
            },
            .enter, .mention => pos = o.at + o.len,
        }
    }
    return .none;
}

/// Where call markup starts in the text of a thought that closed, or null. In `.text` every opener is markup, as
/// `markupStart` reads it. Where think tags are tokens the parse decides: only a whole call of the model's own dialect
/// is markup (behind its lead in `.call_token`, a DSML call in `.dsml`; a container cuts only when it closes around at
/// least one complete non-container own call), so an opener the thought quotes, an empty/unfinished container, an
/// example call of another dialect and a call the thought never finished are its text.
pub fn closedThoughtMarkupStart(reading: reply_tags.Reading, thought: []const u8) ?usize {
    if (reading == .text) return markupStart(reading, thought);
    var scan = Scan.init(reading);
    var pos: usize = 0;
    while (nextOpener(thought, pos, &scan)) |o| {
        if (isThoughtContainer(thought, o)) {
            if (isOwnOpener(reading, o)) {
                if (isOpensourceContainer(thought, o)) {
                    if (opensourceContainerEnd(reading, thought, o.at, &scan)) |e_at| {
                        switch (scanContainerForOwnCall(reading, o.family, thought[o.at + o.len .. e_at])) {
                            .found => return o.at - o.lead,
                            .none => {
                                pos = e_at;
                                continue;
                            },
                            .nested => {},
                        }
                    } else if (immediateOwnCallComplete(reading, thought, skipSpace(thought, o.at + o.len), &scan)) {
                        return o.at - o.lead;
                    }
                } else if (callEnd(o.family, thought, o.at, false, &scan)) |e| if (!e.lost) {
                    switch (scanContainerForOwnCall(reading, o.family, thought[o.at + o.len .. e.at])) {
                        .found => return o.at - o.lead,
                        .none => {
                            pos = e.at;
                            continue;
                        },
                        .nested => {},
                    }
                };
            }
            pos = o.at + o.len;
            continue;
        }
        switch (readAt(thought, o, false, &scan)) {
            .call => |c| {
                const own = isOwnOpener(reading, o);
                const closed_in_span = scan.spans.read(thought, o.at, true) != .inside or
                    (c.end != null and c.end.? <= (scan.spans.currentClose() orelse thought.len));
                if (own and c.end != null and !c.lost and closed_in_span) return c.start;
                pos = if (own) o.at + o.len else c.end orelse o.at + o.len;
            },
            .enter, .mention => pos = o.at + o.len,
        }
    }
    return null;
}

/// Whether `tail` is the start of an opener (or DSML markup) that more bytes may complete.
pub fn openerMayGrow(tail: []const u8) bool {
    if (tail.len == 0) return true;
    if (tail[0] == '[') return tail.len < tool_syntax.MISTRAL_CALL_OPEN.len and std.mem.startsWith(u8, tool_syntax.MISTRAL_CALL_OPEN, tail);
    if (tail[0] != '<') return false;
    if (tail.len == 1) return true;
    switch (tail[1]) {
        '/' => return tail.len < lone_markup[1].len and std.mem.startsWith(u8, lone_markup[1], tail),
        0xef => {
            if (tail.len < lone_markup[0].len and std.mem.startsWith(u8, lone_markup[0], tail)) return true;
            for (comptime openersWithSecondByte(0xef)) |o| {
                if (tail.len < o.spelling.len and std.mem.startsWith(u8, o.spelling, tail)) return true;
            }
            return false;
        },
        't' => {
            for (comptime openersWithSecondByte('t')) |o| {
                if (tail.len < o.spelling.len and std.mem.startsWith(u8, o.spelling, tail)) return true;
            }
            return false;
        },
        'f' => {
            for (comptime openersWithSecondByte('f')) |o| {
                if (tail.len < o.spelling.len and std.mem.startsWith(u8, o.spelling, tail)) return true;
            }
            return false;
        },
        'i' => {
            for (comptime openersWithSecondByte('i')) |o| {
                if (tail.len < o.spelling.len and std.mem.startsWith(u8, o.spelling, tail)) return true;
            }
            return false;
        },
        else => return false,
    }
}

/// The tool the `name="…"` attribute of the opener at `start` names (`<tool name="x">`, `<tool_call name="x">`), for a
/// call cut before its body gave the parser a name. Null when the opener has no whole tag or no plain name.
pub fn attributeName(text: []const u8, start: usize) ?[]const u8 {
    const lead = reply_tags.leadLenAt(text, start);
    if (tool_syntax.mistralCallSpan(text, start + lead)) |span| return span.name;
    const tail = text[start..];
    const gt = std.mem.indexOfScalar(u8, tail[0..@min(tail.len, 512)], '>') orelse return null;
    const attrs_at = std.mem.indexOfAny(u8, tail[0..gt], " \t\n") orelse return null;
    const name = tool_syntax.quotedAttrValue(tail[attrs_at..gt], "name") orelse return null;
    if (name.len == 0 or std.mem.indexOfAny(u8, name, "<>\r\n") != null) return null;
    return name;
}

pub const BareJsonVerdict = enum { none, wait, call };

fn isJsonWs(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

fn bareJsonPrefixHold(buf: []const u8) BareJsonVerdict {
    const tail = std.mem.trimEnd(u8, buf[buf.len -| 64..], " \t\r\n");
    if (std.mem.endsWith(u8, tail, "[")) return .wait;
    const raw_line = tail[if (std.mem.lastIndexOfScalar(u8, tail, '\n')) |nl| nl + 1 else 0..];
    const line = std.mem.trimStart(u8, raw_line, " \t");
    var ticks: usize = 0;
    while (ticks < line.len and line[ticks] == '`') ticks += 1;
    if (ticks > 0 and (ticks == line.len or (ticks >= 3 and std.mem.indexOfAny(u8, line[ticks..], " \t`") == null))) return .wait;
    return .none;
}

const BareJsonKeyEsc = enum { none, after_backslash, unicode };

const BareJsonKeyStep = enum { cont, key_closed, rejected };

fn bareJsonKeyStart(self: anytype) void {
    self.key_len = 0;
    self.key_is_name = false;
    self.key_esc = .none;
    self.key_hex = 0;
    self.key_hex_len = 0;
}

fn bareJsonKeyAppend(self: anytype, byte: u8) BareJsonKeyStep {
    if (self.key_len >= self.key_buf.len) return .rejected;
    self.key_buf[self.key_len] = byte;
    self.key_len += 1;
    if (!BareJsonCandidate.keyPrefixAllowed(self.key_buf[0..self.key_len])) return .rejected;
    return .cont;
}

/// Key byte transition shared by `BareJsonCandidate` and its scalar reference: JSON-decodes
/// key bytes before the allowlist prefix check, consuming one raw byte per step.
fn bareJsonKeyByte(self: anytype, c: u8) BareJsonKeyStep {
    switch (self.key_esc) {
        .after_backslash => {
            if (c == 'u') {
                self.key_esc = .unicode;
                self.key_hex = 0;
                self.key_hex_len = 0;
                return .cont;
            }
            const decoded: u8 = switch (c) {
                '"' => '"',
                '\\' => '\\',
                '/' => '/',
                'b' => 0x08,
                'f' => 0x0c,
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                else => return .rejected,
            };
            self.key_esc = .none;
            return bareJsonKeyAppend(self, decoded);
        },
        .unicode => {
            const digit = std.fmt.charToDigit(c, 16) catch return .rejected;
            self.key_hex = self.key_hex * 16 + digit;
            self.key_hex_len += 1;
            if (self.key_hex_len < 4) return .cont;
            const code = self.key_hex;
            self.key_esc = .none;
            // Every allowlisted key is ASCII, so a non-ASCII code point can never prefix-match.
            if (code > 0x7f) return .rejected;
            return bareJsonKeyAppend(self, @intCast(code));
        },
        .none => {},
    }
    if (c == '\\') {
        self.key_esc = .after_backslash;
        return .cont;
    }
    if (c == '"') {
        const key = self.key_buf[0..self.key_len];
        if (std.mem.eql(u8, key, "name")) {
            self.key_is_name = true;
            return .key_closed;
        }
        if (std.mem.eql(u8, key, "arguments") or std.mem.eql(u8, key, "parameters")) {
            self.seen_payload_key = true;
            return .key_closed;
        }
        if (std.mem.eql(u8, key, "id") or std.mem.eql(u8, key, "type")) return .key_closed;
        return .rejected;
    }
    return bareJsonKeyAppend(self, c);
}

/// Shared incremental bare-JSON tool-call candidate scanner at L2 (`tool_reading.zig`).
/// Used by both streaming `ToolHoldScan` (`think_tags.zig`) and batch `appendBareJsonCalls`
/// (`tool_calls/json_repair.zig`) so untagged JSON objects agree identically across stream
/// and non-stream.
///
/// Allowlisted top-level keys before `"name"`: `"arguments"`, `"parameters"`, `"id"`, `"type"`.
/// - Non-payload metadata (`"id"`, `"type"`) before `"name"`/`"arguments"`/`"parameters"` is
///   bounded to `<= max_meta_bytes` (256 bytes) so prose JSON never stalls long.
/// - Payload values under `"arguments"`/`"parameters"` are uncapped (e.g. a 10 KiB
///   `{"arguments":{"content":"..."},"name":"write_file"}` stays buffered until `"name":`).
/// - Any non-allowlisted top-level key or non-JSON token rejects immediately (`.none`).
pub const BareJsonCandidate = struct {
    pub const max_meta_bytes: usize = 256;

    const State = enum {
        expect_open,
        expect_key_or_end,
        in_key,
        expect_colon,
        expect_value,
        in_val_string,
        in_val_container,
        in_val_primitive,
        expect_comma_or_end,
    };

    const allow_keys = [_][]const u8{ "name", "arguments", "parameters", "id", "type" };

    brace: ?usize = null,
    cursor: usize = 0,
    state: State = .expect_open,
    verdict: BareJsonVerdict = .wait,
    key_buf: [64]u8 = undefined,
    key_len: u8 = 0,
    key_is_name: bool = false,
    key_esc: BareJsonKeyEsc = .none,
    key_hex: u16 = 0,
    key_hex_len: u8 = 0,
    seen_payload_key: bool = false,
    meta_bytes: usize = 0,
    val_depth: usize = 0,
    in_string: bool = false,
    escape: bool = false,

    pub fn reset(self: *BareJsonCandidate) void {
        self.* = .{};
    }

    fn keyPrefixAllowed(prefix: []const u8) bool {
        for (allow_keys) |k| {
            if (prefix.len <= k.len and std.mem.startsWith(u8, k, prefix)) return true;
        }
        return false;
    }

    fn reject(self: *BareJsonCandidate) BareJsonVerdict {
        self.verdict = .none;
        return .none;
    }

    /// Incrementally advance over `buf` from the candidate `{` at `brace`.
    /// When `brace == null`, checks whether the buffer tail holds a leading `[` or
    /// markdown fence line that may precede a bare JSON object.
    pub fn advance(self: *BareJsonCandidate, buf: []const u8, brace: ?usize) BareJsonVerdict {
        if (brace == null) {
            if (self.brace != null) self.reset();
            return bareJsonPrefixHold(buf);
        }
        const b = brace.?;
        if (self.brace != b or buf.len < self.cursor) {
            self.reset();
            self.brace = b;
            self.cursor = b;
        }
        if (self.verdict != .wait) return self.verdict;

        while (self.cursor < buf.len) {
            // Vectorized skip gated strictly on `seen_payload_key and !escape` so `meta_bytes <= max_meta_bytes`
            // accounting prior to `"arguments"`/`"parameters"` remains byte-for-byte exact.
            if (self.seen_payload_key and !self.escape) {
                if (self.state == .in_val_string) {
                    const v_quote: V16 = @splat('"');
                    const v_bslash: V16 = @splat('\\');
                    while (self.cursor + 16 <= buf.len) {
                        const v: V16 = buf[self.cursor..][0..16].*;
                        const hit = maskOf16(v == v_quote) | maskOf16(v == v_bslash);
                        if (hit != 0) {
                            self.cursor += @ctz(hit);
                            break;
                        }
                        self.cursor += 16;
                    }
                    if (self.cursor >= buf.len) break;
                } else if (self.state == .in_val_container) {
                    const v_quote: V16 = @splat('"');
                    if (self.in_string) {
                        const v_bslash: V16 = @splat('\\');
                        while (self.cursor + 16 <= buf.len) {
                            const v: V16 = buf[self.cursor..][0..16].*;
                            const hit = maskOf16(v == v_quote) | maskOf16(v == v_bslash);
                            if (hit != 0) {
                                self.cursor += @ctz(hit);
                                break;
                            }
                            self.cursor += 16;
                        }
                        if (self.cursor >= buf.len) break;
                    } else {
                        const v_lbrace: V16 = @splat('{');
                        const v_lbrack: V16 = @splat('[');
                        const v_rbrace: V16 = @splat('}');
                        const v_rbrack: V16 = @splat(']');
                        while (self.cursor + 16 <= buf.len) {
                            const v: V16 = buf[self.cursor..][0..16].*;
                            const hit = maskOf16(v == v_quote) | maskOf16(v == v_lbrace) | maskOf16(v == v_lbrack) |
                                maskOf16(v == v_rbrace) | maskOf16(v == v_rbrack);
                            if (hit != 0) {
                                self.cursor += @ctz(hit);
                                break;
                            }
                            self.cursor += 16;
                        }
                        if (self.cursor >= buf.len) break;
                    }
                }
            }
            const c = buf[self.cursor];
            self.cursor += 1;
            if (!self.seen_payload_key) {
                self.meta_bytes += 1;
                if (self.meta_bytes > max_meta_bytes) return self.reject();
            }
            switch (self.state) {
                .expect_open => {
                    if (c != '{') return self.reject();
                    self.state = .expect_key_or_end;
                },
                .expect_key_or_end => {
                    if (isJsonWs(c)) continue;
                    if (c == '"') {
                        bareJsonKeyStart(self);
                        self.escape = false;
                        self.state = .in_key;
                    } else {
                        return self.reject();
                    }
                },
                .in_key => switch (bareJsonKeyByte(self, c)) {
                    .cont => {},
                    .key_closed => self.state = .expect_colon,
                    .rejected => return self.reject(),
                },
                .expect_colon => {
                    if (isJsonWs(c)) continue;
                    if (c != ':') return self.reject();
                    if (self.key_is_name) {
                        self.verdict = .call;
                        return .call;
                    }
                    self.state = .expect_value;
                },
                .expect_value => {
                    if (isJsonWs(c)) continue;
                    if (c == '"') {
                        self.escape = false;
                        self.state = .in_val_string;
                    } else if (c == '{' or c == '[') {
                        self.val_depth = 1;
                        self.in_string = false;
                        self.escape = false;
                        self.state = .in_val_container;
                    } else if (c == 't' or c == 'f' or c == 'n' or c == '-' or (c >= '0' and c <= '9')) {
                        self.state = .in_val_primitive;
                    } else {
                        return self.reject();
                    }
                },
                .in_val_string => {
                    if (self.escape) {
                        self.escape = false;
                    } else if (c == '\\') {
                        self.escape = true;
                    } else if (c == '"') {
                        self.state = .expect_comma_or_end;
                    }
                },
                .in_val_container => {
                    if (self.escape) {
                        self.escape = false;
                    } else if (self.in_string) {
                        if (c == '\\') {
                            self.escape = true;
                        } else if (c == '"') {
                            self.in_string = false;
                        }
                    } else {
                        switch (c) {
                            '"' => self.in_string = true,
                            '{', '[' => self.val_depth += 1,
                            '}', ']' => {
                                self.val_depth -= 1;
                                if (self.val_depth == 0) self.state = .expect_comma_or_end;
                            },
                            else => {},
                        }
                    }
                },
                .in_val_primitive => {
                    if (c == ',') {
                        self.state = .expect_key_or_end;
                    } else if (c == '}') {
                        return self.reject();
                    } else if (isJsonWs(c)) {
                        self.state = .expect_comma_or_end;
                    } else if (!(std.ascii.isAlphanumeric(c) or c == '.' or c == '+' or c == '-')) {
                        return self.reject();
                    }
                },
                .expect_comma_or_end => {
                    if (isJsonWs(c)) continue;
                    if (c == ',') {
                        self.state = .expect_key_or_end;
                    } else {
                        return self.reject();
                    }
                },
            }
        }
        return self.verdict;
    }
};

/// Whether an untagged JSON object satisfies the shared bare-JSON tool-call candidate
/// contract (same allowlisted pre-`"name"` keys and metadata cap as streaming `ToolHoldScan`).
pub fn isBareJsonCandidate(json_obj: []const u8) bool {
    const trimmed = std.mem.trimStart(u8, json_obj, " \t\r\n");
    if (trimmed.len == 0 or trimmed[0] != '{') return false;
    var scan: BareJsonCandidate = .{};
    return scan.advance(trimmed, 0) == .call;
}

/// Where the bare JSON the text holds as a call starts (a fence line opening it included):
/// the `[` that leads the first `{`, else that `{`. The text before it is what the model
/// said; the JSON is the call, not content. Null when the text holds no `{`.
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

fn nextOpenerLinearRef(text: []const u8, from: usize, scan: *Scan) ?Opener {
    for (text[from..], from..) |byte, at| {
        if (byte != '<' and byte != '[') continue;
        for (opener_table) |o| {
            if (!std.mem.startsWith(u8, text[at..], o.spelling)) continue;
            const lead = leadBefore(scan.reading, o.family, text, at) orelse continue;
            if (opensCall(o.family, text, at, scan)) return .{ .at = at, .len = o.spelling.len, .family = o.family, .lead = lead };
        }
    }
    return null;
}

fn openerMayGrowLinearRef(tail: []const u8) bool {
    for (lone_markup) |m| if (tail.len < m.len and std.mem.startsWith(u8, m, tail)) return true;
    for (families) |f| for (f.openers) |o| if (tail.len < o.len and std.mem.startsWith(u8, o, tail)) return true;
    return false;
}

fn isXmlElementToolTagAtRef(text: []const u8, at: usize) bool {
    const slice = text[at..];
    const name_start = "<tool_".len;
    if (slice.len <= name_start) return false;
    var name_end = name_start;
    while (name_end < slice.len and (std.ascii.isAlphanumeric(slice[name_end]) or slice[name_end] == '_')) : (name_end += 1) {}
    if (name_end == name_start or name_end >= slice.len or slice[name_end] != '>') return false;
    const tool_name = slice[name_start..name_end];
    for (xml_tag_reserved_names) |reserved| {
        if (std.ascii.eqlIgnoreCase(tool_name, reserved)) return false;
    }
    var close_buf: [72]u8 = undefined;
    if (tool_name.len + "</tool_>".len > close_buf.len) return false;
    const close_tag = std.fmt.bufPrint(&close_buf, "</tool_{s}>", .{tool_name}) catch return false;
    const body_start = name_end + 1;
    const close_rel = std.mem.indexOf(u8, slice[body_start..], close_tag) orelse return false;
    const trimmed = std.mem.trim(u8, slice[body_start .. body_start + close_rel], " \t\n\r");
    return trimmed.len > 0 and (trimmed[0] == '{' or trimmed[0] == '<');
}

fn markupScanInThreePassRef(reading: reply_tags.Reading, text: []const u8, complete: bool) MarkupScan {
    var scan = Scan.init(reading);
    scan.strict = false;
    scan.complete = complete;
    var best_cut: ?usize = null;
    var best_wait: ?usize = null;

    // The opener iterator skips ambiguous names, so track their earliest wait separately.
    if (!complete) {
        var from: usize = 0;
        while (std.mem.indexOfPos(u8, text, from, tool_syntax.MISTRAL_CALL_OPEN)) |at| : (from = at + 1) {
            const lead = leadBefore(reading, mistral_family, text, at) orelse continue;
            if (mistralShape(text, at, &scan) == .wait) {
                switch (scan.spans.read(text, at, complete)) {
                    .inside => continue,
                    .outside, .unresolved => {
                        best_wait = at - lead;
                        break;
                    },
                }
            }
        }
    }

    var pos: usize = 0;
    while (nextOpenerLinearRef(text, pos, &scan)) |o| {
        const start = o.at - o.lead;
        if (best_cut) |c| if (start >= c) break;
        switch (scan.spans.read(text, o.at, complete)) {
            .outside => {
                best_cut = start;
                break;
            },
            .inside => {
                const span_close = scan.spans.currentClose() orelse text.len;
                if (!spanHoldsOnlyOpener(text, o.at, span_close, &scan) and callClosedBefore(o.family, text, o.at, span_close, true, &scan) != null) {
                    best_cut = start;
                    break;
                }
                pos = o.at + o.len;
            },
            .unresolved => {
                if (best_wait == null or start < best_wait.?) best_wait = start;
                break;
            },
        }
    }

    for (lone_markup) |m| {
        var spans: Spans = .{};
        var from: usize = 0;
        while (std.mem.indexOfPos(u8, text, from, m)) |p| : (from = p + m.len) {
            if (best_cut) |c| if (p >= c) break;
            switch (spans.read(text, p, complete)) {
                .outside => {
                    best_cut = p;
                    break;
                },
                .inside => {},
                .unresolved => {
                    if (best_wait == null or p < best_wait.?) best_wait = p;
                    break;
                },
            }
        }
    }

    {
        var spans: Spans = .{};
        var from: usize = 0;
        while (std.mem.indexOfPos(u8, text, from, "<tool_")) |p| : (from = p + "<tool_".len) {
            if (best_cut) |c| if (p >= c) break;
            if (!isXmlElementToolTagAtRef(text, p)) continue;
            switch (spans.read(text, p, complete)) {
                .outside => {
                    best_cut = p;
                    break;
                },
                .inside => {},
                .unresolved => {
                    if (best_wait == null or p < best_wait.?) best_wait = p;
                    break;
                },
            }
        }
    }

    if (best_wait) |w| if (best_cut == null or w < best_cut.?) return .{ .wait = w };
    if (best_cut) |c| return .{ .cut = c };
    return .none;
}

test "TC1 parity: unified markupScanIn, nextOpener, isXmlElementToolTagAt, and openerMayGrow match reference" {
    const testing = std.testing;
    const a = testing.allocator;
    const lead = comptime reply_tags.Reading.call_token.lead();
    const dsml = "\u{ff5c}DSML\u{ff5c}";

    // 1. openerMayGrow exhaustive prefix & non-prefix sweep.
    const grow_samples = [_][]const u8{
        "",
        "<",
        "x",
        "<div>",
        "</p>",
        "<td",
        "<too",
        "<tool",
        "<tool_",
        "<tool_call",
        "<tool_calls:opens",
        "<tool_calls:opensource>",
        "<func",
        "<function=",
        "<function_calls",
        "<function_calls>",
        "<inv",
        "<invoke",
        "<" ++ dsml[0..2],
        "<" ++ dsml,
        "</" ++ dsml[0..2],
        "</" ++ dsml,
        "<" ++ dsml ++ " tool_cal",
        "</tool_foo>",
    };
    for (grow_samples) |s| {
        try testing.expectEqual(openerMayGrowLinearRef(s), openerMayGrow(s));
    }
    for (opener_table) |o| {
        for (0..o.spelling.len + 1) |k| {
            try testing.expectEqual(openerMayGrowLinearRef(o.spelling[0..k]), openerMayGrow(o.spelling[0..k]));
        }
    }
    for (lone_markup) |m| {
        for (0..m.len + 1) |k| {
            try testing.expectEqual(openerMayGrowLinearRef(m[0..k]), openerMayGrow(m[0..k]));
        }
    }

    // 2. markupScanIn / markupStart / nextOpener parity across all 4 Reading modes and complete=false/true.
    const texts = [_][]const u8{
        "",
        "[TOOL_CALLS]",
        "[TOOL_CALLS]foo",
        "[TOOL_CALLS]foo[AR",
        "[TOOL_CALLS] in prose",
        "[TOOL_CALLS]foo[ARGS]{}",
        lead ++ "[TOOL_CALLS]",
        "plain prose with a < b and <div><span>hi</span></div>",
        "<function=x><parameter=k>v",
        "say `<tool_call>` then `</tool_call>` ok",
        "say `<tool_call>{\"name\":\"x\"}</tool_call>` ok",
        "open backtick `<tool_call>{\"name\":\"x\"}",
        "open backtick `<" ++ dsml ++ "parameter>",
        "text </" ++ dsml ++ "invoke> tail",
        "text `<" ++ dsml ++ "invoke>` then <" ++ dsml ++ "parameter name=\"k\">",
        "text " ++ lead ++ "<tool_call>{\"name\":\"f\"}</tool_call>",
        "text <tool_call>{\"name\":\"f\"}</tool_call>",
        "text <tool_write>{\"path\":\"a\"}</tool_write> end",
        "text <tool_write>   </tool_write> <tool_write>{x}</tool_write>",
        "text <tool_write>plain text</tool_write>",
        "text <tool_output>{\"x\":1}</tool_output>",
        "text `<tool_write>{x}</tool_write>` then <tool_read><path>a</path></tool_read>",
        "text `<tool_write>{x}</tool_write>",
        "text <tool_foo>{unclosed <tool_bar>{also unclosed",
        "text <tool_foo>  </tool_foo> <tool_bar><a>1</a></tool_bar>",
    };
    const readings = [_]reply_tags.Reading{ .text, .token, .call_token, .dsml };
    for (readings) |rd| {
        for (texts) |t| {
            for ([_]bool{ false, true }) |comp| {
                try testing.expectEqual(
                    markupScanInThreePassRef(rd, t, comp),
                    markupScanIn(rd, t, comp),
                );
            }
            var s_ref = Scan.init(rd);
            var s_opt = Scan.init(rd);
            var p: usize = 0;
            while (true) {
                const want = nextOpenerLinearRef(t, p, &s_ref);
                const got = nextOpener(t, p, &s_opt);
                try testing.expectEqual(want != null, got != null);
                if (want == null) break;
                try testing.expectEqual(want.?.at, got.?.at);
                try testing.expectEqual(want.?.len, got.?.len);
                try testing.expectEqual(want.?.lead, got.?.lead);
                try testing.expectEqual(want.?.family, got.?.family);
                p = got.?.at + 1;
            }
        }
    }

    // 3. Large 32 KiB payloads: held-at-0 streaming, dense HTML, and K=200 unclosed `<tool_foo>{x `.
    {
        var held: std.ArrayList(u8) = .empty;
        defer held.deinit(a);
        try held.appendSlice(a, "<function=x><parameter=k>v");
        try held.appendNTimes(a, 'a', 32 * 1024);
        try testing.expectEqual(
            markupScanInThreePassRef(.text, held.items, false),
            markupScanStreaming(.text, held.items),
        );
    }
    {
        var html: std.ArrayList(u8) = .empty;
        defer html.deinit(a);
        for (0..1024) |_| try html.appendSlice(a, "<div><span>hello <b>world</b></span></div>\n");
        try testing.expectEqual(
            markupScanInThreePassRef(.text, html.items, true),
            markupScanIn(.text, html.items, true),
        );
    }
    {
        var unclosed: std.ArrayList(u8) = .empty;
        defer unclosed.deinit(a);
        for (0..200) |_| try unclosed.appendSlice(a, "<tool_foo>{x ");
        try testing.expectEqual(
            markupScanInThreePassRef(.text, unclosed.items, true),
            markupScanIn(.text, unclosed.items, true),
        );
        try unclosed.appendSlice(a, "</tool_foo>");
        try testing.expectEqual(
            markupScanInThreePassRef(.text, unclosed.items, true),
            markupScanIn(.text, unclosed.items, true),
        );
    }
}

const BareJsonCandidateScalarRef = struct {
    brace: ?usize = null,
    cursor: usize = 0,
    state: BareJsonCandidate.State = .expect_open,
    verdict: BareJsonVerdict = .wait,
    key_buf: [64]u8 = undefined,
    key_len: u8 = 0,
    key_is_name: bool = false,
    key_esc: BareJsonKeyEsc = .none,
    key_hex: u16 = 0,
    key_hex_len: u8 = 0,
    seen_payload_key: bool = false,
    meta_bytes: usize = 0,
    val_depth: usize = 0,
    in_string: bool = false,
    escape: bool = false,

    fn advance(self: *BareJsonCandidateScalarRef, buf: []const u8, brace: ?usize) BareJsonVerdict {
        if (brace == null) {
            if (self.brace != null) self.* = .{};
            return bareJsonPrefixHold(buf);
        }
        const b = brace.?;
        if (self.brace != b or buf.len < self.cursor) {
            self.* = .{};
            self.brace = b;
            self.cursor = b;
        }
        if (self.verdict != .wait) return self.verdict;
        while (self.cursor < buf.len) {
            const c = buf[self.cursor];
            self.cursor += 1;
            if (!self.seen_payload_key) {
                self.meta_bytes += 1;
                if (self.meta_bytes > BareJsonCandidate.max_meta_bytes) {
                    self.verdict = .none;
                    return .none;
                }
            }
            switch (self.state) {
                .expect_open => {
                    if (c != '{') {
                        self.verdict = .none;
                        return .none;
                    }
                    self.state = .expect_key_or_end;
                },
                .expect_key_or_end => {
                    if (isJsonWs(c)) continue;
                    if (c == '"') {
                        bareJsonKeyStart(self);
                        self.escape = false;
                        self.state = .in_key;
                    } else {
                        self.verdict = .none;
                        return .none;
                    }
                },
                .in_key => switch (bareJsonKeyByte(self, c)) {
                    .cont => {},
                    .key_closed => self.state = .expect_colon,
                    .rejected => {
                        self.verdict = .none;
                        return .none;
                    },
                },
                .expect_colon => {
                    if (isJsonWs(c)) continue;
                    if (c != ':') {
                        self.verdict = .none;
                        return .none;
                    }
                    if (self.key_is_name) {
                        self.verdict = .call;
                        return .call;
                    }
                    self.state = .expect_value;
                },
                .expect_value => {
                    if (isJsonWs(c)) continue;
                    if (c == '"') {
                        self.escape = false;
                        self.state = .in_val_string;
                    } else if (c == '{' or c == '[') {
                        self.val_depth = 1;
                        self.in_string = false;
                        self.escape = false;
                        self.state = .in_val_container;
                    } else if (c == 't' or c == 'f' or c == 'n' or c == '-' or (c >= '0' and c <= '9')) {
                        self.state = .in_val_primitive;
                    } else {
                        self.verdict = .none;
                        return .none;
                    }
                },
                .in_val_string => {
                    if (self.escape) {
                        self.escape = false;
                    } else if (c == '\\') {
                        self.escape = true;
                    } else if (c == '"') {
                        self.state = .expect_comma_or_end;
                    }
                },
                .in_val_container => {
                    if (self.escape) {
                        self.escape = false;
                    } else if (self.in_string) {
                        if (c == '\\') {
                            self.escape = true;
                        } else if (c == '"') {
                            self.in_string = false;
                        }
                    } else {
                        switch (c) {
                            '"' => self.in_string = true,
                            '{', '[' => self.val_depth += 1,
                            '}', ']' => {
                                self.val_depth -= 1;
                                if (self.val_depth == 0) self.state = .expect_comma_or_end;
                            },
                            else => {},
                        }
                    }
                },
                .in_val_primitive => {
                    if (c == ',') {
                        self.state = .expect_key_or_end;
                    } else if (c == '}') {
                        self.verdict = .none;
                        return .none;
                    } else if (isJsonWs(c)) {
                        self.state = .expect_comma_or_end;
                    } else if (!(std.ascii.isAlphanumeric(c) or c == '.' or c == '+' or c == '-')) {
                        self.verdict = .none;
                        return .none;
                    }
                },
                .expect_comma_or_end => {
                    if (isJsonWs(c)) continue;
                    if (c == ',') {
                        self.state = .expect_key_or_end;
                    } else {
                        self.verdict = .none;
                        return .none;
                    }
                },
            }
        }
        return self.verdict;
    }
};

test "TC6 parity: BareJsonCandidate.advance SIMD matches scalar reference including exact 256-byte meta_bytes cap and 32 KiB payloads" {
    const testing = std.testing;
    const a = testing.allocator;

    const checkChunks = struct {
        fn run(buf: []const u8) !void {
            for ([_]usize{ 1, 3, 7, 15, 16, 17, 64, buf.len + 1 }) |step| {
                var opt: BareJsonCandidate = .{};
                var ref: BareJsonCandidateScalarRef = .{};
                var n: usize = 0;
                while (n < buf.len) {
                    n = @min(buf.len, n + step);
                    const got = opt.advance(buf[0..n], 0);
                    const want = ref.advance(buf[0..n], 0);
                    try testing.expectEqual(want, got);
                    try testing.expectEqual(ref.meta_bytes, opt.meta_bytes);
                    try testing.expectEqual(ref.cursor, opt.cursor);
                }
            }
        }
    }.run;

    // 1. Exact meta_bytes boundary (256 accepted vs 257 rejected) BEFORE `seen_payload_key`.
    for ([_]usize{ 240, 244, 245, 246, 250 }) |pad_len| {
        var meta_buf: std.ArrayList(u8) = .empty;
        defer meta_buf.deinit(a);
        try meta_buf.appendSlice(a, "{\"id\":\"");
        try meta_buf.appendNTimes(a, 'x', pad_len);
        try meta_buf.appendSlice(a, "\",\"name\":\"f\"}");
        try checkChunks(meta_buf.items);
    }

    // 2. 32 KiB payload under `"arguments"` (both string and nested container) with escapes at every lane.
    {
        var big_obj: std.ArrayList(u8) = .empty;
        defer big_obj.deinit(a);
        try big_obj.appendSlice(a, "{\"arguments\":{\"content\":\"");
        try big_obj.appendNTimes(a, 'a', 16 * 1024 - 1);
        try big_obj.appendSlice(a, "\\\"\\\\{[]}");
        try big_obj.appendNTimes(a, 'b', 16 * 1024 + 3);
        try big_obj.appendSlice(a, "\",\"arr\":[1,2,3,{\"k\":\"0123456789abcdef\\\"v\"}]},\"name\":\"write_file\"}");
        try checkChunks(big_obj.items);
    }
    {
        var big_str: std.ArrayList(u8) = .empty;
        defer big_str.deinit(a);
        try big_str.appendSlice(a, "{\"parameters\":\"");
        try big_str.appendNTimes(a, 'c', 32 * 1024 + 5);
        try big_str.appendSlice(a, "\\\"tail\",\"name\":\"run\"}");
        try checkChunks(big_str.items);
    }
}

test "TC7 parity: Reader persisted Scan/ThoughtOpenCursor and O(1) immediateOwnCallComplete match fresh-cursor reference" {
    const testing = std.testing;
    const a = testing.allocator;
    const lead = comptime reply_tags.Reading.call_token.lead();

    // 1. Multi-thought reply (K=64) with quoted `<tool_call>` inside each thought + trailing real call.
    for ([_]reply_tags.Reading{ .text, .token, .call_token }) |rd| {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        for (0..64) |k| {
            try buf.appendSlice(a, rd.open());
            try buf.print(a, "thought {d} mentions <tool_call> ", .{k});
            try buf.appendNTimes(a, 'x', 256);
            try buf.appendSlice(a, rd.close());
            try buf.append(a, '\n');
        }
        if (rd == .call_token) try buf.appendSlice(a, lead);
        try buf.appendSlice(a, "<tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"a\"}}</tool_call>");

        var r = Reader.init(rd, buf.items, true);
        const first = r.next() orelse return error.ExpectedCall;
        try testing.expect(first.end != null);
        try testing.expect(r.next() == null);

        // Verify persisted firstOutsideCallsWith matches fresh firstOutsideCalls at every thought boundary.
        var tags_ref: reply_tags.Tags = .{ .reading = rd };
        var tags_opt: reply_tags.Tags = .{ .reading = rd };
        var scan_opt = Scan.init(rd);
        var to_opt = ThoughtOpenCursor.init(rd, false);
        var pos: usize = 0;
        while (true) {
            const want_o = firstOutsideCalls(buf.items, pos, true, &tags_ref, .think_open);
            const got_o = firstOutsideCallsWith(buf.items, pos, true, &tags_opt, .think_open, &scan_opt, &to_opt);
            try testing.expectEqual(want_o, got_o);
            const o = got_o orelse break;
            const want_c = firstOutsideCalls(buf.items, o.pos + o.len, true, &tags_ref, .think_close);
            const got_c = firstOutsideCallsWith(buf.items, o.pos + o.len, true, &tags_opt, .think_close, &scan_opt, &to_opt);
            try testing.expectEqual(want_c, got_c);
            const c = got_c orelse break;
            pos = c.pos + c.len;
        }
        // Non-monotonic rewind check on ThoughtOpenCursor.
        var to_fresh = ThoughtOpenCursor.init(rd, false);
        try testing.expectEqual(
            to_fresh.isOpenAt(buf.items, 20),
            to_opt.isOpenAt(buf.items, 20),
        );
    }

    // 2. closedThoughtMarkupStart with K=64 repeated unclosed `<tool_calls:opensource><tool_call>foo `
    //    plus long non-markup tail, and with a complete immediate own call at the end.
    {
        var unclosed: std.ArrayList(u8) = .empty;
        defer unclosed.deinit(a);
        for (0..64) |_| {
            try unclosed.appendSlice(a, lead ++ "<tool_calls:opensource>" ++ lead ++ "<tool_call>foo ");
        }
        try unclosed.appendNTimes(a, 'y', 16 * 1024);
        try testing.expectEqual(@as(?usize, null), closedThoughtMarkupStart(.call_token, unclosed.items));

        const complete_at = unclosed.items.len;
        try unclosed.appendSlice(a, lead ++ "<tool_calls:opensource> \n" ++ lead ++ "<tool_call>{\"name\":\"x\"}</tool_call>");
        try testing.expectEqual(@as(?usize, complete_at), closedThoughtMarkupStart(.call_token, unclosed.items));
    }
}

test "unquoted [TOOL_CALLS] prose does not truncate non-.call_token replies and `/` tool names match" {
    const testing = std.testing;
    const prose = "The token is [TOOL_CALLS] in Mistral.";
    for ([_]reply_tags.Reading{ .text, .token, .dsml }) |rd| {
        try testing.expectEqual(@as(?usize, null), markupStart(rd, prose));
        try testing.expectEqual(@as(?usize, 4), markupStart(rd, "Use [TOOL_CALLS]mcp/read[ARGS]{\"p\":1}"));
        var r = Reader.init(rd, "[TOOL_CALLS]mcp/read[ARGS]{\"p\":1}", true);
        const call = r.next() orelse return error.ExpectedCall;
        try testing.expect(isMistralCall("[TOOL_CALLS]mcp/read[ARGS]{\"p\":1}", call));
    }
    const lead = comptime reply_tags.Reading.call_token.lead();
    try testing.expectEqual(@as(?usize, null), markupStart(.call_token, prose));
    try testing.expectEqual(@as(?usize, 4), markupStart(.call_token, "Use " ++ lead ++ "[TOOL_CALLS]mcp/read[ARGS]{\"p\":1}"));
}

test "mistral callEnd ignores [TOOL_CALLS] embedded inside truncated JSON strings" {
    const testing = std.testing;
    // Complete JSON string containing `[TOOL_CALLS]g[ARGS]{}`, outer object still truncated.
    const inside_str = "[TOOL_CALLS]f[ARGS]{\"s\":\"[TOOL_CALLS]g[ARGS]{}\",\"x\":";
    var r1 = Reader.init(.text, inside_str, false);
    const c1 = r1.next() orelse return error.ExpectedCall;
    try testing.expectEqual(@as(?usize, null), c1.end);
    try testing.expect(r1.next() == null);

    // Escaped quote before `[TOOL_CALLS]` still stays inside the string.
    const escaped = "[TOOL_CALLS]f[ARGS]{\"s\":\"a\\\"[TOOL_CALLS]g[ARGS]{}\",\"x\":";
    var r2 = Reader.init(.text, escaped, false);
    const c2 = r2.next() orelse return error.ExpectedCall;
    try testing.expectEqual(@as(?usize, null), c2.end);
    try testing.expect(r2.next() == null);

    // Once outside the string, a real subsequent `[TOOL_CALLS]` terminates the truncated outer call.
    const after_str = "[TOOL_CALLS]f[ARGS]{\"s\":\"[TOOL_CALLS]g[ARGS]{}\" [TOOL_CALLS]h[ARGS]{}";
    const h_at = std.mem.indexOf(u8, after_str, "[TOOL_CALLS]h").?;
    var r3 = Reader.init(.text, after_str, false);
    const c3 = r3.next() orelse return error.ExpectedCall;
    try testing.expectEqual(@as(?usize, h_at), c3.end);
    try testing.expect(c3.lost);
    const c4 = r3.next() orelse return error.ExpectedCall;
    try testing.expectEqual(h_at, c4.start);
    try testing.expectEqual(@as(?usize, after_str.len), c4.end);
}

test "streaming [TOOL_CALLS] waits for a delimiter or prose" {
    for ([_][]const u8{ "[TOOL_CALLS]", "[TOOL_CALLS]foo", "[TOOL_CALLS]foo[AR", "[TOOL_CALLS]foo[CALL_" }) |text| {
        try std.testing.expectEqual(MarkupScan{ .wait = 0 }, markupScanStreaming(.text, text));
    }
    try std.testing.expectEqual(MarkupScan.none, markupScanStreaming(.text, "[TOOL_CALLS] in prose"));
    try std.testing.expectEqual(MarkupScan{ .cut = 0 }, markupScanStreaming(.text, "[TOOL_CALLS]foo[ARGS]{}"));
}

test "BareJsonCandidate decodes JSON-escaped keys and rejects non-allowlisted or malformed escapes" {
    const testing = std.testing;
    const check = struct {
        fn run(buf: []const u8, final: BareJsonVerdict) !void {
            for ([_]usize{ 1, 7, 16, buf.len + 1 }) |step| {
                var opt: BareJsonCandidate = .{};
                var ref: BareJsonCandidateScalarRef = .{};
                var n: usize = 0;
                while (n < buf.len) {
                    n = @min(buf.len, n + step);
                    const got = opt.advance(buf[0..n], 0);
                    const want = ref.advance(buf[0..n], 0);
                    try std.testing.expectEqual(want, got);
                    try std.testing.expectEqual(ref.meta_bytes, opt.meta_bytes);
                    try std.testing.expectEqual(ref.cursor, opt.cursor);
                }
                try std.testing.expectEqual(final, opt.verdict);
                try std.testing.expectEqual(final, ref.verdict);
            }
        }
    }.run;

    const positives = [_][]const u8{
        "{\"n\\u0061me\":\"read_file\",\"arguments\":{\"path\":\"a.txt\"}}",
        "{\"\\u006Eame\":\"read_file\",\"arguments\":{}}",
        "{\"\\u0061rguments\":{\"path\":\"a.txt\"},\"name\":\"read_file\"}",
        "{\"\\u0070arameters\":{\"path\":\"a.txt\"},\"name\":\"read_file\"}",
        "{\"\\u0069d\":\"call_1\",\"\\u0074ype\":\"function\",\"name\":\"read_file\",\"arguments\":{}}",
    };
    for (positives) |obj| {
        try testing.expectEqual(true, isBareJsonCandidate(obj));
        try check(obj, .call);
    }

    const negatives = [_][]const u8{
        "{\"n\\u0041me\":\"read_file\",\"arguments\":{}}",
        "{\"n\\u00e9me\":\"read_file\",\"arguments\":{}}",
        "{\"n\\u12xzme\":\"read_file\",\"arguments\":{}}",
        "{\"n\\u006\":\"read_file\",\"arguments\":{}}",
        "{\"n\\qme\":\"read_file\",\"arguments\":{}}",
        "{\"n\\name\":\"read_file\",\"arguments\":{}}",
        "{\"na\\u0078e\":\"read_file\",\"arguments\":{}}",
        "{\"na\\\"me\":\"read_file\",\"arguments\":{}}",
        "{\"na\\\\me\":\"read_file\",\"arguments\":{}}",
        "{\"n\\uD800me\":\"read_file\",\"arguments\":{}}",
    };
    for (negatives) |obj| {
        try testing.expectEqual(false, isBareJsonCandidate(obj));
        try check(obj, .none);
    }
}

test "BareJsonCandidate meta_bytes counts raw escaped-key bytes at the 256-byte cap" {
    const check = struct {
        fn run(pad_len: usize, want: BareJsonVerdict, want_meta: usize) !void {
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(std.testing.allocator);
            try buf.appendSlice(std.testing.allocator, "{\"id\":\"");
            try buf.appendNTimes(std.testing.allocator, 'x', pad_len);
            try buf.appendSlice(std.testing.allocator, "\",\"n\\u0061me\":\"f\"}");
            for ([_]usize{ 1, 7, 16, buf.items.len + 1 }) |step| {
                var opt: BareJsonCandidate = .{};
                var ref: BareJsonCandidateScalarRef = .{};
                var n: usize = 0;
                while (n < buf.items.len) {
                    n = @min(buf.items.len, n + step);
                    const got = opt.advance(buf.items[0..n], 0);
                    const want_v = ref.advance(buf.items[0..n], 0);
                    try std.testing.expectEqual(want_v, got);
                    try std.testing.expectEqual(ref.meta_bytes, opt.meta_bytes);
                    try std.testing.expectEqual(ref.cursor, opt.cursor);
                }
                try std.testing.expectEqual(want, opt.verdict);
                try std.testing.expectEqual(want_meta, opt.meta_bytes);
            }
        }
    }.run;
    try check(235, .call, 256);
    try check(236, .none, 257);
}

test "BareJsonCandidate escaped keys: SIMD 32 KiB payload parity, escape/surrogate matrix, and mid-escape cap" {
    const testing = std.testing;
    const a = testing.allocator;

    const checkAt = struct {
        fn run(buf: []const u8, brace: usize, steps: []const usize, final: BareJsonVerdict) !void {
            for (steps) |step| {
                var opt: BareJsonCandidate = .{};
                var ref: BareJsonCandidateScalarRef = .{};
                var n: usize = 0;
                while (n < buf.len) {
                    n = @min(buf.len, n + step);
                    const b: ?usize = if (n > brace) brace else null;
                    const got = opt.advance(buf[0..n], b);
                    const want = ref.advance(buf[0..n], b);
                    try testing.expectEqual(want, got);
                    try testing.expectEqual(ref.meta_bytes, opt.meta_bytes);
                    try testing.expectEqual(ref.cursor, opt.cursor);
                }
                try testing.expectEqual(final, opt.verdict);
                try testing.expectEqual(final, ref.verdict);
            }
        }
    }.run;

    // 1. 32 KiB payloads under escaped payload keys exercising SIMD skip + return to escaped `.in_key`.
    {
        var big_obj: std.ArrayList(u8) = .empty;
        defer big_obj.deinit(a);
        try big_obj.appendSlice(a, "{\"\\u0061rguments\":{\"content\":\"");
        try big_obj.appendNTimes(a, 'a', 16 * 1024 - 1);
        try big_obj.appendSlice(a, "\\\"\\\\{[]}");
        try big_obj.appendNTimes(a, 'b', 16 * 1024 + 3);
        try big_obj.appendSlice(a, "\"},\"\\u006e\\u0061\\u006d\\u0065\":\"write_file\"}");
        try testing.expectEqual(true, isBareJsonCandidate(big_obj.items));
        try checkAt(big_obj.items, 0, &.{ 1, 3, 7, 15, 16, 17, 64, big_obj.items.len + 1 }, .call);
    }
    {
        var big_str: std.ArrayList(u8) = .empty;
        defer big_str.deinit(a);
        try big_str.appendSlice(a, "{\"\\u0070arameters\":\"");
        try big_str.appendNTimes(a, 'c', 32 * 1024 + 5);
        try big_str.appendSlice(a, "\\\"tail\",\"n\\u0061me\":\"run\"}");
        try testing.expectEqual(true, isBareJsonCandidate(big_str.items));
        try checkAt(big_str.items, 0, &.{ 1, 3, 7, 15, 16, 17, 64, big_str.items.len + 1 }, .call);
    }
    {
        var big_bad: std.ArrayList(u8) = .empty;
        defer big_bad.deinit(a);
        try big_bad.appendSlice(a, "{\"\\u0061rguments\":{\"content\":\"");
        try big_bad.appendNTimes(a, 'a', 16 * 1024);
        try big_bad.appendSlice(a, "\"},\"n\\uD83D\\uDE00me\":\"write_file\"}");
        try testing.expectEqual(false, isBareJsonCandidate(big_bad.items));
        try checkAt(big_bad.items, 0, &.{ 1, 7, 16, 64, big_bad.items.len + 1 }, .none);
    }

    // 2. Full escape/surrogate/boundary matrix + independent std.json allowlist oracle.
    const positives = [_][]const u8{
        "{\"\\u006e\\u0061\\u006d\\u0065\":\"f\",\"arguments\":{}}",
        "{\"\\u006E\\u0061\\u006D\\u0065\":\"f\",\"arguments\":{}}",
        "{\"\\u0061\\u0072\\u0067\\u0075\\u006d\\u0065\\u006e\\u0074\\u0073\":{},\"name\":\"f\"}",
        "{\"\\u0070\\u0061\\u0072\\u0061\\u006d\\u0065\\u0074\\u0065\\u0072\\u0073\":{},\"name\":\"f\"}",
        "{\"\\u0069\\u0064\":1,\"\\u0074\\u0079\\u0070\\u0065\":\"function\",\"\\u006e\\u0061\\u006d\\u0065\":\"f\"}",
    };
    for (positives) |obj| {
        try testing.expectEqual(true, isBareJsonCandidate(obj));
        try checkAt(obj, 0, &.{ 1, 2, 7, obj.len + 1 }, .call);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, obj, .{});
        defer parsed.deinit();
        try testing.expect(parsed.value.object.get("name") != null);
    }

    const negatives = [_][]const u8{
        "{\"n\\/ame\":\"f\"}",
        "{\"n\\bame\":\"f\"}",
        "{\"n\\fame\":\"f\"}",
        "{\"n\\rame\":\"f\"}",
        "{\"n\\tame\":\"f\"}",
        "{\"n\\U0061me\":\"f\"}",
        "{\"n\\uD83D\\uDE00me\":\"f\"}",
        "{\"\\uD800\\uDC00\":\"f\"}",
        "{\"n\\uDC00me\":\"f\"}",
        "{\"\\u0080\":\"f\"}",
        "{\"\\u0000\":\"f\"}",
        "{\"\\u001f\":\"f\"}",
        "{\"\\u007f\":\"f\"}",
        "{\"n\name\":\"f\"}",
        "{\"n\xc3\xa9me\":\"f\"}",
        "{\"name\\u0061\":\"f\"}",
        "{\"name\\\"\":\"f\"}",
        "{\"name\\\\\":\"f\"}",
        "{\"\":\"f\"}",
        "{\"\\u006e\":\"f\"}",
        "{\"n\\u0061m\":\"f\"}",
        "{\"\\u\":\"f\"}",
        "{\"n\\u00\":\"f\"}",
    };
    for (negatives) |obj| {
        try testing.expectEqual(false, isBareJsonCandidate(obj));
        try checkAt(obj, 0, &.{ 1, 2, 7, obj.len + 1 }, .none);
        if (std.json.parseFromSlice(std.json.Value, a, obj, .{})) |parsed| {
            defer parsed.deinit();
            try testing.expect(parsed.value.object.get("name") == null);
        } else |_| {}
    }

    // 3. Truncated escape sequences at EOF stay `.wait` and never panic or accept.
    for ([_][]const u8{ "{\"n\\", "{\"n\\u", "{\"n\\u006", "{\"name\\" }) |partial| {
        try testing.expectEqual(false, isBareJsonCandidate(partial));
        try checkAt(partial, 0, &.{ 1, 2, partial.len + 1 }, .wait);
    }

    // 4. Non-zero brace offset (preamble does not consume meta_bytes) and mid-`\u0061` 257-byte cap.
    {
        const prefix = "Let me check that file first.\n";
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, prefix);
        try buf.appendSlice(a, "{\"id\":\"");
        try buf.appendNTimes(a, 'x', 235);
        try buf.appendSlice(a, "\",\"n\\u0061me\":\"f\"}");
        try checkAt(buf.items, prefix.len, &.{ 1, 7, 16, buf.items.len + 1 }, .call);
    }
    {
        // Hits byte 257 on `'1'` inside `\u0061` (7 + 240 + 10 = 257).
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "{\"id\":\"");
        try buf.appendNTimes(a, 'x', 240);
        try buf.appendSlice(a, "\",\"n\\u0061me\":\"f\"}");
        try checkAt(buf.items, 0, &.{ 1, 7, 16, buf.items.len + 1 }, .none);
        var scan: BareJsonCandidate = .{};
        try testing.expectEqual(BareJsonVerdict.none, scan.advance(buf.items, 0));
        try testing.expectEqual(@as(usize, 257), scan.meta_bytes);
    }
}
