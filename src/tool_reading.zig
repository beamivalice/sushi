//! The one reading of a generation's tool-call text. Thoughts, calls and the spans of a call's values are read
//! here once, by the served dialect's own value ends (`tool_syntax.closerValueEnd`), so the open-call finder
//! and every think-tag pass agree on which text is structure and which is a call's payload.
const std = @import("std");
const reply_tags = @import("reply_tags.zig");
const tool_syntax = @import("tool_syntax.zig");
const charge = reply_tags.charge;
const Next = reply_tags.Next;
const Spans = reply_tags.Spans;
const BARE_INVOKE = tool_syntax.BARE_INVOKE;
const FUNCTION_CALLS_TAG = tool_syntax.FUNCTION_CALLS_TAG;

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
    // Hy4-Flash: GLM's calls in a `<tool_calls:opensource>` wrapper, a tag spelled `<tool_call:opensource>` where its pack
    // decodes no plain one. Hermes' `<tool_call` opener gives these up (`not_openers`).
    .{ .openers = &.{ "<tool_calls:opensource>", "<tool_call:opensource>" }, .closers = &.{ "</tool_call:opensource>", "</tool_call>" }, .body_reads = wrapperReadsAsCall, .values = .wrapper, .token_opener = true },
};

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

/// Every opener spelling with its family, in the order the families list them: the first that matches at a byte wins.
const opener_table = blk: {
    var t: [opener_count]struct { spelling: []const u8, family: *const Family } = undefined;
    var k: usize = 0;
    for (&families) |*f| for (f.openers) |o| {
        t[k] = .{ .spelling = o, .family = f };
        k += 1;
    };
    break :blk t;
};

/// What reading one text keeps forward, so the read is linear in the text: where each opener spelling and each needle
/// an opener's reading looks for next stands, and which inline code span a byte falls in.
pub const Scan = struct {
    lt: Next = .{ .needle = "<" },
    gt: Next = .{ .needle = ">" },
    closers: [closer_spellings.len]Next,
    opensource_container_close: Next = .{ .needle = "</tool_calls:opensource>" },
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

/// The first call opener at or after `from`.
pub fn nextOpener(text: []const u8, from: usize, scan: *Scan) ?Opener {
    var p = from;
    while (scan.lt.find(text, p)) |at| : (p = at + 1) {
        for (opener_table) |o| {
            if (!std.mem.startsWith(u8, text[at..], o.spelling)) continue;
            const lead = leadBefore(scan.reading, o.family, text, at) orelse continue;
            if (opensCall(o.family, text, at, scan)) return .{ .at = at, .len = o.spelling.len, .family = o.family, .lead = lead };
        }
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
    const best = callClosedBefore(f, text, at, text.len, model_ended, scan);
    if (f.values == .wrapper) {
        if (nextArgCallOpener(text, at, if (best) |b| b.at else text.len, scan)) |next| return .{ .at = next, .lost = true };
    }
    return best;
}

/// First real closer of `f` (`f.closers` or `f.body_closers`) that ends at or before `max_end`.
/// Uses `scan`'s forward-cached `Next` cursors bounded to `max_end` so scanning many quoted openers in one long span stays linear.
fn callClosedBefore(f: *const Family, text: []const u8, at: usize, max_end: usize, model_ended: bool, scan: *Scan) ?End {
    var best: ?End = null;
    for (f.closers) |c| best = earlierEnd(best, firstEndBefore(f, text, at, c, max_end, best, scan));
    if (model_ended and f.body_closers.len > 0 and bodyIsFunction(text, at)) {
        for (f.body_closers) |c| best = earlierEnd(best, firstEndBefore(f, text, at, c, max_end, best, scan));
    }
    return best;
}

/// Where the `<arg_key>` call that opens at `at` stops because another call with arguments opens before `limit`,
/// whether a value is still open there or the call only lost its own close: a call never runs across a call. A call
/// that spells no `<arg_key>` (`<tool_call>x</tool_call>`) in its value does not end it. Hy4's wrapper ends at its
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

/// Where the body of the call that opens at `at` starts when it is GLM's `<arg_key>` body or Hy4's wrapper around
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
    var p = at;
    var inside_until: usize = 0;
    while (next.findBefore(text, p, limit)) |c| {
        if (c + closer.len > limit) return null;
        p = c + 1;
        if (c >= inside_until) {
            charge(c - at);
            inside_until = tool_syntax.closerValueEnd(scan.reading, f.values, text, at, c) orelse return .{ .at = c + closer.len };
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
    const chan = if (firstOutsideCalls(text, from, true, tags, .channel_thought)) |c| c.pos else null;
    const think = firstOutsideCalls(text, from, true, tags, .think_open);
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
    tags: reply_tags.Tags,
    /// The first thought opener at or after `think_from`, asked once and kept while the reading stands between the two.
    think: ?ThinkOpen = null,
    think_from: usize = 0,
    think_known: bool = false,

    pub fn init(reading: reply_tags.Reading, text: []const u8, model_ended: bool) Reader {
        return .{ .text = text, .model_ended = model_ended, .scan = Scan.init(reading), .tags = .{ .reading = reading } };
    }

    /// `init` for a text that starts inside a thought the prompt opened when `opened`.
    pub fn initIn(reading: reply_tags.Reading, opened: bool, text: []const u8, model_ended: bool) Reader {
        var r = init(reading, text, model_ended);
        r.tags.opened = opened;
        return r;
    }

    /// Where the thought the text starts with ends, or 0: the calls of the text stand after it.
    pub fn leadingThought(self: *Reader) usize {
        if (!self.started) {
            self.started = true;
            if (leadingThoughtEnd(self.text, self.model_ended, &self.tags)) |end| self.pos = end;
        }
        return self.pos;
    }

    /// The first thought opener at or after the reading's place that no call spans. A thought is found once for the calls
    /// the reading steps over on its way to it, never once per call.
    fn thinkOpen(self: *Reader) ?ThinkOpen {
        const stale = !self.think_known or self.pos < self.think_from or (if (self.think) |t| self.pos > t.pos else false);
        if (stale) {
            self.think = nextThinkOpenIn(&self.tags, self.text, self.pos);
            self.think_from = self.pos;
            self.think_known = true;
        }
        return self.think;
    }

    pub fn next(self: *Reader) ?Call {
        if (!self.started) {
            self.started = true;
            if (leadingThoughtEnd(self.text, self.model_ended, &self.tags)) |end| self.pos = end;
        }
        while (true) {
            const opener = nextOpener(self.text, self.pos, &self.scan);
            if (self.thinkOpen()) |t| {
                if (opener == null or t.pos < opener.?.at) {
                    const style: Style = if (t.is_think_style) .think else .channel;
                    self.pos = if (thoughtClose(self.text, t.after, self.model_ended, style, &self.tags)) |c| c.pos + c.len else t.after;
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

/// Where the call the text leaves open starts: the first call that has no end. Null when the text stops outside one.
pub fn openCallStart(reading: reply_tags.Reading, text: []const u8, model_ended: bool) ?usize {
    var reader = Reader.init(reading, text, model_ended);
    while (reader.next()) |c| if (c.end == null) return c.start;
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
fn thoughtClose(text: []const u8, from: usize, model_ended: bool, style: Style, tags: *reply_tags.Tags) ?reply_tags.TagAt {
    const think = if (style == .channel) null else firstOutsideCalls(text, from, model_ended, tags, .think_close);
    const channel = if (style == .think) null else firstOutsideCalls(text, from, model_ended, tags, .channel_close);
    const t = think orelse return channel;
    const c = channel orelse return t;
    return if (c.pos < t.pos) c else t;
}

/// The first `tag` of `tags` (the searches of this one text) at or after `from` that no call spans: a call that opens
/// before it and ends after it holds it as payload.
pub fn firstOutsideCalls(text: []const u8, from: usize, model_ended: bool, tags: *reply_tags.Tags, tag: reply_tags.Tag) ?reply_tags.TagAt {
    var i = from;
    var q = from;
    var scan = Scan.init(tags.reading);
    var thought_open = ThoughtOpenCursor.init(tags.reading, tags.opened);
    while (tags.find(tag, text, i)) |m| {
        while (true) {
            const c = nextCall(text, q, model_ended, &scan) orelse return m;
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
const ThoughtOpenCursor = struct {
    reading: reply_tags.Reading,
    opened: bool,
    open_tags: reply_tags.Tags,
    close_tags: reply_tags.Tags,
    open: ?usize = null,
    close: ?usize = null,
    pos: [4]usize = .{ 0, 0, 0, 0 },
    peek: [4]?reply_tags.TagAt = .{ null, null, null, null },
    peeked: [4]bool = .{ false, false, false, false },

    fn init(reading: reply_tags.Reading, opened: bool) ThoughtOpenCursor {
        return .{
            .reading = reading,
            .opened = opened,
            .open_tags = .{ .reading = reading },
            .close_tags = .{ .reading = reading },
        };
    }

    fn isOpenAt(self: *ThoughtOpenCursor, text: []const u8, at: usize) bool {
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
fn leadingThoughtEnd(text: []const u8, model_ended: bool, tags: *reply_tags.Tags) ?usize {
    const c = thoughtClose(text, 0, model_ended, .any, tags) orelse return null;
    if (nextThinkOpenIn(tags, text, 0)) |o| if (o.pos < c.pos) return null;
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

/// A call of GLM's `<tool_call>NAME<arg_key>…` dialect: a bare `<tool_call>` whose body is neither JSON nor a
/// `<function=` tag.
pub fn isArgKeyCall(text: []const u8, call: Call) bool {
    if (call.family != &families[0] and call.family != &families[families.len - 1]) return false;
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
    /// Streaming only (`complete == false`): an unfinished candidate at this byte offset stands inside an inline
    /// code span whose closing backtick, newline, or reply end has not arrived yet.
    wait: usize,
};

/// Whether `[at, span_close)` holds only the opener tag itself (or an unclosed prefix with no `>`), so a closer
/// appearing after `span_close` (e.g. ``The opener is `<tool_call>` and closer is `</tool_call>`.``) never turns
/// the quoted opener into a call. Uses `scan.gt` so repeated `>`-less openers inside one long span stay O(1).
fn spanHoldsOnlyOpener(text: []const u8, at: usize, span_close: usize, scan: *Scan) bool {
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

/// Like `markupStart` for an in-flight stream buffer where more bytes may still decide a trailing opener or an
/// unclosed inline code span.
pub fn markupStartStreaming(reading: reply_tags.Reading, text: []const u8) ?usize {
    return switch (markupScanIn(reading, text, false)) {
        .cut => |at| at,
        .none, .wait => null,
    };
}

/// Full streaming verdict for `MarkupCut`: distinguishes a definite `.cut` from a `.wait` inside an unclosed inline
/// code span so the stream holds from the opening backtick instead of latching an irreversible cut early.
pub fn markupScanStreaming(reading: reply_tags.Reading, text: []const u8) MarkupScan {
    return markupScanIn(reading, text, false);
}

fn markupScanIn(reading: reply_tags.Reading, text: []const u8, complete: bool) MarkupScan {
    var scan = Scan.init(reading);
    scan.strict = false;
    scan.complete = complete;
    var best_cut: ?usize = null;
    var best_wait: ?usize = null;

    var pos: usize = 0;
    while (nextOpener(text, pos, &scan)) |o| {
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

    // XML-element-TAG form (`<tool_write>{...}</tool_write>`, `<tool_read><path>...</path></tool_read>`):
    // recognized in `markupScanIn` so cross-dialect `<tool_NAME>` calls are cleanly trimmed from visible content.
    {
        var spans: Spans = .{};
        var from: usize = 0;
        while (std.mem.indexOfPos(u8, text, from, "<tool_")) |p| : (from = p + "<tool_".len) {
            if (best_cut) |c| if (p >= c) break;
            if (!isXmlElementToolTagAt(text, p)) continue;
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

const xml_tag_reserved_names = [_][]const u8{
    "output", "outputs", "result",  "results",  "response", "responses", "error", "errors", "name",
    "call",   "calls",   "request", "requests",
};

fn isXmlElementToolTagAt(text: []const u8, at: usize) bool {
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
    while (scan.opensource_container_close.find(text, p)) |c| {
        p = c + 1;
        if (c >= inside_until) {
            const need_value_check = may_have_json_or_fn or blk: {
                const av = scan.arg_value.findBefore(text, after_open, c) orelse break :blk false;
                break :blk av < c;
            };
            if (!need_value_check) return c + closer.len;
            inside_until = tool_syntax.closerValueEnd(reading, .wrapper, text, at, c) orelse return c + closer.len;
            charge(@min(inside_until, text.len) -| c);
        }
        p = @max(p, @min(inside_until, text.len));
    }
    return null;
}

/// Whether `body` immediately opens a complete (`!c.lost`) non-container own call.
fn immediateOwnCallComplete(reading: reply_tags.Reading, text: []const u8, body: usize) bool {
    var scan = Scan.init(reading);
    const inner = nextOpener(text, body, &scan) orelse return false;
    if (inner.at - inner.lead != body or isThoughtContainer(text, inner) or !isOwnOpener(reading, inner)) return false;
    return switch (readAt(text, inner, false, &scan)) {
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
                    } else if (immediateOwnCallComplete(reading, thought, skipSpace(thought, o.at + o.len))) {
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
    for (lone_markup) |m| if (tail.len < m.len and std.mem.startsWith(u8, m, tail)) return true;
    for (families) |f| for (f.openers) |o| if (tail.len < o.len and std.mem.startsWith(u8, o, tail)) return true;
    return false;
}

/// The tool the `name="…"` attribute of the opener at `start` names (`<tool name="x">`, `<tool_call name="x">`), for a
/// call cut before its body gave the parser a name. Null when the opener has no whole tag or no plain name.
pub fn attributeName(text: []const u8, start: usize) ?[]const u8 {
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

/// Zero-allocation scan over OpenAI-shape `tools_json` checking whether `key` equals (or prefixes, when
/// `prefix_only`) any declared parameter property name under `"properties": { ... }`.
fn declaredToolPropMatch(tools_json: []const u8, key: []const u8, prefix_only: bool) bool {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, tools_json, pos, "\"properties\"")) |p| {
        var i = p + "\"properties\"".len;
        while (i < tools_json.len and isJsonWs(tools_json[i])) i += 1;
        if (i >= tools_json.len or tools_json[i] != ':') {
            pos = i;
            continue;
        }
        i += 1;
        while (i < tools_json.len and isJsonWs(tools_json[i])) i += 1;
        if (i >= tools_json.len or tools_json[i] != '{') {
            pos = i;
            continue;
        }
        i += 1;
        while (i < tools_json.len) {
            while (i < tools_json.len and (isJsonWs(tools_json[i]) or tools_json[i] == ',')) i += 1;
            if (i >= tools_json.len or tools_json[i] == '}') {
                if (i < tools_json.len) i += 1;
                break;
            }
            if (tools_json[i] != '"') break;
            i += 1;
            const ks = i;
            var has_esc = false;
            while (i < tools_json.len) : (i += 1) {
                if (tools_json[i] == '\\') {
                    has_esc = true;
                    i += 1;
                    if (i >= tools_json.len) break;
                } else if (tools_json[i] == '"') {
                    break;
                }
            }
            if (i >= tools_json.len) break;
            const prop = tools_json[ks..i];
            i += 1;
            if (!has_esc) {
                if (prefix_only) {
                    if (key.len <= prop.len and std.mem.startsWith(u8, prop, key)) return true;
                } else {
                    if (std.mem.eql(u8, prop, key)) return true;
                }
            }
            while (i < tools_json.len and isJsonWs(tools_json[i])) i += 1;
            if (i >= tools_json.len or tools_json[i] != ':') break;
            i += 1;
            while (i < tools_json.len and isJsonWs(tools_json[i])) i += 1;
            if (i >= tools_json.len) break;
            // Skip one JSON value so nested `"properties"` or keys inside the property schema aren't misread.
            if (tools_json[i] == '{' or tools_json[i] == '[') {
                var depth: usize = 1;
                var in_str = false;
                var esc = false;
                i += 1;
                while (i < tools_json.len and depth > 0) : (i += 1) {
                    const ch = tools_json[i];
                    if (esc) {
                        esc = false;
                    } else if (in_str) {
                        if (ch == '\\') esc = true else if (ch == '"') in_str = false;
                    } else switch (ch) {
                        '"' => in_str = true,
                        '{', '[' => depth += 1,
                        '}', ']' => depth -= 1,
                        else => {},
                    }
                }
            } else if (tools_json[i] == '"') {
                i += 1;
                while (i < tools_json.len) : (i += 1) {
                    if (tools_json[i] == '\\') {
                        i += 1;
                    } else if (tools_json[i] == '"') {
                        i += 1;
                        break;
                    }
                }
            } else {
                while (i < tools_json.len and tools_json[i] != ',' and tools_json[i] != '}' and !isJsonWs(tools_json[i])) i += 1;
            }
        }
        pos = i;
    }
    return false;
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
    seen_payload_key: bool = false,
    meta_bytes: usize = 0,
    val_depth: usize = 0,
    in_string: bool = false,
    escape: bool = false,

    pub fn reset(self: *BareJsonCandidate) void {
        self.* = .{};
    }

    fn keyPrefixAllowed(prefix: []const u8, leading_tools_json: ?[]const u8) bool {
        for (allow_keys) |k| {
            if (prefix.len <= k.len and std.mem.startsWith(u8, k, prefix)) return true;
        }
        if (leading_tools_json) |tj| {
            if (declaredToolPropMatch(tj, prefix, true)) return true;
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
        return self.advanceWithTools(buf, brace, null);
    }

    /// Like `advance`, additionally allowing declared parameter keys from `leading_tools_json`
    /// when `{` leads the visible content so Gemma 4 bare-args calls (`inferBareJsonToolCalls`)
    /// stay buffered in streaming identically to batch settlement.
    pub fn advanceWithTools(self: *BareJsonCandidate, buf: []const u8, brace: ?usize, leading_tools_json: ?[]const u8) BareJsonVerdict {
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
                        self.key_len = 0;
                        self.key_is_name = false;
                        self.escape = false;
                        self.state = .in_key;
                    } else {
                        return self.reject();
                    }
                },
                .in_key => {
                    if (self.escape or c == '\\') return self.reject();
                    if (c == '"') {
                        const key = self.key_buf[0..self.key_len];
                        if (std.mem.eql(u8, key, "name")) {
                            self.key_is_name = true;
                            self.state = .expect_colon;
                        } else if (std.mem.eql(u8, key, "arguments") or std.mem.eql(u8, key, "parameters")) {
                            self.seen_payload_key = true;
                            self.state = .expect_colon;
                        } else if (std.mem.eql(u8, key, "id") or std.mem.eql(u8, key, "type")) {
                            self.state = .expect_colon;
                        } else if (leading_tools_json) |tj| {
                            if (declaredToolPropMatch(tj, key, false)) {
                                self.key_is_name = true;
                                self.state = .expect_colon;
                            } else {
                                return self.reject();
                            }
                        } else {
                            return self.reject();
                        }
                    } else {
                        if (self.key_len >= self.key_buf.len) return self.reject();
                        self.key_buf[self.key_len] = c;
                        self.key_len += 1;
                        if (!keyPrefixAllowed(self.key_buf[0..self.key_len], leading_tools_json)) return self.reject();
                    }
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
