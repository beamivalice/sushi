//! Grammar masks for the rows of one speculative verify chunk.
//!
//! A chunk `[t1, d1 .. dk]` is verified in one pass, so row r's mask is the one serial decode would
//! build after `t1, d1 .. dr`. `plan` walks the constraint (JSON grammar and reasoning protocol)
//! over the drafts on a scratch copy of its state, writes each row's mask and cuts the chunk at the
//! first draft its row's mask forbids. The live state is untouched; `advance` commits tokens to it.

const std = @import("std");
const json_grammar = @import("json_grammar.zig");
const json_schema = @import("json_schema.zig");
const token_mask = @import("token_mask.zig");
const rp = @import("../reasoning_protocol.zig");
const log = @import("../log.zig");

pub const View = struct {
    grammar: *json_grammar.Grammar,
    token_bytes: *const token_mask.TokenBytes,
    proto: ?*const rp.Protocol,
    pstate: *rp.State,
    eos_ids: []const u32,
};

pub const Advance = struct {
    /// The reasoning close completed inside this token; `suffix` is the payload it carried.
    crossed: bool = false,
    suffix: []const u8 = &.{},
};

pub const Error = error{ InvalidProtocolTransition, InvalidProtocolPayload, UnsupportedPhase } || std.mem.Allocator.Error;

/// Feeds one token through the protocol and grammar, as serial decode does after sampling it.
pub fn advance(v: View, token: u32) Error!Advance {
    const bytes = if (token < v.token_bytes.bytes.len) v.token_bytes.bytes[token] else null;
    switch (v.pstate.phase) {
        .reasoning => {
            const suffix = rp.observeProtocolToken(v.proto.?, v.pstate, token, bytes) orelse return .{};
            if (v.pstate.invalid) return error.InvalidProtocolTransition;
            for (suffix) |b| if (!v.grammar.acceptByte(b)) return error.InvalidProtocolPayload;
            v.pstate.phase = .json_body;
            return .{ .crossed = true, .suffix = suffix };
        },
        .json_body => {
            if (v.grammar.dead) return .{};
            for (bytes orelse return .{}) |b| {
                if (!v.grammar.acceptByte(b)) {
                    log.warn("[grammar] token {d} produced byte 0x{x} that was rejected — disabling further mask enforcement\n", .{ token, b });
                    v.grammar.dead = true;
                    break;
                }
            }
            return .{};
        },
        .choice, .header => return error.UnsupportedPhase,
    }
}

/// `open`: every token is legal and `out` was not written.
pub const Mask = enum { open, masked };

/// The tokens serial decode may sample next, written to `out[0..token_bytes.bytes.len]`
/// (`out.len >= token_bytes.bytes.len`; any pre-zeroed padding tail past `token_bytes.bytes.len`
/// is left untouched) unless `open`.
pub fn maskFor(v: View, out: []bool) Error!Mask {
    std.debug.assert(out.len >= v.token_bytes.bytes.len);
    const active = out[0..v.token_bytes.bytes.len];
    switch (v.pstate.phase) {
        .reasoning => {
            const excluded = try rp.applyReasoningMask(v.proto.?, v.pstate, v.grammar, v.token_bytes, active);
            return if (excluded == 0) .open else .masked;
        },
        .json_body => {
            if (v.grammar.dead) return .open;
            var allowed = token_mask.buildMask(v.grammar, v.token_bytes, active).allowed;
            if (v.grammar.isComplete()) for (v.eos_ids) |eos| {
                if (eos < active.len and !active[eos]) {
                    active[eos] = true;
                    allowed += 1;
                }
            };
            if (allowed == 0) {
                log.warn("[grammar] no token satisfies the schema at this position — disabling further mask enforcement\n", .{});
                v.grammar.dead = true;
                return .open;
            }
            return .masked;
        },
        .choice, .header => return error.UnsupportedPhase,
    }
}

pub const Planned = struct {
    /// Verify rows kept: `t1` and the drafts that may run.
    rows: usize,
    /// Some row's mask forbids tokens.
    masked: bool,
};

/// Row r of `masks` (`stride` bools, `stride >= token_bytes.bytes.len`) is the mask after `t1` and the first r
/// drafts, padded with false. `t1` was sampled under the live state's mask. A reasoning draft that serial decode
/// answers by forcing the boundary (EOS, pad) is cut, and so is every draft a mask forbids.
pub fn plan(v: View, t1: u32, drafts: []const u32, masks: []bool, stride: usize) Error!Planned {
    const n = v.token_bytes.bytes.len;
    std.debug.assert(stride >= n and masks.len >= (drafts.len + 1) * stride);
    const snap = try v.grammar.snapshot();
    defer v.grammar.discardSnapshot(snap);
    const saved = v.pstate.*;
    defer {
        v.grammar.restoreFrom(snap);
        v.pstate.* = saved;
    }
    _ = try advance(v, t1);
    var stop = false;
    var masked = false;
    // A draft with no plain bytes in the JSON body leaves the grammar and protocol state exactly as
    // they were, so the next row's mask is the previous row's mask: copy it instead of re-walking the
    // vocabulary (`buildMask` probes the whole token table).
    var unchanged = false;
    var reuse_row: ?usize = null;
    var r: usize = 0;
    while (true) : (r += 1) {
        const row = masks[r * stride ..][0..stride];
        if (unchanged) if (reuse_row) |src| {
            @memcpy(row, masks[src * stride ..][0..stride]);
        };
        if (!(unchanged and reuse_row != null)) {
            switch (try maskFor(v, row[0..n])) {
                .open => @memset(row[0..n], true),
                .masked => masked = true,
            }
            @memset(row[n..], false);
            reuse_row = r;
        }
        if (stop or r == drafts.len) break;
        const d = drafts[r];
        if (d >= n or !row[d]) break;
        if (v.pstate.phase == .reasoning and (d == 0 or std.mem.indexOfScalar(u32, v.eos_ids, d) != null)) break;
        const bytes = v.token_bytes.bytes[d];
        unchanged = v.pstate.phase == .json_body and (bytes == null or bytes.?.len == 0);
        _ = try advance(v, d);
        stop = std.mem.indexOfScalar(u32, v.eos_ids, d) != null;
    }
    return .{ .rows = r + 1, .masked = masked };
}

const testing = std.testing;

const Fixture = struct {
    const eos = 1;
    const open_brace = 2;
    const quote = 4;
    const key_a = 5;
    const colon = 6;
    const yes = 7;
    const close_brace = 3;
    const prose = 10;
    const think_close = 11;
    const think_close_json = 12;
    const think_close_bad = 13;
    const words = [_]?[]const u8{ null, null, "{", "}", "\"", "a", ":", "true", "false", " ", "x", "</think>", "</think>{", "</think>x", "yz" };

    tb: token_mask.TokenBytes,
    schema: json_schema.Schema,
    grammar: json_grammar.Grammar,
    proto: rp.Protocol,
    pstate: rp.State,
    candidates: [3]u32,

    fn init(self: *Fixture, start: rp.Phase) !void {
        const a = testing.allocator;
        self.tb = try token_mask.TokenBytes.init(std.heap.ArenaAllocator.init(a), &words, eos);
        errdefer self.tb.deinit();
        const parsed = try std.json.parseFromSlice(std.json.Value, a,
            \\{"type":"object","properties":{"a":{"type":"boolean"}},"required":["a"],"additionalProperties":false}
        , .{});
        defer parsed.deinit();
        self.schema = try json_schema.parse(a, parsed.value);
        errdefer self.schema.deinit();
        self.grammar = try json_grammar.Grammar.init(a, &self.schema);
        self.candidates = .{ think_close, think_close_json, think_close_bad };
        self.proto = .{};
        try testing.expect(self.proto.setCloser(rp.BARE_THINK_CLOSER));
        self.proto.closer_span_candidates = &self.candidates;
        self.pstate = .{ .phase = start };
    }

    fn deinit(self: *Fixture) void {
        self.grammar.deinit();
        self.schema.deinit();
        self.tb.deinit();
    }

    fn view(self: *Fixture) View {
        return .{ .grammar = &self.grammar, .token_bytes = &self.tb, .proto = &self.proto, .pstate = &self.pstate, .eos_ids = &.{eos} };
    }
};

fn rowOf(masks: []const bool, r: usize) []const bool {
    return masks[r * Fixture.words.len ..][0..Fixture.words.len];
}

fn run(fx: *Fixture, t1: u32, drafts: []const u32, masks: []bool) !Planned {
    return plan(fx.view(), t1, drafts, masks, Fixture.words.len);
}

test "plan: each row takes the mask serial decode builds after the drafts before it, and the live state stays put" {
    var fx: Fixture = undefined;
    try fx.init(.json_body);
    defer fx.deinit();
    var masks: [4 * Fixture.words.len]bool = undefined;
    const depth = fx.grammar.stack_len;

    const planned = try run(&fx, Fixture.open_brace, &.{ Fixture.quote, Fixture.key_a, Fixture.prose }, &masks);
    try testing.expectEqual(@as(usize, 3), planned.rows);
    try testing.expect(planned.masked);
    try testing.expect(rowOf(&masks, 0)[Fixture.quote] and !rowOf(&masks, 0)[Fixture.prose] and !rowOf(&masks, 0)[Fixture.yes]);
    try testing.expect(rowOf(&masks, 1)[Fixture.key_a] and !rowOf(&masks, 1)[Fixture.quote]);
    try testing.expect(rowOf(&masks, 2)[Fixture.quote] and !rowOf(&masks, 2)[Fixture.key_a]);
    try testing.expectEqual(depth, fx.grammar.stack_len);
    try testing.expect((try maskFor(fx.view(), masks[0..Fixture.words.len])) == .masked);
    try testing.expect(masks[Fixture.open_brace] and !masks[Fixture.quote]);
}

test "plan: the first draft its row forbids is dropped with every draft after it" {
    var fx: Fixture = undefined;
    try fx.init(.json_body);
    defer fx.deinit();
    var masks: [4 * Fixture.words.len]bool = undefined;
    const planned = try run(&fx, Fixture.open_brace, &.{ Fixture.prose, Fixture.quote, Fixture.key_a }, &masks);
    try testing.expectEqual(@as(usize, 1), planned.rows);
}

test "plan: EOS is a draft only once the grammar is complete, and ends the chunk" {
    var fx: Fixture = undefined;
    try fx.init(.json_body);
    defer fx.deinit();
    var masks: [9 * Fixture.words.len]bool = undefined;
    try testing.expectEqual(@as(usize, 1), (try run(&fx, Fixture.open_brace, &.{Fixture.eos}, &masks)).rows);
    const whole = [_]u32{ Fixture.quote, Fixture.key_a, Fixture.quote, Fixture.colon, Fixture.yes, Fixture.close_brace, Fixture.eos, Fixture.prose };
    try testing.expectEqual(@as(usize, 8), (try run(&fx, Fixture.open_brace, &whole, &masks)).rows);
}

test "plan: a dead grammar leaves every row open" {
    var fx: Fixture = undefined;
    try fx.init(.json_body);
    defer fx.deinit();
    fx.grammar.dead = true;
    var masks: [3 * Fixture.words.len]bool = undefined;
    const planned = try run(&fx, Fixture.prose, &.{ Fixture.prose, Fixture.yes }, &masks);
    try testing.expectEqual(@as(usize, 3), planned.rows);
    try testing.expect(!planned.masked);
    for (masks) |ok| try testing.expect(ok);
}

test "plan: reasoning rows are open until a close crosses with a payload the schema rejects" {
    var fx: Fixture = undefined;
    try fx.init(.reasoning);
    defer fx.deinit();
    var masks: [4 * Fixture.words.len]bool = undefined;
    const planned = try run(&fx, Fixture.prose, &.{ Fixture.prose, Fixture.yes }, &masks);
    try testing.expectEqual(@as(usize, 3), planned.rows);
    try testing.expect(planned.masked);
    try testing.expect(rowOf(&masks, 0)[Fixture.prose] and rowOf(&masks, 0)[Fixture.think_close_json]);
    try testing.expect(!rowOf(&masks, 0)[Fixture.think_close_bad]);
    // A draft that would cross with a payload the schema rejects ends the chunk, as does EOS: serial decode forces the boundary.
    try testing.expectEqual(@as(usize, 2), (try run(&fx, Fixture.prose, &.{ Fixture.prose, Fixture.think_close_bad, Fixture.prose }, &masks)).rows);
    try testing.expectEqual(@as(usize, 2), (try run(&fx, Fixture.prose, &.{ Fixture.prose, Fixture.eos }, &masks)).rows);
    try testing.expectEqual(@as(usize, 2), (try run(&fx, Fixture.prose, &.{ Fixture.prose, 0 }, &masks)).rows);
    try testing.expectEqual(rp.Phase.reasoning, fx.pstate.phase);
}

test "plan: past the close the rows take the JSON mask" {
    var fx: Fixture = undefined;
    try fx.init(.reasoning);
    defer fx.deinit();
    var masks: [5 * Fixture.words.len]bool = undefined;
    const drafts = [_]u32{ Fixture.prose, Fixture.think_close_json, Fixture.quote, Fixture.prose };
    const through = try run(&fx, Fixture.prose, &drafts, &masks);
    try testing.expectEqual(@as(usize, 4), through.rows);
    try testing.expect(rowOf(&masks, 2)[Fixture.quote] and !rowOf(&masks, 2)[Fixture.prose]);
    // A pending token that is itself the close hands the JSON mask to the first row.
    const closes = try run(&fx, Fixture.think_close_json, &.{ Fixture.quote, Fixture.key_a }, &masks);
    try testing.expectEqual(@as(usize, 3), closes.rows);
    try testing.expect(rowOf(&masks, 0)[Fixture.quote] and !rowOf(&masks, 0)[Fixture.prose]);
}

test "plan: rows behind a draft that cannot move the grammar reuse the previous row's mask" {
    var fx: Fixture = undefined;
    try fx.init(.json_body);
    defer fx.deinit();
    // A dead grammar masks nothing, so every row is open and every draft advances nothing: the
    // rows are copies of the first one instead of a fresh full-vocab walk each.
    fx.grammar.dead = true;
    var masks: [5 * Fixture.words.len]bool = undefined;
    const planned = try run(&fx, 0, &.{ 0, 0, 0 }, &masks);
    try testing.expectEqual(@as(usize, 4), planned.rows);
    try testing.expect(!planned.masked);
    for (1..4) |r| try testing.expectEqualSlices(bool, rowOf(&masks, 0), rowOf(&masks, r));
}

test "plan: a complete grammar reuses the row after an EOS draft, which carries no bytes" {
    var fx: Fixture = undefined;
    try fx.init(.json_body);
    defer fx.deinit();
    // Everything but the closing brace is committed; the pending `}` completes the grammar before row 0.
    for ("{\"a\":true") |b| try testing.expect(fx.grammar.acceptByte(b));
    try testing.expect(!fx.grammar.isComplete());
    var masks: [4 * Fixture.words.len]bool = undefined;
    const planned = try run(&fx, Fixture.close_brace, &.{ Fixture.eos, Fixture.prose }, &masks);
    try testing.expectEqual(@as(usize, 2), planned.rows);
    try testing.expectEqualSlices(bool, rowOf(&masks, 0), rowOf(&masks, 1));
    try testing.expect(rowOf(&masks, 0)[Fixture.eos]);
}

test "advance: the close reports the payload it carried and the state moves into the body" {
    var fx: Fixture = undefined;
    try fx.init(.reasoning);
    defer fx.deinit();
    const v = fx.view();
    try testing.expect(!(try advance(v, Fixture.prose)).crossed);
    const crossed = try advance(v, Fixture.think_close_json);
    try testing.expect(crossed.crossed);
    try testing.expectEqualStrings("{", crossed.suffix);
    try testing.expectEqual(rp.Phase.json_body, fx.pstate.phase);
    _ = try advance(v, Fixture.quote);
    try testing.expect(!fx.grammar.dead);
}

test "row_grammar: masks { and [ at depth 63 so constraints stay enforced through closing (M-01)" {
    const a = testing.allocator;
    const eos: u32 = 1;
    const open_brace: u32 = 2;
    const close_brace: u32 = 3;
    const open_bracket: u32 = 4;
    const close_bracket: u32 = 5;
    const quote: u32 = 6;
    const key_a: u32 = 7;
    const colon: u32 = 8;
    const yes: u32 = 9;
    const prose: u32 = 10;
    const words = [_]?[]const u8{ null, null, "{", "}", "[", "]", "\"", "a", ":", "true", "x" };

    var tb = try token_mask.TokenBytes.init(std.heap.ArenaAllocator.init(a), &words, eos);
    defer tb.deinit();

    // Free-form object (`additionalProperties: true`): previously advancing to depth 64 opened `{`
    // and then dead-ended on `"a":` (0 allowed tokens -> `grammar.dead = true` -> `.open`).
    const parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"object\",\"additionalProperties\":true}", .{});
    defer parsed.deinit();
    var schema = try json_schema.parse(a, parsed.value);
    defer schema.deinit();
    var grammar = try json_grammar.Grammar.init(a, &schema);
    defer grammar.deinit();
    var pstate: rp.State = .{ .phase = .json_body };
    const v: View = .{ .grammar = &grammar, .token_bytes = &tb, .proto = null, .pstate = &pstate, .eos_ids = &.{eos} };

    // Advance 63 nested `{"a":` levels (MAX_STACK - 1 = 63).
    const max_depth: usize = json_grammar.MAX_STACK - 1;
    for (0..max_depth) |_| {
        _ = try advance(v, open_brace);
        _ = try advance(v, quote);
        _ = try advance(v, key_a);
        _ = try advance(v, quote);
        _ = try advance(v, colon);
    }
    try testing.expect(!grammar.dead);

    var mask: [words.len]bool = undefined;
    try testing.expectEqual(Mask.masked, try maskFor(v, &mask));
    try testing.expect(!grammar.dead);
    try testing.expect(!mask[open_brace]);
    try testing.expect(!mask[open_bracket]);
    try testing.expect(!mask[prose]);
    try testing.expect(mask[yes]);

    // Speculative plan attempting `{` or `[` at depth 63 must cut the draft without disabling masks.
    var plan_masks: [3 * words.len]bool = undefined;
    const planned_brace = try plan(v, yes, &.{ close_brace, open_brace }, &plan_masks, words.len);
    try testing.expectEqual(@as(usize, 2), planned_brace.rows);
    try testing.expect(planned_brace.masked);
    try testing.expect(!grammar.dead);

    // Also test direct plan at depth 63 when t1 is `:` and draft tries `{` or `[`.
    var grammar2 = try json_grammar.Grammar.init(a, &schema);
    defer grammar2.deinit();
    var pstate2: rp.State = .{ .phase = .json_body };
    const v2: View = .{ .grammar = &grammar2, .token_bytes = &tb, .proto = null, .pstate = &pstate2, .eos_ids = &.{eos} };
    for (0..max_depth - 1) |_| {
        _ = try advance(v2, open_brace);
        _ = try advance(v2, quote);
        _ = try advance(v2, key_a);
        _ = try advance(v2, quote);
        _ = try advance(v2, colon);
    }
    _ = try advance(v2, open_brace);
    _ = try advance(v2, quote);
    _ = try advance(v2, key_a);
    _ = try advance(v2, quote);
    const cut_brace = try plan(v2, colon, &.{ open_brace, quote }, &plan_masks, words.len);
    try testing.expectEqual(@as(usize, 1), cut_brace.rows);
    try testing.expect(cut_brace.masked);
    try testing.expect(!plan_masks[open_brace]);
    try testing.expect(!plan_masks[open_bracket]);
    const cut_bracket = try plan(v2, colon, &.{ open_bracket, close_bracket }, &plan_masks, words.len);
    try testing.expectEqual(@as(usize, 1), cut_bracket.rows);

    // Emit leaf scalar and close all 63 objects; constraints stay active through EOS.
    _ = try advance(v, yes);
    for (0..max_depth) |_| {
        try testing.expectEqual(Mask.masked, try maskFor(v, &mask));
        try testing.expect(mask[close_brace]);
        try testing.expect(!mask[prose]);
        _ = try advance(v, close_brace);
    }
    try testing.expect(!grammar.dead);
    try testing.expect(grammar.isComplete());
    try testing.expectEqual(Mask.masked, try maskFor(v, &mask));
    try testing.expect(mask[eos]);
    try testing.expect(!mask[open_brace]);
    try testing.expect(!mask[prose]);
}

test "row_grammar: min_depth prevents dead-ends on required nested containers and minItems>=1 container arrays (M-01)" {
    const a = testing.allocator;
    const eos: u32 = 1;
    const open_brace: u32 = 2;
    const close_brace: u32 = 3;
    const open_bracket: u32 = 4;
    const close_bracket: u32 = 5;
    const quote: u32 = 6;
    const key_c: u32 = 7;
    const key_meta: u32 = 8;
    const key_items: u32 = 9;
    const colon: u32 = 10;
    const comma: u32 = 11;
    const prose: u32 = 12;
    const words = [_]?[]const u8{ null, null, "{", "}", "[", "]", "\"", "c", "meta", "items", ":", ",", "x" };

    var tb = try token_mask.TokenBytes.init(std.heap.ArenaAllocator.init(a), &words, eos);
    defer tb.deinit();

    // Repro 1: recursive object with required nested object `meta` (`min_depth = 2`).
    {
        const parsed = try std.json.parseFromSlice(
            std.json.Value,
            a,
            "{\"type\":\"object\",\"properties\":{\"c\":{\"$ref\":\"#\"},\"meta\":{\"type\":\"object\",\"additionalProperties\":false}},\"required\":[\"meta\"],\"additionalProperties\":false}",
            .{},
        );
        defer parsed.deinit();
        var schema = try json_schema.parse(a, parsed.value);
        defer schema.deinit();
        var grammar = try json_grammar.Grammar.init(a, &schema);
        defer grammar.deinit();
        var pstate: rp.State = .{ .phase = .json_body };
        const v: View = .{ .grammar = &grammar, .token_bytes = &tb, .proto = null, .pstate = &pstate, .eos_ids = &.{eos} };

        for (0..json_grammar.MAX_STACK - 3) |_| {
            _ = try advance(v, open_brace);
            _ = try advance(v, quote);
            _ = try advance(v, key_c);
            _ = try advance(v, quote);
            _ = try advance(v, colon);
        }
        _ = try advance(v, open_brace);
        _ = try advance(v, quote);

        var mask: [words.len]bool = undefined;
        try testing.expectEqual(Mask.masked, try maskFor(v, &mask));
        try testing.expect(!grammar.dead);
        try testing.expect(!mask[key_c]);
        try testing.expect(mask[key_meta]);
        try testing.expect(!mask[prose]);

        // Emit `"meta":{}` and close all outer levels with `,"meta":{}}` while staying masked.
        _ = try advance(v, key_meta);
        _ = try advance(v, quote);
        _ = try advance(v, colon);
        _ = try advance(v, open_brace);
        _ = try advance(v, close_brace);
        try testing.expectEqual(Mask.masked, try maskFor(v, &mask));
        try testing.expect(!mask[comma]);
        try testing.expect(mask[close_brace]);
        _ = try advance(v, close_brace);
        for (0..json_grammar.MAX_STACK - 3) |_| {
            _ = try advance(v, comma);
            _ = try advance(v, quote);
            _ = try advance(v, key_meta);
            _ = try advance(v, quote);
            _ = try advance(v, colon);
            _ = try advance(v, open_brace);
            _ = try advance(v, close_brace);
            _ = try advance(v, close_brace);
        }
        try testing.expect(!grammar.dead);
        try testing.expect(grammar.isComplete());
        try testing.expectEqual(Mask.masked, try maskFor(v, &mask));
        try testing.expect(mask[eos]);
    }

    // Repro 2: recursive object with optional `items` (`minItems: 1`, `items: {type: object}`, `min_depth = 2`).
    {
        const parsed = try std.json.parseFromSlice(
            std.json.Value,
            a,
            "{\"type\":\"object\",\"properties\":{\"c\":{\"$ref\":\"#\"},\"items\":{\"type\":\"array\",\"items\":{\"type\":\"object\"},\"minItems\":1}},\"additionalProperties\":false}",
            .{},
        );
        defer parsed.deinit();
        var schema = try json_schema.parse(a, parsed.value);
        defer schema.deinit();
        var grammar = try json_grammar.Grammar.init(a, &schema);
        defer grammar.deinit();
        var pstate: rp.State = .{ .phase = .json_body };
        const v: View = .{ .grammar = &grammar, .token_bytes = &tb, .proto = null, .pstate = &pstate, .eos_ids = &.{eos} };

        for (0..json_grammar.MAX_STACK - 3) |_| {
            _ = try advance(v, open_brace);
            _ = try advance(v, quote);
            _ = try advance(v, key_c);
            _ = try advance(v, quote);
            _ = try advance(v, colon);
        }
        _ = try advance(v, open_brace);
        _ = try advance(v, quote);

        var mask: [words.len]bool = undefined;
        try testing.expectEqual(Mask.masked, try maskFor(v, &mask));
        try testing.expect(!grammar.dead);
        try testing.expect(!mask[key_items]);
        try testing.expect(mask[key_c]);
        try testing.expect(!mask[open_bracket]);
        try testing.expect(!mask[close_bracket]);

        // Speculative plan attempting `items` at frame 62 must be cut immediately without disabling masks.
        var plan_masks: [3 * words.len]bool = undefined;
        const cut_items = try plan(v, key_c, &.{ quote, colon }, &plan_masks, words.len);
        try testing.expectEqual(@as(usize, 3), cut_items.rows);
        try testing.expect(cut_items.masked);
        try testing.expect(!grammar.dead);

        _ = try advance(v, key_c);
        _ = try advance(v, quote);
        _ = try advance(v, colon);
        _ = try advance(v, open_brace);
        try testing.expectEqual(Mask.masked, try maskFor(v, &mask));
        try testing.expect(!mask[quote]);
        try testing.expect(mask[close_brace]);
        _ = try advance(v, close_brace);
        for (0..json_grammar.MAX_STACK - 2) |_| _ = try advance(v, close_brace);
        try testing.expect(!grammar.dead);
        try testing.expect(grammar.isComplete());
    }
}

test "R5C-05: row_grammar must not dead-end (grammar.dead) at MAX_STACK on required container-only anyOf property" {
    const a = testing.allocator;
    const eos: u32 = 1;
    const open_brace: u32 = 2;
    const quote: u32 = 6;
    const key_c: u32 = 7;
    const key_meta: u32 = 8;
    const colon: u32 = 9;
    const words = [_]?[]const u8{ null, null, "{", "}", "[", "]", "\"", "c", "meta", ":", "x" };

    var tb = try token_mask.TokenBytes.init(std.heap.ArenaAllocator.init(a), &words, eos);
    defer tb.deinit();

    const parsed = try std.json.parseFromSlice(
        std.json.Value,
        a,
        "{\"type\":\"object\",\"properties\":{\"c\":{\"$ref\":\"#\"},\"meta\":{\"anyOf\":[{\"type\":\"object\",\"additionalProperties\":false},{\"type\":\"array\"}]}},\"required\":[\"meta\"],\"additionalProperties\":false}",
        .{},
    );
    defer parsed.deinit();
    var schema = try json_schema.parse(a, parsed.value);
    defer schema.deinit();
    var grammar = try json_grammar.Grammar.init(a, &schema);
    defer grammar.deinit();
    var pstate: rp.State = .{ .phase = .json_body };
    const v: View = .{ .grammar = &grammar, .token_bytes = &tb, .proto = null, .pstate = &pstate, .eos_ids = &.{eos} };

    // Descend to depth MAX_STACK - 2 (`len == 62`), where opening `"c"` would leave only 1 frame and dead-end on required `"meta"`.
    for (0..json_grammar.MAX_STACK - 3) |_| {
        _ = try advance(v, open_brace);
        _ = try advance(v, quote);
        _ = try advance(v, key_c);
        _ = try advance(v, quote);
        _ = try advance(v, colon);
    }
    _ = try advance(v, open_brace);
    _ = try advance(v, quote);

    var mask: [words.len]bool = undefined;
    try testing.expectEqual(Mask.masked, try maskFor(v, &mask));
    try testing.expect(!grammar.dead);
    // `"c"` must be masked out here so the decoder cannot enter frame 63 where `"meta"` would have 0 valid tokens (`grammar.dead = true`).
    try testing.expect(!mask[key_c]);
    try testing.expect(mask[key_meta]);
}

test "R5C-10: stringBodyRoom returns null after high surrogate so token_mask forbids plain bytes and closing quote" {
    const a = testing.allocator;
    const eos: u32 = 1;
    const tok_prefix: u32 = 2; // {"s":"\uD83D
    const tok_plain: u32 = 3; // a
    const tok_quote: u32 = 4; // "
    const tok_bs: u32 = 5; // \
    const tok_low: u32 = 6; // \uDE00
    const tok_close: u32 = 7; // "}
    const words = [_]?[]const u8{ null, null, "{\"s\":\"\\uD83D", "a", "\"", "\\", "\\uDE00", "\"}" };

    var tb = try token_mask.TokenBytes.init(std.heap.ArenaAllocator.init(a), &words, eos);
    defer tb.deinit();

    const parsed = try std.json.parseFromSlice(
        std.json.Value,
        a,
        "{\"type\":\"object\",\"properties\":{\"s\":{\"type\":\"string\"}},\"required\":[\"s\"],\"additionalProperties\":false}",
        .{},
    );
    defer parsed.deinit();
    var schema = try json_schema.parse(a, parsed.value);
    defer schema.deinit();
    var grammar = try json_grammar.Grammar.init(a, &schema);
    defer grammar.deinit();
    var pstate: rp.State = .{ .phase = .json_body };
    const v: View = .{ .grammar = &grammar, .token_bytes = &tb, .proto = null, .pstate = &pstate, .eos_ids = &.{eos} };

    _ = try advance(v, tok_prefix);
    try testing.expect(!grammar.dead);
    try testing.expectEqual(@as(?u32, null), grammar.stringBodyRoom());

    var mask: [words.len]bool = undefined;
    try testing.expectEqual(Mask.masked, try maskFor(v, &mask));
    try testing.expect(!mask[tok_plain]);
    try testing.expect(!mask[tok_quote]);
    try testing.expect(mask[tok_bs]);
    try testing.expect(mask[tok_low]);

    _ = try advance(v, tok_low);
    _ = try advance(v, tok_close);
    try testing.expect(!grammar.dead);
    try testing.expect(grammar.isComplete());
}

test "row_grammar.maskFor: padded logit-vocab mask preserves false tail in both reasoning and json_body phases" {
    const a = testing.allocator;
    var fx: Fixture = undefined;
    try fx.init(.reasoning);
    defer fx.deinit();

    const padded_len = Fixture.words.len + 11;
    const padded_mask = try a.alloc(bool, padded_len);
    defer a.free(padded_mask);
    @memset(padded_mask, false);

    // In reasoning phase with an invalid close-crossing candidate (`think_close_bad`), maskFor must slice
    // to `token_bytes.bytes.len` so `applyReasoningMask` neither asserts nor overwrites the false padding tail.
    try testing.expectEqual(Mask.masked, try maskFor(fx.view(), padded_mask));
    try testing.expect(!padded_mask[Fixture.think_close_bad]);
    try testing.expect(padded_mask[Fixture.think_close_json]);
    for (padded_mask[Fixture.words.len..]) |tail_bit| try testing.expect(!tail_bit);

    // Transition to json_body and verify maskFor also preserves the false padding tail.
    _ = try advance(fx.view(), Fixture.think_close_json);
    try testing.expectEqual(rp.Phase.json_body, fx.pstate.phase);
    try testing.expectEqual(Mask.masked, try maskFor(fx.view(), padded_mask));
    try testing.expect(padded_mask[Fixture.quote]);
    for (padded_mask[Fixture.words.len..]) |tail_bit| try testing.expect(!tail_bit);
}
