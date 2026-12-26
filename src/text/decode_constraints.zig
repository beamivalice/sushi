//! MLX-free decode-time constraints: grammar (`Constraint`, `SchemaConstraint`), forced tool calls (`CallForce`),
//! and thinking budgets (`ThinkBound`). Leaf module shared by sampling, planning, generation, and HTTP surfaces
//! without depending on MLX, `sampler.zig`, or `generate.zig`.
const std = @import("std");
const json_grammar = @import("json_grammar.zig");
const json_schema = @import("json_schema.zig");
const token_mask = @import("token_mask.zig");
const rp_mod = @import("../reasoning_protocol.zig");
const abi = @import("../text_chat_abi.zig");

/// Grammar-constrained sampling state. The caller owns `grammar`, `token_bytes`,
/// and `mask_buf`; the generator only reads them. `mask_buf.len` must equal
/// `token_bytes.bytes.len` (the tokenizer's vocab size).
pub const Constraint = struct {
    grammar: *json_grammar.Grammar,
    token_bytes: *const token_mask.TokenBytes,
    mask_buf: []bool,
    /// Final-answer grammars normally apply at token 0 (thinking-off and all
    /// prompt-committed content channels). A reasoning protocol instead makes
    /// generation start in the model's channel machinery: either inside an
    /// already-open reasoning block (prompt-opened) or at the unresolved
    /// opener choice. The protocol state drives the phase switches below.
    proto: ?*const rp_mod.Protocol = null,
    pstate: rp_mod.State = .{},
    /// Where the constrained payload begins in the generated stream — the
    /// authoritative reasoning→answer boundary the response emitters route
    /// on. Set exactly once, at the transition; `null` until then.
    pending_span: ?rp_mod.ConstraintSpan = null,
    /// The loaded model's drafter verifies rows under per-row masks (`row_grammar`), so this request may speculate.
    row_masks: bool = false,

    /// Whether drafter rounds can serve this constraint: the protocol never reaches a channel header or an opener
    /// choice.
    pub fn rowsDraftable(self: *const Constraint) bool {
        if (!self.row_masks) return false;
        const proto = self.proto orelse return true;
        return proto.header_len == 0 and (self.pstate.phase == .reasoning or self.pstate.phase == .json_body);
    }

    /// Defined-vocab prefix of `mask_buf` written by `token_mask.buildMask` and reasoning masks
    /// (any trailing padding up to `logits_vocab_size` stays permanently `false`).
    pub inline fn activeMask(self: *const Constraint) []bool {
        return self.mask_buf[0..self.token_bytes.bytes.len];
    }
};

/// Whether a reasoning protocol routes the request's reply (`Constraint.proto`): its payload is authoritative, so marker
/// text inside it is data and no surface normalizes it (`reply.Ask.normalize`), streamed or not.
pub fn payloadRouted(constraint: ?*const Constraint) bool {
    const c = constraint orelse return false;
    return c.proto != null;
}

/// A forced recovery must leave room for the whole remaining transition AND
/// at least one constrained answer token. At the ordinary completion cap the
/// caller keeps the existing length-stop behavior — no reserve is created.
pub const forcedBoundaryCanContinue = abi.forcedBoundaryCanContinue;

/// RAII bundle for grammar-constrained sampling. Owns the heap-pinned parsed
/// schema, grammar state machine, and per-step mask buffer, plus protocol
/// routing metadata. Contains zero self-referential pointers (safe to move by
/// value before deriving a borrowed `Constraint` via `sc.view()`).
pub const SchemaConstraint = struct {
    schema: *json_schema.Schema,
    grammar: json_grammar.Grammar,
    mask_buf: []bool,
    token_bytes: *const token_mask.TokenBytes,
    proto: ?*const rp_mod.Protocol = null,
    pstate: rp_mod.State = .{},
    pending_span: ?rp_mod.ConstraintSpan = null,
    row_masks: bool = false,
    allocator: std.mem.Allocator,

    /// Initialize in-place from a JSON schema value. On failure, any partial
    /// allocations made during this call are freed and the struct is left
    /// undefined (do not call `deinit`).
    pub fn initFromValue(
        self: *SchemaConstraint,
        allocator: std.mem.Allocator,
        schema_value: std.json.Value,
        token_bytes: *const token_mask.TokenBytes,
    ) !void {
        return self.initFromValueWithVocab(allocator, schema_value, token_bytes, token_bytes.bytes.len);
    }

    /// Like `initFromValue`, sizing `mask_buf` to `@max(token_bytes.bytes.len, logits_vocab_size)`
    /// once at init with a pre-zeroed padding tail so `sampler.applyGrammarMask` never allocates
    /// or copies per token on padded-vocab checkpoints.
    pub fn initFromValueWithVocab(
        self: *SchemaConstraint,
        allocator: std.mem.Allocator,
        schema_value: std.json.Value,
        token_bytes: *const token_mask.TokenBytes,
        logits_vocab_size: usize,
    ) !void {
        self.allocator = allocator;
        const schema_ptr = try allocator.create(json_schema.Schema);
        errdefer allocator.destroy(schema_ptr);
        schema_ptr.* = try json_schema.parse(allocator, schema_value);
        errdefer schema_ptr.deinit();
        self.schema = schema_ptr;

        self.grammar = try json_grammar.Grammar.init(allocator, self.schema);
        errdefer self.grammar.deinit();

        const mask_len = @max(token_bytes.bytes.len, logits_vocab_size);
        self.mask_buf = try allocator.alloc(bool, mask_len);
        errdefer allocator.free(self.mask_buf);
        if (mask_len > token_bytes.bytes.len) {
            @memset(self.mask_buf[token_bytes.bytes.len..], false);
        }

        self.token_bytes = token_bytes;
        self.proto = null;
        self.pstate = .{};
        self.pending_span = null;
        self.row_masks = false;
    }

    pub fn deinit(self: *SchemaConstraint) void {
        self.allocator.free(self.mask_buf);
        self.grammar.deinit();
        self.schema.deinit();
        self.allocator.destroy(self.schema);
    }

    /// Route this request through a resolved reasoning protocol. Must be
    /// called before generation starts; the protocol is a per-request value
    /// the caller keeps alive (the Constraint borrows it).
    pub fn deferWithProtocol(self: *SchemaConstraint, proto: *const rp_mod.Protocol) void {
        self.proto = proto;
        self.pstate = proto.startState();
        self.pending_span = if (self.pstate.phase == .json_body) .{ .token_index = 0, .byte_offset = 0 } else null;
    }

    /// Borrows a `Constraint` view pointing into `self` (the caller keeps `self`
    /// pinned while the returned `Constraint` is in use).
    pub fn view(self: *SchemaConstraint) Constraint {
        return .{
            .grammar = &self.grammar,
            .token_bytes = self.token_bytes,
            .mask_buf = self.mask_buf,
            .proto = self.proto,
            .pstate = self.pstate,
            .pending_span = self.pending_span,
            .row_masks = self.row_masks,
        };
    }
};

/// A forced tool call (`tool_choice` required or named) enforced while
/// decoding: the thought runs free, and the position after its closer (or
/// token 0 when the prompt already closed it) is `forced` instead of a sample.
/// For `required` the name follows as one of `names`, the model choosing among
/// the ids that continue one. Handler-owned like `ThinkBound`; every successor
/// decision consults `decide`, which reads the published tokens incrementally.
pub const CallForce = abi.CallForce;

pub const ThinkBound = abi.ThinkBound;

const testing = std.testing;

test "forced recovery leaves room for the whole transition and one answer token" {
    try testing.expect(forcedBoundaryCanContinue(0, 2, 1));
    try testing.expect(forcedBoundaryCanContinue(8, 10, 1));
    try testing.expect(!forcedBoundaryCanContinue(0, 1, 1));
    try testing.expect(!forcedBoundaryCanContinue(9, 10, 1));
    // A multi-token transition plans against the WHOLE sequence.
    try testing.expect(forcedBoundaryCanContinue(0, 4, 3));
    try testing.expect(!forcedBoundaryCanContinue(0, 3, 3));
    // An in-place activation needs no transition token.
    try testing.expect(forcedBoundaryCanContinue(0, 1, 0));
}

test "forcedBoundaryCanContinue: u32 max tokens saturates without overflowing + 1" {
    const ok = forcedBoundaryCanContinue(std.math.maxInt(u32), std.math.maxInt(u32), 0);
    try testing.expect(!ok);
}

test "forcedBoundaryCanContinue: transition_tokens above maxInt(u32) returns false without cast panic" {
    var huge: usize = @as(usize, std.math.maxInt(u32)) + 1;
    std.mem.doNotOptimizeAway(&huge);
    const ok = forcedBoundaryCanContinue(0, 100, huge);
    try testing.expect(!ok);
}

test "CallForce: a required call names one of the declared functions, the model picking among them" {
    const CLOSE: u32 = 901;
    const t = testing;
    const head = [_]u32{ 10, 11 }; // the call up to the name
    // Each declared name as ids, its closing delimiter included.
    const get_time = [_]u32{ 20, 21, 30 };
    const get_weather = [_]u32{ 20, 22, 30 };
    const list_files = [_]u32{ 23, 30 };
    const names = [_][]const u32{ &get_time, &get_weather, &list_files };
    var choices: [names.len]u32 = undefined;
    var cf = CallForce{ .forced = &head, .call_at = 0, .closer_id = CLOSE, .phase = .answer, .last = CLOSE, .names = &names, .choice_buf = &choices };

    var gen = std.ArrayList(u32).empty;
    defer gen.deinit(t.allocator);
    for (head) |want| {
        try t.expectEqual(want, cf.decide(gen.items).force);
        try gen.append(t.allocator, want);
    }
    try t.expectEqualSlices(u32, &.{ 20, 23 }, cf.decide(gen.items).choose);
    try gen.append(t.allocator, 20); // the model's pick
    try t.expectEqualSlices(u32, &.{ 21, 22 }, cf.decide(gen.items).choose);
    try gen.append(t.allocator, 22);
    try t.expect(cf.pending());
    try t.expectEqual(@as(u32, 30), cf.decide(gen.items).force);
    try gen.append(t.allocator, 30);
    try t.expect(cf.decide(gen.items) == .sample);
    try t.expect(!cf.pending());
}

/// Ids a CallForce commits after `published`, each published in turn, until it samples.
fn drainCallForce(cf: *CallForce, published: []const u32) ![]u32 {
    var gen = std.ArrayList(u32).empty;
    defer gen.deinit(testing.allocator);
    try gen.appendSlice(testing.allocator, published);
    while (true) switch (cf.decide(gen.items)) {
        .force => |id| try gen.append(testing.allocator, id),
        .sample => break,
        .choose => return error.UnexpectedChoice,
    };
    return testing.allocator.dupe(u32, gen.items[published.len..]);
}

test "CallForce: the call follows the closed thought, every other position samples" {
    const OPEN: u32 = 900;
    const CLOSE: u32 = 901;
    const NL2: u32 = 271;
    const forced = [_]u32{ NL2, 10, 11, 12 }; // separator, then the call
    const call = forced[1..];
    const t = testing;

    // A prompt-opened thought runs free; the closer brings the separator and the call.
    {
        var cf = CallForce{ .forced = &forced, .call_at = 1, .closer_id = CLOSE, .phase = .thinking, .last = 5 };
        try t.expect(cf.pending());
        try t.expect(cf.decide(&.{ 1, 2 }) == .sample);
        const got = try drainCallForce(&cf, &.{ 1, 2, CLOSE });
        defer t.allocator.free(got);
        try t.expectEqualSlices(u32, &forced, got);
        try t.expect(!cf.pending());
    }
    // A thought the prompt closed on the closer itself: from token 0, separator first.
    {
        var cf = CallForce{ .forced = &forced, .call_at = 1, .closer_id = CLOSE, .phase = .answer, .last = CLOSE };
        const got = try drainCallForce(&cf, &.{});
        defer t.allocator.free(got);
        try t.expectEqualSlices(u32, &forced, got);
    }
    // The prompt already wrote the separator: only the call.
    {
        var cf = CallForce{ .forced = &forced, .call_at = 1, .closer_id = CLOSE, .phase = .answer, .last = NL2 };
        const got = try drainCallForce(&cf, &.{});
        defer t.allocator.free(got);
        try t.expectEqualSlices(u32, call, got);
    }
    // A reasoning-budget commit already wrote the separator after the closer.
    {
        var cf = CallForce{ .forced = &forced, .call_at = 1, .closer_id = CLOSE, .phase = .thinking, .last = 5 };
        const got = try drainCallForce(&cf, &.{ 1, CLOSE, NL2 });
        defer t.allocator.free(got);
        try t.expectEqualSlices(u32, call, got);
    }
    // The template leaves the opener to the model: it is committed at token 0,
    // the thought then runs free until its closer.
    {
        var cf = CallForce{ .forced = &forced, .call_at = 1, .closer_id = CLOSE, .opener = .{OPEN}, .phase = .open, .last = 5 };
        const first = try drainCallForce(&cf, &.{});
        defer t.allocator.free(first);
        try t.expectEqualSlices(u32, &.{OPEN}, first);
        try t.expect(cf.decide(&.{ OPEN, 1, 2 }) == .sample);
        const got = try drainCallForce(&cf, &.{ OPEN, 1, 2, CLOSE });
        defer t.allocator.free(got);
        try t.expectEqualSlices(u32, &forced, got);
    }
}

test "CallForce: transitioning from answer to name with an empty forced prefix enforces the name immediately" {
    const t = testing;
    const CLOSE: u32 = 901;
    const name_a = [_]u32{ 100, 101 };
    const name_b = [_]u32{ 200, 201 };
    const names = [_][]const u32{ &name_a, &name_b };
    var choice_buf: [2]u32 = undefined;

    // Empty forced slice with multiple declared tool names must return .choose immediately, never .sample.
    {
        var cf = CallForce{
            .forced = &.{},
            .call_at = 0,
            .closer_id = CLOSE,
            .phase = .answer,
            .last = CLOSE,
            .names = &names,
            .choice_buf = &choice_buf,
        };
        const d = cf.decide(&.{});
        switch (d) {
            .choose => |ids| try t.expectEqualSlices(u32, &.{ 100, 200 }, ids),
            else => return error.TestUnexpectedResult,
        }
    }
    // Non-empty forced slice where call_at == forced.len and prompt already wrote the separator (not after_closer):
    // single tool name must immediately force its first token without leaking a sampled token.
    {
        const single = [_][]const u32{&name_a};
        const sep = [_]u32{271};
        var cf = CallForce{
            .forced = &sep,
            .call_at = 1,
            .closer_id = CLOSE,
            .phase = .answer,
            .last = 271,
            .names = &single,
            .choice_buf = &choice_buf,
        };
        const d = cf.decide(&.{});
        try t.expectEqual(CallForce.Decision{ .force = 100 }, d);
    }
    // Transitioning .thinking -> .answer -> .name in one decide call with empty forced prefix and full drain to .done.
    {
        const single = [_][]const u32{&name_a};
        var cf = CallForce{
            .forced = &.{},
            .call_at = 0,
            .closer_id = CLOSE,
            .phase = .thinking,
            .last = 5,
            .names = &single,
            .choice_buf = &choice_buf,
        };
        try t.expectEqual(CallForce.Decision.sample, cf.decide(&.{ 1, 2 }));
        try t.expectEqual(CallForce.Decision{ .force = 100 }, cf.decide(&.{ 1, 2, CLOSE }));
        try t.expectEqual(CallForce.Decision{ .force = 101 }, cf.decide(&.{ 1, 2, CLOSE, 100 }));
        try t.expectEqual(CallForce.Decision.sample, cf.decide(&.{ 1, 2, CLOSE, 100, 101 }));
        try t.expect(!cf.pending());
    }
}

test "ThinkBound: counts only tokens inside the think block and fires at the budget" {
    const OPEN: u32 = 10;
    const CLOSE: u32 = 11;
    const forced = [_]u32{ 30, 31, CLOSE, 32 };
    var tb = ThinkBound{ .budget = 3, .opener_id = OPEN, .closer_id = CLOSE, .forced = &forced, .in_think = false };

    // Content before any opener never counts.
    tb.observe(&[_]u32{ 1, 2, 3, 4, 5 });
    try testing.expect(!tb.due());

    // Opened by the model: the budget counts from the opener.
    tb.observe(&[_]u32{ 1, 2, 3, 4, 5, OPEN, 6, 7 });
    try testing.expect(!tb.due());
    tb.observe(&[_]u32{ 1, 2, 3, 4, 5, OPEN, 6, 7, 8 });
    try testing.expect(tb.due());

    // A model that closed on its own is never forced.
    var closed = ThinkBound{ .budget = 3, .opener_id = OPEN, .closer_id = CLOSE, .forced = &forced, .in_think = true };
    closed.observe(&[_]u32{ 6, 7, CLOSE, 8, 9, 10, 11 });
    try testing.expect(!closed.due());

    // Prompt-opened: the count starts at token 0 and the forced closer ends it.
    var po = ThinkBound{ .budget = 2, .opener_id = null, .closer_id = CLOSE, .forced = &forced, .in_think = true };
    po.observe(&[_]u32{ 6, 7 });
    try testing.expect(po.due());
    po.fired = true;
    po.observe(&[_]u32{ 6, 7, 30, 31, CLOSE, 32, 40 });
    try testing.expect(!po.in_think);
    try testing.expect(!po.due());
}

test "SchemaConstraint: initFromValue + view() wires Constraint without self-ref field and deferWithProtocol routes payload" {
    comptime std.debug.assert(!@hasField(SchemaConstraint, "constraint"));
    const a = testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}},\"required\":[\"ok\"]}", .{});
    defer parsed.deinit();

    var arena = std.heap.ArenaAllocator.init(a);
    const bytes = try arena.allocator().dupe(?[]const u8, &.{ "{", "}", "\"ok\"", ":", "true", null });
    var tb = try token_mask.TokenBytes.init(arena, bytes, 5);
    defer tb.deinit();

    var sc: SchemaConstraint = undefined;
    try sc.initFromValue(a, parsed.value, &tb);
    defer sc.deinit();

    const c0 = sc.view();
    try testing.expectEqual(@as(usize, bytes.len), sc.mask_buf.len);
    try testing.expectEqual(&sc.grammar, c0.grammar);
    try testing.expectEqual(&tb, c0.token_bytes);
    try testing.expect(!payloadRouted(null));
    try testing.expect(!payloadRouted(&c0));
    try testing.expect(!c0.rowsDraftable());

    sc.row_masks = true;
    try testing.expect(sc.view().rowsDraftable());

    const proto = rp_mod.Protocol.jsonOnly();
    sc.deferWithProtocol(&proto);
    const c1 = sc.view();
    try testing.expect(payloadRouted(&c1));
    try testing.expectEqual(&proto, c1.proto.?);
    try testing.expectEqual(rp_mod.Phase.json_body, c1.pstate.phase);
    try testing.expectEqual(@as(usize, 0), c1.pending_span.?.token_index);
    try testing.expect(c1.rowsDraftable());
}

test "SchemaConstraint: initFromValueWithVocab pre-zeros padding tail and buildMask preserves it" {
    const a = testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}},\"required\":[\"ok\"]}", .{});
    defer parsed.deinit();

    var arena = std.heap.ArenaAllocator.init(a);
    const bytes = try arena.allocator().dupe(?[]const u8, &.{ "{", "}", "\"ok\"", ":", "true", null });
    var tb = try token_mask.TokenBytes.init(arena, bytes, 5);
    defer tb.deinit();

    const padded_vocab = bytes.len + 13;
    var sc: SchemaConstraint = undefined;
    try sc.initFromValueWithVocab(a, parsed.value, &tb, padded_vocab);
    defer sc.deinit();

    const c = sc.view();
    try testing.expectEqual(padded_vocab, sc.mask_buf.len);
    try testing.expectEqual(bytes.len, c.activeMask().len);
    for (sc.mask_buf[bytes.len..]) |b| try testing.expect(!b);

    const res = token_mask.buildMask(c.grammar, c.token_bytes, c.mask_buf);
    try testing.expectEqual(@as(u32, 1), res.allowed);
    try testing.expect(sc.mask_buf[0]); // "{"
    for (sc.mask_buf[bytes.len..]) |b| try testing.expect(!b);
}

test "SchemaConstraint: value move preserves grammar.schema and view() without dangling pointers" {
    const a = testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}},\"required\":[\"ok\"]}", .{});
    defer parsed.deinit();

    var arena = std.heap.ArenaAllocator.init(a);
    const bytes = try arena.allocator().dupe(?[]const u8, &.{ "{", "}", "\"ok\"", ":", "true", null });
    var tb = try token_mask.TokenBytes.init(arena, bytes, 5);
    defer tb.deinit();

    var sc_orig: SchemaConstraint = undefined;
    try sc_orig.initFromValue(a, parsed.value, &tb);
    var sc = sc_orig;
    sc_orig = undefined; // poison original stack slot to catch any self-referential pointer
    defer sc.deinit();

    try testing.expectEqual(@as(*const json_schema.Schema, sc.schema), sc.grammar.schema);

    const json_proto = rp_mod.Protocol.jsonOnly();
    sc.deferWithProtocol(&json_proto);
    try testing.expect(sc.pending_span != null);
    // Re-configuring with a non-json_body protocol clears pending_span instead of leaving stale state.
    var think_proto = rp_mod.Protocol{};
    try testing.expect(think_proto.setCloser(rp_mod.BARE_THINK_CLOSER));
    sc.deferWithProtocol(&think_proto);
    try testing.expect(sc.pending_span == null);

    const c = sc.view();
    try testing.expectEqual(&sc.grammar, c.grammar);
    const res = token_mask.buildMask(c.grammar, c.token_bytes, c.mask_buf);
    try testing.expectEqual(@as(u32, 1), res.allowed);
    try testing.expect(sc.mask_buf[0]);
}
