const std = @import("std");
const trunk = @import("trunk.zig");
const rp_mod = @import("reasoning_protocol.zig");
const testing = std.testing;
const decode_constraints = @import("decode_constraints.zig");
const drafter_rows = @import("drafter_rows.zig");
const sampler = @import("sampler.zig");
const CallForce = decode_constraints.CallForce;
const Constraint = decode_constraints.Constraint;
const SamplingParams = sampler.SamplingParams;
const drafterEligible = drafter_rows.eligible;
const penaltyActive = sampler.penaltyActive;

/// Per-prefill state for the adaptive width; lives on `runPrefill`'s stack. The policy is
/// `server.adaptivePrefillWidth`.
/// The one place a chosen width becomes the running width.
pub fn commitAdaptiveWidth(cur: *usize, st: *AdaptiveWidthState, w: u32) void {
    cur.* = w;
    st.transitions +|= 1;
    st.width_min = @min(st.width_min, w);
    st.width_max = @max(st.width_max, w);
}

pub const AdaptiveWidthState = struct {
    supporting: u8 = 0,
    /// One-way ratchet: a prefill that has stepped down never widens again.
    ratcheted: bool = false,
    transitions: u32 = 0,
    width_min: u32 = 0,
    width_max: u32 = 0,
    /// The prefill loop's end, in absolute positions: a candidate width is priced as the forward the loop runs at it
    /// there, a tail it absorbs included. Null prices the width alone.
    loop_end: ?usize = null,
    /// What the cache holds at the boundary the width is asked at (`KVCache.roomAt`): a chunk's growth is priced from it.
    room: trunk.Room = .{},
};

/// Why a request left speculative decoding for the rest of its generation.
pub const SpecDisableReason = enum {
    none,
    acceptance,
    max_ctx,
    /// A thinking budget closed the thought through a plain forward; the spec
    /// state is not resynced, the answer decodes regular.
    think_bound,
    /// The measured round cost more per token than a measured serial token (`MtpAdaptive`).
    adaptive,
};

/// Drafts an MTP round may carry so it emits at most `room` tokens (t1 plus accepted drafts) and the
/// bound fires at the token serial decode fires at. Null = no draft fits: the round runs serial.
pub fn mtpDraftCapForRoom(room: u32) ?u32 {
    return if (room > 1) room - 1 else null;
}

/// A hybrid request's restore point behind its generated thought's closer
/// ([engine-prefix-cache](../docs/engine-prefix-cache.md#thought-points)). The scheduler arms it after the prefill;
/// the speculative round that carries the closer is cut to end on it, and the state there joins the checkpoints.
pub const ThoughtPoint = struct {
    closer: u32,
    /// Positions a point may sit on: 1 where the recurrent state restores anywhere, the pool size on GLM.
    grid: u32,
    /// A thought shorter than this is cheaper to prefill than to keep.
    min_tokens: u32,
    /// Absolute position of the state the thought starts from.
    base: usize,
    state: State = .armed,
    /// Where the cut round leaves the state.
    at: usize = 0,

    pub const State = enum { armed, cut, taken, passed };
};

pub const ThoughtRound = union(enum) {
    /// The closer is not in the round: it runs whole.
    whole,
    /// The closer is in the round and no point can sit behind it.
    skip,
    /// Emit this many of the round's tokens, then take the point.
    keep: usize,
};

/// What a round whose emitted tokens `path` start at absolute position `anchor` does about the thought point: end on
/// the closer, or on the grid position at or below it.
pub fn thoughtRound(tp: ThoughtPoint, path: []const u32, anchor: usize) ThoughtRound {
    const at = std.mem.indexOfScalar(u32, path, tp.closer) orelse return .whole;
    const closer_pos = anchor + at;
    if (closer_pos -| tp.base < tp.min_tokens) return .skip;
    const end = (closer_pos + 1) / tp.grid * tp.grid;
    if (end <= anchor) return .skip;
    return .{ .keep = end - anchor };
}

/// Thoughts shorter than this are cheaper to prefill than to keep a state for.
pub const thought_point_min_tokens: u32 = 512;

/// How a template writes a thought's closer back: the Qwen template trims the thought and writes `\n</think>`, GLM's
/// writes the trimmed thought and `</think>`.
pub const CloserStyle = enum { newline_before_closer, bare_closer };

/// Does the next prompt repeat the generated thought? The server trims the reasoning it delivers and the template
/// trims it again, so a thought that starts in whitespace, or ends in any the style does not write, is re-rendered
/// differently. `first` is the thought's first token as text, `tail` its last two.
pub fn thoughtEdgesSurvive(style: CloserStyle, first: []const u8, tail: []const u8) bool {
    const white = struct {
        fn at(c: u8) bool {
            return c == ' ' or c == '\n' or c == '\t' or c == '\r';
        }
    }.at;
    if (first.len == 0 or white(first[0])) return false;
    return switch (style) {
        .bare_closer => tail.len > 0 and !white(tail[tail.len - 1]),
        .newline_before_closer => tail.len >= 2 and tail[tail.len - 1] == '\n' and !white(tail[tail.len - 2]),
    };
}

/// A finished request's restore point at the end of its reply, or why its entry has none
/// ([engine-prefix-cache](../docs/engine-prefix-cache.md#decode-end-points)).
pub const EndPoint = enum {
    taken,
    /// The last tokens came from serial decode, whose trunk runs ahead of what it committed.
    serial_finish,
    /// No end-of-turn token: a length cut, a stop string or a cancel; the next prompt does not repeat the reply as generated.
    not_eos,
    /// The template re-renders an edge of the reply differently.
    edges,
    failed,

    pub fn label(self: EndPoint) []const u8 {
        return switch (self) {
            .taken => "taken",
            .serial_finish => "serial-finish",
            .not_eos => "not-eos",
            .edges => "edges",
            .failed => "failed",
        };
    }
};

/// The state stands right behind the committed tokens only where a path that forwards nothing past them left it
/// (`stands_at`: an MTP round's end, a joined plain tick's end): serial decode forwards the token it samples before
/// it commits it.
pub fn endPointStands(stands_at: ?usize, trunk_pos: usize, committed: usize) bool {
    const at = stands_at orelse return false;
    return at == committed and trunk_pos == committed;
}

/// Does the next prompt repeat a generated reply through its last token? The template trims the thought and the
/// answer and writes `\n</think>\n\n` between them. `first` is the reply's first token as text, `answer` the two
/// tokens after a generated `</think>` (null without one, empty when the closer ends the reply), `last` its last token.
pub fn replyEdgesSurvive(first: []const u8, answer: ?[]const u8, last: []const u8) bool {
    if (first.len == 0 or isWhite(first[0])) return false;
    if (last.len == 0 or isWhite(last[last.len - 1])) return false;
    const after = answer orelse return true;
    if (after.len == 0) return true;
    if (!std.mem.startsWith(u8, after, "\n\n")) return false;
    return after.len == 2 or !isWhite(after[2]);
}

fn isWhite(c: u8) bool {
    return c == ' ' or c == '\n' or c == '\t' or c == '\r';
}

/// A round of `t1` and its `accepted` drafts, ending in `pending`, cut to emit `keep` tokens: the draft the round accepted
/// after the cut is the pending token, so the stream is the whole round's.
pub fn cutMtpRound(drafts: []const u32, accepted: u32, pending: u32, keep: usize) struct { accepted: u32, pending: u32 } {
    if (keep >= accepted + 1) return .{ .accepted = accepted, .pending = pending };
    return .{ .accepted = @intCast(keep - 1), .pending = drafts[keep - 1] };
}

/// A speculative decode step (DFlash / MTP) cannot honor a grammar
/// constraint — the drafts bypass the per-token grammar mask. The scheduler and server
/// already select a spec mode only when it is absent, but `nextDflash` /
/// `nextMtp` only *documented* that with `std.debug.assert`,
/// which compiles out in the ReleaseFast build users actually run (issue #97).
/// A future dispatch bug that let a constrained request reach a spec step would
/// then read the constrained branch's placeholder token as a real commit and
/// stream silently off-schema output as a normal 200. So the spec steps gate on
/// this real, release-enforced check and return `error.SpecDecodeUnsupported`
/// instead of asserting.
pub fn specDecodeUnsupported(sampling: SamplingParams) bool {
    return draftsRefused(sampling);
}

/// MTP rounds shift every verify row for a repeat, presence or frequency penalty (`penaltyShiftRows`), so
/// only what a draft run cannot honour keeps them off.
pub fn mtpUnsupported(sampling: SamplingParams) bool {
    return mtpRefusal(sampling) != null;
}

/// Why a request runs without MTP, for the log; null when MTP may run.
pub fn mtpRefusal(sampling: SamplingParams) ?[]const u8 {
    if (sampling.constraint) |c| if (!c.rowsDraftable()) return "grammar-constrained output";
    if (sampling.call_force != null) return "forced tool call";
    return null;
}

/// A grammar mask or a forced tool call decides tokens a draft run would skip past, and a
/// repeat, presence or frequency penalty reads ids no verify row has committed yet; only MTP shifts the rows.
pub fn draftsRefused(sampling: SamplingParams) bool {
    return sampling.constraint != null or sampling.call_force != null or penaltyActive(sampling);
}

/// Verify rows that end a round at the first `id` among `ids`; the trunk's own token after it is still the pending one.
pub fn rowsThroughId(ids: []const u32, id: ?u32) usize {
    const want = id orelse return ids.len;
    return if (std.mem.indexOfScalar(u32, ids, want)) |at| at + 1 else ids.len;
}

/// `rowsThroughId` for the first of several ids: an end-of-turn draft ends its round, as nothing after it is published.
pub fn rowsThroughAny(ids: []const u32, any: []const u32) usize {
    return if (std.mem.indexOfAny(u32, ids, any)) |at| at + 1 else ids.len;
}

test "rowsThroughAny: a round ends on the first id of the set, or runs whole" {
    try testing.expectEqual(@as(usize, 5), rowsThroughAny(&.{ 1, 2, 3, 4, 5 }, &.{}));
    try testing.expectEqual(@as(usize, 5), rowsThroughAny(&.{ 1, 2, 3, 4, 5 }, &.{ 8, 9 }));
    try testing.expectEqual(@as(usize, 2), rowsThroughAny(&.{ 1, 2, 3, 4, 3 }, &.{ 3, 2 }));
    try testing.expectEqual(@as(usize, 0), rowsThroughAny(&.{}, &.{3}));
}

test "rowsThroughId: a round ends on the id, or runs whole without one" {
    try testing.expectEqual(@as(usize, 5), rowsThroughId(&.{ 1, 2, 3, 4, 5 }, null));
    try testing.expectEqual(@as(usize, 5), rowsThroughId(&.{ 1, 2, 3, 4, 5 }, 9));
    try testing.expectEqual(@as(usize, 3), rowsThroughId(&.{ 1, 2, 3, 4, 3 }, 3));
    try testing.expectEqual(@as(usize, 1), rowsThroughId(&.{ 3, 2, 3 }, 3));
    try testing.expectEqual(@as(usize, 0), rowsThroughId(&.{}, 3));
}

/// Number of accepted draft tokens that may accompany the always-committed
/// anchor token without crossing the request's output-token ceiling.
pub fn capAcceptedForTokenBudget(accepted: u32, completion: u32, max_tokens: u32) u32 {
    const remaining = max_tokens -| completion;
    if (remaining <= 1) return 0;
    return @min(accepted, remaining - 1);
}

test "capAcceptedForTokenBudget keeps speculative commits inside max_tokens" {
    try std.testing.expectEqual(@as(u32, 15), capAcceptedForTokenBudget(15, 0, 400));
    try std.testing.expectEqual(@as(u32, 2), capAcceptedForTokenBudget(15, 397, 400));
    try std.testing.expectEqual(@as(u32, 0), capAcceptedForTokenBudget(15, 399, 400));
    try std.testing.expectEqual(@as(u32, 0), capAcceptedForTokenBudget(15, 400, 400));
    try std.testing.expectEqual(@as(u32, 0), capAcceptedForTokenBudget(15, 401, 400));
}

test "specDecodeUnsupported: release-enforced guard for spec + constraint (issue #97)" {
    // Speculative decode (drafter/MTP) cannot honor a grammar constraint.
    // nextDflash/nextMtp only asserted this, which
    // compiles out in ReleaseFast (issue #97) — this is the real check they now
    // use to fail loud instead of streaming silently off-schema output.
    try testing.expect(!specDecodeUnsupported(.{})); // plain sampling → spec OK
    // A grammar constraint present → not OK. The guard only null-checks the
    // pointer (never dereferences), so a dummy address is sufficient here.
    var dummy: Constraint = undefined;
    try testing.expect(specDecodeUnsupported(.{ .constraint = &dummy }));
}

test "specDecodeUnsupported: a forced tool call keeps every draft path off" {
    // Drafts are accepted in runs, so no draft path can hand the position after
    // the think closer to the forced call.
    var cf = CallForce{ .forced = &.{1}, .call_at = 0, .closer_id = null, .phase = .answer, .last = 0 };
    try testing.expect(specDecodeUnsupported(.{ .call_force = &cf }));
}

test "commitAdaptiveWidth: the summary follows the running width from both commit sites" {
    const t = testing;
    var cur: usize = 2048;
    var st: AdaptiveWidthState = .{ .width_min = 2048, .width_max = 2048 };
    commitAdaptiveWidth(&cur, &st, 1024);
    try t.expectEqual(@as(usize, 1024), cur);
    try t.expectEqual(@as(u32, 1), st.transitions);
    try t.expectEqual(@as(u32, 1024), st.width_min);
    try t.expectEqual(@as(u32, 2048), st.width_max);
    commitAdaptiveWidth(&cur, &st, 4096);
    try t.expectEqual(@as(usize, 4096), cur);
    try t.expectEqual(@as(u32, 2), st.transitions);
    try t.expectEqual(@as(u32, 1024), st.width_min);
    try t.expectEqual(@as(u32, 4096), st.width_max);
}

test "mtpRefusal: a constraint speculates only where the drafter verifies rows under masks, and never through a channel header" {
    var c = Constraint{ .grammar = undefined, .token_bytes = undefined, .mask_buf = &.{} };
    try testing.expectEqualStrings("grammar-constrained output", mtpRefusal(.{ .constraint = &c }).?);
    c.row_masks = true;
    try testing.expect(mtpRefusal(.{ .constraint = &c }) == null);
    try testing.expect(drafterEligible(.{ .constraint = &c }));
    var proto = rp_mod.Protocol{ .kind = .bare_think };
    c.proto = &proto;
    c.pstate = .{ .phase = .reasoning };
    try testing.expect(mtpRefusal(.{ .constraint = &c }) == null);
    c.pstate = .{ .phase = .choice };
    try testing.expect(mtpRefusal(.{ .constraint = &c }) != null);
    c.pstate = .{ .phase = .reasoning };
    proto.header_len = 1;
    try testing.expect(mtpRefusal(.{ .constraint = &c }) != null);
}

test "thoughtRound: a round ends on the closer or the grid position at or below it, and a short thought or a passed grid takes no point" {
    const recurrent: ThoughtPoint = .{ .closer = 9, .grid = 1, .min_tokens = 4, .base = 100 };
    try testing.expectEqual(ThoughtRound.whole, thoughtRound(recurrent, &.{ 1, 2, 3 }, 110));
    try testing.expectEqual(ThoughtRound{ .keep = 3 }, thoughtRound(recurrent, &.{ 1, 2, 9, 4, 5 }, 110));
    try testing.expectEqual(ThoughtRound{ .keep = 1 }, thoughtRound(recurrent, &.{ 9, 4 }, 110));
    try testing.expectEqual(ThoughtRound{ .keep = 5 }, thoughtRound(recurrent, &.{ 1, 2, 3, 4, 9 }, 110));
    // The closer at 103 ends a thought of three tokens.
    try testing.expectEqual(ThoughtRound.skip, thoughtRound(recurrent, &.{ 9, 4 }, 103));

    const pooled: ThoughtPoint = .{ .closer = 9, .grid = 4, .min_tokens = 4, .base = 100 };
    // The closer at 112: the state behind it is 113, the pool boundary at or below is 112.
    try testing.expectEqual(ThoughtRound{ .keep = 2 }, thoughtRound(pooled, &.{ 1, 2, 9, 4, 5 }, 110));
    try testing.expectEqual(ThoughtRound{ .keep = 2 }, thoughtRound(pooled, &.{ 1, 9, 4, 5 }, 110));
    try testing.expectEqual(ThoughtRound{ .keep = 1 }, thoughtRound(pooled, &.{ 9, 4 }, 111));
    // The boundary below the closer is behind the round's own start: no state stands there.
    try testing.expectEqual(ThoughtRound.skip, thoughtRound(pooled, &.{ 9, 4 }, 110));
}

test "cutMtpRound: a round cut at any of its tokens streams what the whole round does" {
    const drafts = [_]u32{ 41, 42, 43, 44 };
    const stream = [_]u32{ 40, 41, 42, 43, 44, 45 };
    for (1..6) |keep| {
        const cut = cutMtpRound(&drafts, 4, 45, keep);
        try testing.expectEqual(keep, 1 + @as(usize, cut.accepted));
        try testing.expectEqual(stream[keep], cut.pending);
    }
    const whole = cutMtpRound(&drafts, 4, 45, 6);
    try testing.expectEqual(@as(u32, 4), whole.accepted);
    try testing.expectEqual(@as(u32, 45), whole.pending);
}

test "endPointStands: only the state a round or a joined tick left right behind the committed tokens is an end point" {
    try testing.expect(endPointStands(1200, 1200, 1200));
    // Serial decode forwarded the token it sampled, and the EOS behind it, before it committed them.
    try testing.expect(!endPointStands(1180, 1202, 1200));
    try testing.expect(!endPointStands(1200, 1201, 1200));
    // A serial tick after the last round committed a token the round's state does not hold.
    try testing.expect(!endPointStands(1199, 1200, 1200));
    try testing.expect(!endPointStands(null, 1200, 1200));
}

test "replyEdgesSurvive: the reply comes back whole only when the template writes its edges as generated" {
    try testing.expect(replyEdgesSurvive("The", null, "."));
    try testing.expect(replyEdgesSurvive("The", "\n\n<tool_call>", "</tool_call>"));
    try testing.expect(replyEdgesSurvive("The", "\n\nI", "."));
    // The closer was the last token: the reply ends on it.
    try testing.expect(replyEdgesSurvive("The", "", "</think>"));
    try testing.expect(!replyEdgesSurvive(" The", null, "."));
    try testing.expect(!replyEdgesSurvive("\n", null, "."));
    try testing.expect(!replyEdgesSurvive("The", null, ".\n"));
    try testing.expect(!replyEdgesSurvive("The", null, ""));
    try testing.expect(!replyEdgesSurvive("The", "\nI", "."));
    try testing.expect(!replyEdgesSurvive("The", "\n\n\nI", "."));
    try testing.expect(!replyEdgesSurvive("The", "\n\n I", "."));
}

test "thoughtEdgesSurvive: the thought comes back only as the template writes it" {
    try testing.expect(thoughtEdgesSurvive(.newline_before_closer, "The", "t.\n"));
    try testing.expect(thoughtEdgesSurvive(.newline_before_closer, "The", ".\n"));
    try testing.expect(!thoughtEdgesSurvive(.newline_before_closer, "The", "it."));
    try testing.expect(!thoughtEdgesSurvive(.newline_before_closer, "The", ". \n"));
    try testing.expect(!thoughtEdgesSurvive(.newline_before_closer, "The", ".\n\n"));
    try testing.expect(!thoughtEdgesSurvive(.newline_before_closer, " The", ".\n"));
    try testing.expect(!thoughtEdgesSurvive(.newline_before_closer, "\n", ".\n"));
    try testing.expect(thoughtEdgesSurvive(.bare_closer, "The", "it."));
    try testing.expect(!thoughtEdgesSurvive(.bare_closer, "The", ".\n"));
    try testing.expect(!thoughtEdgesSurvive(.bare_closer, "", "it."));
}
