// Unit tests extracted from src/sampler.zig.
const std = @import("std");
const mlx = @import("tensor.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const script_ban = @import("text_chat.zig").script_ban;
const mtp_mod = @import("mtp.zig");
const mtp_acceptance = @import("mtp_acceptance.zig");
const seen_penalty = @import("seen_penalty.zig");
const random = @import("tensor/random.zig");
const sampler_draw = @import("sampler_draw.zig");
const sut = @import("sampler.zig");
const expectError = @import("test_expect.zig").expectError;
const testing = std.testing;
const CallForce = sut.CallForce;
const Constraint = sut.Constraint;
const SamplingParams = sut.SamplingParams;
const applyGrammarMask = sut.applyGrammarMask;
const applyPenalties = sut.applyPenalties;
const applySuppressMask = sut.applySuppressMask;
const applyTopK = sut.applyTopK;
const applyTopP = sut.applyTopP;
const argmax = sut.argmax;
const argmaxOnlyRequest = sut.argmaxOnlyRequest;
const buildSuppressMask = sut.buildSuppressMask;
const buildSuppressMaskWith = sut.buildSuppressMaskWith;
const engineDraws = sut.engineDraws;
const fillSuppressMask = sut.fillSuppressMask;
const fillSuppressMaskWith = sut.fillSuppressMaskWith;
const filterTopKTopP = sut.filterTopKTopP;
const groupProbsBlock = sut.groupProbsBlock;
const groupProbsRow = sut.groupProbsRow;
const keepByIndex = sut.keepByIndex;
const maskForLogitVocab = sut.maskForLogitVocab;
const penalizedSampleLazy = sut.penalizedSampleLazy;
const penaltyActive = sut.penaltyActive;
const probAt = sut.probAt;
const probsAllPositions = sut.probsAllPositions;
const probsAtLastPos = sut.probsAtLastPos;
const proposalTestRead = sut.proposalTestRead;
const ranksDescending = sut.ranksDescending;
const sampleFromProbs = sut.sampleFromProbs;
const sampleRows = sut.sampleRows;
const sampleRowsLazy = sut.sampleRowsLazy;
const sampleToken = sut.sampleToken;
const sampleTokenLazy = sut.sampleTokenLazy;
const seedKey = sut.seedKey;
const shortlistDraw = sut.shortlistDraw;
const shortlistProposal = sut.shortlistProposal;
const shortlistProposalRows = sut.shortlistProposalRows;
const sliceLastAxis = sut.sliceLastAxis;
const suppressLine = sut.suppressLine;
const topRanksDescending = sut.topRanksDescending;
const verifyArgmax = sut.verifyArgmax;
const verifyDraws = sut.verifyDraws;

test "the [suppress] line counts the masked flagged specials against the flagged specials, and names the masked ids that are none of them" {
    const flagged = [_]tokenizer_mod.FlaggedSpecial{ .{ .id = 5, .content = "<a>" }, .{ .id = 6, .content = "<b>" }, .{ .id = 7, .content = "<c>" } };
    // Two flagged specials, and two ids the template frames a turn with that no flag marks.
    var buf: [320]u8 = undefined;
    try std.testing.expectEqualStrings(
        "[suppress] 4 ids masked from sampling: 2 of 3 flagged specials (template + eos exempt), 2 the template frames with or a media path places; 0 padding rows past id 30 of 30",
        suppressLine(&buf, &.{ 6, 7, 20, 21 }, &flagged, 0, 30, 30),
    );
    try std.testing.expectEqualStrings(
        "[suppress] 1 ids masked from sampling: 1 of 3 flagged specials (template + eos exempt), 0 the template frames with or a media path places; 2 padding rows past id 30 of 32",
        suppressLine(&buf, &.{5}, &flagged, 2, 30, 32),
    );
}

test "suppressLine counts masked ids once when flagged_specials repeats an id" {
    const dup_flagged = [_]tokenizer_mod.FlaggedSpecial{
        .{ .id = 5, .content = "<a>" },
        .{ .id = 5, .content = "<b>" },
        .{ .id = 7, .content = "<c>" },
    };
    var buf: [320]u8 = undefined;
    try std.testing.expectEqualStrings(
        "[suppress] 1 ids masked from sampling: 1 of 3 flagged specials (template + eos exempt), 0 the template frames with or a media path places; 0 padding rows past id 30 of 30",
        suppressLine(&buf, &.{5}, &dup_flagged, 0, 30, 30),
    );
    try std.testing.expectEqualStrings(
        "[suppress] 2 ids masked from sampling: 1 of 3 flagged specials (template + eos exempt), 1 the template frames with or a media path places; 2 padding rows past id 30 of 32",
        suppressLine(&buf, &.{ 5, 20 }, &dup_flagged, 2, 30, 32),
    );
}

test "SamplingParams defaults" {
    const params = SamplingParams{};
    try testing.expectApproxEqAbs(@as(f32, 1.0), params.temperature, 0.001);
    try testing.expectApproxEqAbs(@as(f32, 1.0), params.top_p, 0.001);
    try testing.expectEqual(@as(u32, 0), params.top_k);
    try testing.expectApproxEqAbs(@as(f32, 1.0), params.repeat_penalty, 0.001);
    try testing.expectApproxEqAbs(@as(f32, 0.0), params.presence_penalty, 0.001);
    try testing.expect(params.seed == null);
}

test "SamplingParams custom values" {
    const params = SamplingParams{
        .temperature = 0.7,
        .top_p = 0.9,
        .top_k = 40,
        .repeat_penalty = 1.1,
        .presence_penalty = 0.5,
        .seed = 42,
    };
    try testing.expectApproxEqAbs(@as(f32, 0.7), params.temperature, 0.001);
    try testing.expectApproxEqAbs(@as(f32, 0.9), params.top_p, 0.001);
    try testing.expectEqual(@as(u32, 40), params.top_k);
    try testing.expectEqual(@as(u64, 42), params.seed.?);
}

test "penalty rows: every verify row equals its serial tick over the committed ids and the round's ids through it" {
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const v: usize = 40;
    const Case = struct { committed: []const u32, ids: []const i32 };
    const cases = [_]Case{
        .{ .committed = &.{ 3, 7, 7, 12 }, .ids = &.{ 7, 5, 5, 31, 3 } },
        .{ .committed = &.{}, .ids = &.{ 9, 9, 2 } },
        .{ .committed = &.{ 0, 39 }, .ids = &.{20} },
    };
    const Pen = seen_penalty.Penalties;
    const pens = [_]Pen{
        .{ .repeat = 1.3 },
        .{ .presence = 1.5 },
        .{ .repeat = 1.2, .presence = 0.7 },
        .{ .repeat = 0.8, .presence = 0.25 },
        .{ .frequency = 0.6 },
        .{ .repeat = 1.2, .presence = 0.3, .frequency = 0.45 },
    };
    for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dtype| {
        for (cases) |c| {
            const rows = c.ids.len;
            var host: [8 * v]f32 = undefined;
            for (host[0 .. rows * v], 0..) |*x, i| x.* = @as(f32, @floatFromInt((i * 37) % 23)) * 0.375 - 4.0;
            const shape = [_]c_int{ 1, @intCast(rows), @intCast(v) };
            const raw = mlx.mlx_array_new_data(&host, &shape, 3, .float32);
            defer _ = mlx.mlx_array_free(raw);
            var block = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(block);
            try mlx.check(mlx.mlx_astype(&block, raw, dtype, s));
            const id_shape = [_]c_int{ 1, @intCast(rows) };
            const ids = mlx.mlx_array_new_data(c.ids.ptr, &id_shape, 2, .int32);
            defer _ = mlx.mlx_array_free(ids);
            const committed = try seen_penalty.buildCounts(a, c.committed, v);
            defer _ = mlx.mlx_array_free(committed);
            for (pens) |p| {
                var shifted = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(shifted);
                try seen_penalty.shiftRows(&shifted, block, ids, committed, p, s);
                const got = try samplerTestReadFlat(a, shifted, rows * v, s);
                defer a.free(got);
                for (0..rows) |j| {
                    var history: [16]u32 = undefined;
                    @memcpy(history[0..c.committed.len], c.committed);
                    for (c.ids[0 .. j + 1], 0..) |id, k| history[c.committed.len + k] = @intCast(id);
                    var row = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(row);
                    try mlx.check(mlx.mlx_slice(&row, block, &.{ 0, @intCast(j), 0 }, 3, &.{ 1, @as(c_int, @intCast(j)) + 1, @intCast(v) }, 3, &.{ 1, 1, 1 }, 3, s));
                    var serial = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(serial);
                    try applyPenalties(&serial, row, history[0 .. c.committed.len + j + 1], p, s);
                    const want = try samplerTestReadFlat(a, serial, v, s);
                    defer a.free(want);
                    try testing.expectEqualSlices(f32, want, got[j * v ..][0..v]);
                }
            }
        }
    }
}

test "a repeat penalty of 0 or below is off" {
    try testing.expect(!penaltyActive(.{ .repeat_penalty = 0 }));
    try testing.expect(!penaltyActive(.{ .repeat_penalty = -1.5 }));
    try testing.expect(penaltyActive(.{ .repeat_penalty = 0, .presence_penalty = 0.3 }));
    try testing.expect(!argmaxOnlyRequest(.{ .temperature = 0, .repeat_penalty = 1.1 }));
    try testing.expect(argmaxOnlyRequest(.{ .temperature = 0, .repeat_penalty = 0 }));
}

test "a constrained penalised step picks what sampleToken picks on the same masked logits, penalised once" {
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const v = 16;
    // Once: id 0 falls below id 1 in case A and stays above it in case B; twice would flip B too.
    const Case = struct { runner_up: f32, want: u32 };
    for ([_]Case{ .{ .runner_up = 4.8, .want = 1 }, .{ .runner_up = 4.2, .want = 0 } }) |c| {
        var host: [v]f32 = @splat(0);
        host[0] = 5.0;
        host[1] = c.runner_up;
        host[9] = 9.0;
        const shape = [_]c_int{ 1, 1, v };
        const logits = mlx.mlx_array_new_data(&host, &shape, 3, .float32);
        defer _ = mlx.mlx_array_free(logits);
        var allowed: [v]bool = @splat(true);
        allowed[9] = false;
        var masked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(masked);
        try applyGrammarMask(a, &masked, logits, &allowed, s);
        const sampling = SamplingParams{ .temperature = 0, .presence_penalty = 0.5 };
        const generated = [_]u32{ 0, 3 };
        const sync = try sampleToken(masked, sampling, &generated, s);
        const lazy = try penalizedSampleLazy(std.heap.page_allocator, masked, sampling, &generated, s);
        defer _ = mlx.mlx_array_free(lazy);
        const got = try samplerTestReadFlat(a, lazy, 1, s);
        defer a.free(got);
        try testing.expectEqual(c.want, sync.token_id);
        try testing.expectEqual(@as(f32, @floatFromInt(c.want)), got[0]);
    }
}

test "maskForLogitVocab pads and truncates to logits size" {
    const short_mask = [_]bool{ true, false, true };
    const padded = try maskForLogitVocab(testing.allocator, &short_mask, 5);
    defer padded.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 5), padded.slice.len);
    try testing.expect(padded.slice[0]);
    try testing.expect(!padded.slice[1]);
    try testing.expect(padded.slice[2]);
    try testing.expect(!padded.slice[3]);
    try testing.expect(!padded.slice[4]);

    const long_mask = [_]bool{ false, true, true, true };
    const truncated = try maskForLogitVocab(testing.allocator, &long_mask, 2);
    defer truncated.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 2), truncated.slice.len);
    try testing.expect(!truncated.slice[0]);
    try testing.expect(truncated.slice[1]);
}

test "argmax selects highest value" {
    // Create a simple logits array [1, 5] with values [0.1, 0.5, 0.9, 0.2, 0.3]
    const data = [_]f32{ 0.1, 0.5, 0.9, 0.2, 0.3 };
    const shape = [_]c_int{ 1, 5 };
    const s = mlx.gpuStream();
    const arr = mlx.mlx_array_new_data(&data, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(arr);

    const result = try argmax(arr, 5, s);
    try testing.expectEqual(@as(u32, 2), result); // index 2 has value 0.9
}

test "argmax with negative values" {
    const data = [_]f32{ -5.0, -1.0, -3.0, -0.5, -2.0 };
    const shape = [_]c_int{ 1, 5 };
    const s = mlx.gpuStream();
    const arr = mlx.mlx_array_new_data(&data, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(arr);

    const result = try argmax(arr, 5, s);
    try testing.expectEqual(@as(u32, 3), result); // index 3 has value -0.5 (highest)
}

test "applyPenalties reduces seen token logits" {
    const s = mlx.gpuStream();
    // logits: [1.0, 2.0, 3.0, 4.0, 5.0]
    const data = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0 };
    const shape = [_]c_int{ 1, 5 };
    const logits = mlx.mlx_array_new_data(&data, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);

    // Penalize tokens at indices 1 and 3
    const generated = [_]u32{ 1, 3 };
    var res = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(res);

    try applyPenalties(&res, logits, &generated, .{ .repeat = 2.0 }, s);
    try mlx.check(mlx.mlx_array_eval(res));

    const res_data = mlx.mlx_array_data_float32(res).?;
    // Index 0: untouched → 1.0
    try testing.expectApproxEqAbs(@as(f32, 1.0), res_data[0], 0.01);
    // Index 1: positive, divided by 2.0 → 1.0
    try testing.expectApproxEqAbs(@as(f32, 1.0), res_data[1], 0.01);
    // Index 2: untouched → 3.0
    try testing.expectApproxEqAbs(@as(f32, 3.0), res_data[2], 0.01);
    // Index 3: positive, divided by 2.0 → 2.0
    try testing.expectApproxEqAbs(@as(f32, 2.0), res_data[3], 0.01);
    // Index 4: untouched → 5.0
    try testing.expectApproxEqAbs(@as(f32, 5.0), res_data[4], 0.01);
}

test "applyPenalties with negative logits" {
    const s = mlx.gpuStream();
    // Mix of positive and negative logits
    const data = [_]f32{ -2.0, 3.0, -1.0, 4.0 };
    const shape = [_]c_int{ 1, 4 };
    const logits = mlx.mlx_array_new_data(&data, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);

    // Penalize all tokens
    const generated = [_]u32{ 0, 1, 2, 3 };
    var res = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(res);

    try applyPenalties(&res, logits, &generated, .{ .repeat = 2.0 }, s);
    try mlx.check(mlx.mlx_array_eval(res));

    const res_data = mlx.mlx_array_data_float32(res).?;
    // Index 0: negative, multiplied by 2.0 → -4.0
    try testing.expectApproxEqAbs(@as(f32, -4.0), res_data[0], 0.01);
    // Index 1: positive, divided by 2.0 → 1.5
    try testing.expectApproxEqAbs(@as(f32, 1.5), res_data[1], 0.01);
    // Index 2: negative, multiplied by 2.0 → -2.0
    try testing.expectApproxEqAbs(@as(f32, -2.0), res_data[2], 0.01);
    // Index 3: positive, divided by 2.0 → 2.0
    try testing.expectApproxEqAbs(@as(f32, 2.0), res_data[3], 0.01);
}

test "applyPenalties presence penalty" {
    const s = mlx.gpuStream();
    const data = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const shape = [_]c_int{ 1, 4 };
    const logits = mlx.mlx_array_new_data(&data, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);

    const generated = [_]u32{ 0, 2 };
    var res = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(res);

    try applyPenalties(&res, logits, &generated, .{ .presence = 0.5 }, s);
    try mlx.check(mlx.mlx_array_eval(res));

    const res_data = mlx.mlx_array_data_float32(res).?;
    // Index 0: seen, presence penalty subtracted → 1.0 - 0.5 = 0.5
    try testing.expectApproxEqAbs(@as(f32, 0.5), res_data[0], 0.01);
    // Index 1: unseen → 2.0
    try testing.expectApproxEqAbs(@as(f32, 2.0), res_data[1], 0.01);
    // Index 2: seen → 3.0 - 0.5 = 2.5
    try testing.expectApproxEqAbs(@as(f32, 2.5), res_data[2], 0.01);
    // Index 3: unseen → 4.0
    try testing.expectApproxEqAbs(@as(f32, 4.0), res_data[3], 0.01);
}

test "frequency_penalty subtracts per occurrence, presence_penalty once, and neither scales a logit" {
    const s = mlx.gpuStream();
    var data = [_]f32{ 2, 2, 2, 2, 2, -2, 2, 2 };
    const logits = mlx.mlx_array_new_data(&data, &[_]c_int{ 1, 8 }, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    try applyPenalties(&out, logits, &.{ 3, 3, 5 }, .{ .frequency = 0.5, .presence = 0.25 }, s);
    const got = try samplerTestReadFlat(testing.allocator, out, 8, s);
    defer testing.allocator.free(got);
    try testing.expectEqualSlices(f32, &.{ 2, 2, 2, 0.75, 2, -2.75, 2, 2 }, got);
    try testing.expect(penaltyActive(.{ .frequency_penalty = 0.5 }));
    try testing.expect(!penaltyActive(.{ .frequency_penalty = 0 }));
}

test "the serial and lazy samplers count every occurrence under frequency_penalty" {
    const s = mlx.gpuStream();
    const a = testing.allocator;
    var host: [4]f32 = .{ 5.0, 4.8, 0, 0 };
    const logits = mlx.mlx_array_new_data(&host, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);
    const generated = [_]u32{ 0, 0, 0 };
    // Three occurrences cost 0.3 (id 1 wins); a once-per-id presence of 0.1 would not.
    const Case = struct { sampling: SamplingParams, want: u32 };
    for ([_]Case{
        .{ .sampling = .{ .temperature = 0, .frequency_penalty = 0.1 }, .want = 1 },
        .{ .sampling = .{ .temperature = 0, .presence_penalty = 0.1 }, .want = 0 },
    }) |c| {
        const sync = try sampleToken(logits, c.sampling, &generated, s);
        const lazy = try penalizedSampleLazy(std.heap.page_allocator, logits, c.sampling, &generated, s);
        defer _ = mlx.mlx_array_free(lazy);
        const got = try samplerTestReadFlat(a, lazy, 1, s);
        defer a.free(got);
        try testing.expectEqual(c.want, sync.token_id);
        try testing.expectEqual(@as(f32, @floatFromInt(c.want)), got[0]);
    }
}

test "applyPenalties combined penalties" {
    const s = mlx.gpuStream();
    const data = [_]f32{ 2.0, -1.0, 3.0 };
    const shape = [_]c_int{ 1, 3 };
    const logits = mlx.mlx_array_new_data(&data, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);

    const generated = [_]u32{ 0, 1 };
    var res = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(res);

    try applyPenalties(&res, logits, &generated, .{ .repeat = 2.0, .presence = 1.0 }, s);
    try mlx.check(mlx.mlx_array_eval(res));

    const res_data = mlx.mlx_array_data_float32(res).?;
    // Index 0: positive, divide by 2.0 = 1.0, then - 1.0 = 0.0
    try testing.expectApproxEqAbs(@as(f32, 0.0), res_data[0], 0.01);
    // Index 1: negative, multiply by 2.0 = -2.0, then - 1.0 = -3.0
    try testing.expectApproxEqAbs(@as(f32, -3.0), res_data[1], 0.01);
    // Index 2: unseen → 3.0
    try testing.expectApproxEqAbs(@as(f32, 3.0), res_data[2], 0.01);
}

test "sampleToken greedy selects argmax" {
    const s = mlx.gpuStream();

    // Create logits [1, 1, 5] — 5 vocab entries, token at index 3 has highest
    const data = [_]f32{ 1.0, 0.5, 0.1, 5.0, 0.2 };
    const logits_shape = [_]c_int{ 1, 1, 5 };
    const logits = mlx.mlx_array_new_data(&data, &logits_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);

    const params = SamplingParams{ .temperature = 0.0 };
    const result = try sampleToken(logits, params, null, s);
    try testing.expectEqual(@as(u32, 3), result.token_id);
}

test "sampleToken with temperature produces valid token" {
    const s = mlx.gpuStream();

    const data = [_]f32{ 1.0, 2.0, 3.0 };
    const logits_shape = [_]c_int{ 1, 1, 3 };
    const logits = mlx.mlx_array_new_data(&data, &logits_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);

    const params = SamplingParams{ .temperature = 0.5, .draw_root = 1 };
    const result = try sampleToken(logits, params, null, s);
    // Token should be in valid range
    try testing.expect(result.token_id < 3);
}

test "seeded lazy sampling replays the same draws and advances per draw" {
    const s = mlx.gpuStream();
    const data = [_]f32{ 0.0, 0.0 };
    const shape = [_]c_int{ 1, 1, 2 };
    const logits = mlx.mlx_array_new_data(&data, &shape, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);

    var runs: [2][24]i32 = undefined;
    for (&runs) |*run| {
        var params = SamplingParams{ .temperature = 1.0, .seed = 42, .draw_root = 42 };
        for (run) |*out| {
            const lazy = try sampleTokenLazy(logits, params, s);
            defer _ = mlx.mlx_array_free(lazy);
            try mlx.check(mlx.mlx_array_eval(lazy));
            try mlx.check(mlx.mlx_array_item_int32(out, lazy));
            params.draw +%= 1;
        }
    }
    try testing.expectEqualSlices(i32, &runs[0], &runs[1]);
    // The same key every draw replays ONE coin flip 24 times (p = 2^-23).
    var all_same = true;
    for (runs[0][1..]) |v| all_same = all_same and v == runs[0][0];
    try testing.expect(!all_same);
}

test "batched greedy ids equal two solo ids and one sampling eval" {
    const s = mlx.gpuStream();
    const data = [_]f32{
        0.1, 5.0, 0.2, 0.3,
        0.4, 0.5, 0.6, 9.0,
    };
    const row_shape = [_]c_int{ 1, 1, 4 };
    const r0 = mlx.mlx_array_new_data(&data[0], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r0);
    const r1 = mlx.mlx_array_new_data(&data[4], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r1);

    const greedy = SamplingParams{ .temperature = 0.0 };
    const solo0 = try evalLazyToken(try sampleTokenLazy(r0, greedy, s));
    const solo1 = try evalLazyToken(try sampleTokenLazy(r1, greedy, s));

    sut.sample_rows_evals = 0;
    var ids: [2]i32 = undefined;
    var params = [_]SamplingParams{ greedy, greedy };
    const rows = [_]mlx.mlx_array{ r0, r1 };
    try sampleRows(&ids, &rows, &params, s);
    try testing.expectEqual(@as(u64, 1), sut.sample_rows_evals);
    try testing.expectEqual(@as(i32, @intCast(solo0)), ids[0]);
    try testing.expectEqual(@as(i32, @intCast(solo1)), ids[1]);
}

test "batched mixed greedy and sampled rows produce two ids" {
    const s = mlx.gpuStream();
    const data = [_]f32{
        0.1, 5.0, 0.2, 0.3,
        0.4, 0.5, 0.6, 9.0,
    };
    const row_shape = [_]c_int{ 1, 1, 4 };
    const r0 = mlx.mlx_array_new_data(&data[0], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r0);
    const r1 = mlx.mlx_array_new_data(&data[4], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r1);

    const greedy = SamplingParams{ .temperature = 0.0 };
    const sampled = SamplingParams{ .temperature = 0.7, .draw_root = 1 };
    const solo_g = try evalLazyToken(try sampleTokenLazy(r0, greedy, s));

    sut.sample_rows_evals = 0;
    var ids: [2]i32 = undefined;
    var params = [_]SamplingParams{ greedy, sampled };
    const rows = [_]mlx.mlx_array{ r0, r1 };
    try sampleRows(&ids, &rows, &params, s);
    try testing.expectEqual(@as(u64, 1), sut.sample_rows_evals);
    try testing.expectEqual(@as(i32, @intCast(solo_g)), ids[0]);
    try testing.expect(ids[1] >= 0 and ids[1] < 4);
}

test "batched stacked seedless top_k top_p rows equal solo draws" {
    const s = mlx.gpuStream();
    const data = [_]f32{
        0.1, 5.0, 0.2, 0.3,
        0.4, 0.5, 0.6, 9.0,
    };
    const row_shape = [_]c_int{ 1, 1, 4 };
    const r0 = mlx.mlx_array_new_data(&data[0], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r0);
    const r1 = mlx.mlx_array_new_data(&data[4], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r1);

    const p = SamplingParams{ .temperature = 0.7, .top_k = 1, .top_p = 0.9, .draw_root = 1 };
    const solo0 = try evalLazyToken(try sampleTokenLazy(r0, p, s));
    const solo1 = try evalLazyToken(try sampleTokenLazy(r1, p, s));

    sut.sample_rows_evals = 0;
    var ids: [2]i32 = undefined;
    var params = [_]SamplingParams{ p, p };
    const rows = [_]mlx.mlx_array{ r0, r1 };
    try sampleRows(&ids, &rows, &params, s);
    try testing.expectEqual(@as(u64, 1), sut.sample_rows_evals);
    try testing.expectEqual(@as(i32, @intCast(solo0)), ids[0]);
    try testing.expectEqual(@as(i32, @intCast(solo1)), ids[1]);
}

test "top-k and top-p break exact ties by rank, not by value" {
    // bf16 logits tie at the top constantly on a 250k vocab; a value cutoff
    // keeps every tied token and top_k 1 / top_p -> 0 stop being greedy.
    const s = mlx.gpuStream();
    const data = [_]f32{
        2.0, 5.0, 5.0, 5.0, 1.0,
        0.1, 0.2, 9.0, 0.3, 0.4,
    };
    const shape = [_]c_int{ 2, 5 };
    const logits = mlx.mlx_array_new_data(&data, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);
    for ([_]bool{ true, false }) |use_k| {
        var masked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(masked);
        if (use_k) try applyTopK(&masked, logits, 1, s) else try applyTopP(&masked, logits, 1e-6, 0, s);
        try mlx.check(mlx.mlx_array_eval(masked));
        const out = mlx.mlx_array_data_float32(masked).?[0..10];
        var kept0: usize = 0;
        for (out[0..5]) |v| kept0 += @intFromBool(v != -std.math.inf(f32));
        try testing.expectEqual(@as(usize, 1), kept0);
        for (out[5..10], 0..) |v, i| try testing.expect((v != -std.math.inf(f32)) == (i == 2));
    }
    // A 3-of-5 top-k on the tied row keeps exactly the three tied tokens.
    var masked3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked3);
    try applyTopK(&masked3, logits, 3, s);
    try mlx.check(mlx.mlx_array_eval(masked3));
    const out3 = mlx.mlx_array_data_float32(masked3).?[0..5];
    for (out3, 0..) |v, i| try testing.expect((v != -std.math.inf(f32)) == (i >= 1 and i <= 3));
}

test "min_p: MLX's densities, the host sampler and the lazy sampler keep the rule's set on a toy row" {
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const inf = std.math.inf(f32);
    const data = [_]f32{ 3.0, 2.5, 1.0, 0.0, -1.0, 2.9, -inf, 2.0 };
    const logits = mlx.mlx_array_new_data(&data, &[_]c_int{ 1, 1, data.len }, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);
    var order: [data.len]u32 = undefined;
    for ([_]SamplingParams{
        .{ .temperature = 1.0, .min_p = 0.5 },
        .{ .temperature = 2.0, .min_p = 0.5 },
        .{ .temperature = 1.0, .min_p = 1.0 },
        .{ .temperature = 1.0, .top_k = 6, .min_p = 0.05 },
        .{ .temperature = 1.0, .top_p = 0.9, .min_p = 0.2 },
    }) |base| {
        const rule = sampler_draw.hostDraw(&data, &order, base.temperature, base.top_p, base.top_k, base.min_p, .{ 0, 0 });
        var kept: [data.len]bool = @splat(false);
        for (order[0..rule.kept]) |id| kept[id] = data[id] > -inf;
        const probs = try probsAtLastPos(logits, base, s);
        defer _ = mlx.mlx_array_free(probs);
        const p = try proposalTestRead(a, probs, data.len, s);
        defer a.free(p);
        for (p, kept) |v, k| try testing.expectEqual(k, v > 0);
        var params = base;
        params.seed = 9;
        params.draw_root = 9;
        for (0..48) |_| {
            const sync = try sampleToken(logits, params, null, s);
            try testing.expect(kept[sync.token_id]);
            try testing.expect(kept[try evalLazyToken(try sampleTokenLazy(logits, params, s))]);
            params.draw +%= 1;
        }
    }
}

test "batched stacked seedless rows honour a suppress mask" {
    const s = mlx.gpuStream();
    const mask = try buildSuppressMask(&[_]u32{1}, 0, 4, s);
    defer _ = mlx.mlx_array_free(mask);
    const data = [_]f32{
        0.1, 5.0, 0.2, 0.3,
        0.4, 9.0, 0.5, 0.6,
    };
    const row_shape = [_]c_int{ 1, 1, 4 };
    const r0 = mlx.mlx_array_new_data(&data[0], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r0);
    const r1 = mlx.mlx_array_new_data(&data[4], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r1);

    const p = SamplingParams{ .temperature = 0.7, .top_k = 1, .top_p = 0.9, .suppress_mask = mask, .draw_root = 1 };
    const solo0 = try evalLazyToken(try sampleTokenLazy(r0, p, s));
    const solo1 = try evalLazyToken(try sampleTokenLazy(r1, p, s));

    sut.sample_rows_evals = 0;
    var ids: [2]i32 = undefined;
    var params = [_]SamplingParams{ p, p };
    const rows = [_]mlx.mlx_array{ r0, r1 };
    try sampleRows(&ids, &rows, &params, s);
    try testing.expectEqual(@as(u64, 1), sut.sample_rows_evals);
    try testing.expectEqual(@as(i32, @intCast(solo0)), ids[0]);
    try testing.expectEqual(@as(i32, @intCast(solo1)), ids[1]);
    try testing.expect(ids[0] != 1);
    try testing.expect(ids[1] != 1);
}

test "batched seeded draws keep per-row keys" {
    const s = mlx.gpuStream();
    const data = [_]f32{
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
    };
    const row_shape = [_]c_int{ 1, 1, 4 };
    const r0 = mlx.mlx_array_new_data(&data[0], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r0);
    const r1 = mlx.mlx_array_new_data(&data[4], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r1);

    const p0 = SamplingParams{ .temperature = 1.0, .seed = 7, .draw_root = 7, .draw = 2 };
    const p1 = SamplingParams{ .temperature = 1.0, .seed = 99, .draw_root = 99, .draw = 5 };
    const solo0 = try evalLazyToken(try sampleTokenLazy(r0, p0, s));
    const solo1 = try evalLazyToken(try sampleTokenLazy(r1, p1, s));

    sut.sample_rows_evals = 0;
    var ids: [2]i32 = undefined;
    var params = [_]SamplingParams{ p0, p1 };
    const rows = [_]mlx.mlx_array{ r0, r1 };
    try sampleRows(&ids, &rows, &params, s);
    try testing.expectEqual(@as(u64, 1), sut.sample_rows_evals);
    try testing.expectEqual(@as(i32, @intCast(solo0)), ids[0]);
    try testing.expectEqual(@as(i32, @intCast(solo1)), ids[1]);
    try testing.expectEqual(p0.draw +% 1, params[0].draw);
    try testing.expectEqual(p1.draw +% 1, params[1].draw);
}

test "sampleToken from prefill logits (seq_len > 1)" {
    const s = mlx.gpuStream();

    // [1, 3, 4] — 3 positions, 4 vocab, should take last position
    const data = [_]f32{
        0.1, 0.2, 0.3, 0.4, // pos 0
        0.5, 0.6, 0.7, 0.8, // pos 1
        9.0, 0.1, 0.1, 0.1, // pos 2 — token 0 is clearly highest
    };
    const logits_shape = [_]c_int{ 1, 3, 4 };
    const logits = mlx.mlx_array_new_data(&data, &logits_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);

    const params = SamplingParams{ .temperature = 0.0 };
    const result = try sampleToken(logits, params, null, s);
    try testing.expectEqual(@as(u32, 0), result.token_id); // pos 2, index 0 = 9.0
}

test "shortlistProposal: q is zero off the shortlist, sums to 1, and peaks on the best candidate" {
    // Bar: q is a normalized density over the 32 candidates only, and the
    // draft is one of them.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const allocator = testing.allocator;
    const V: c_int = 4096;
    const N: usize = 32;

    var ids: [N]u32 = undefined;
    var logits: [N]f32 = undefined;
    for (0..N) |i| {
        ids[i] = @intCast(37 + i * 101); // spread over the row, none at 0
        logits[i] = @as(f32, @floatFromInt(i)) * 0.25;
    }
    const best_id = ids[N - 1]; // highest logit
    const id_shape = [_]c_int{@intCast(N)};
    const cands = mlx.mlx_array_new_data(&ids, &id_shape, 1, .uint32);
    const exact_shape = [_]c_int{ 1, 1, @intCast(N) };
    const exact = mlx.mlx_array_new_data(&logits, &exact_shape, 3, .float32);
    var sl = mtp_mod.Shortlist{ .cands = cands, .exact = exact, .rows = V };
    defer sl.deinit();

    const sampling = SamplingParams{ .temperature = 0.6, .top_p = 0.95, .top_k = 20, .draw_root = 1 };
    const prop = try shortlistProposal(sl, sampling, s);
    defer _ = mlx.mlx_array_free(prop.id);
    defer _ = mlx.mlx_array_free(prop.q);

    const q = try proposalTestRead(allocator, prop.q, @intCast(V), s);
    defer allocator.free(q);
    var sum: f64 = 0;
    var nonzero: usize = 0;
    var peak: usize = 0;
    for (q, 0..) |v, i| {
        sum += v;
        if (v != 0) {
            nonzero += 1;
            try testing.expect(std.mem.indexOfScalar(u32, &ids, @intCast(i)) != null);
        }
        if (v > q[peak]) peak = i;
    }
    try testing.expect(nonzero > 0 and nonzero <= N);
    try testing.expect(@abs(sum - 1.0) < 1e-4);
    try testing.expectEqual(best_id, @as(u32, @intCast(peak)));

    // Every draw lands on a candidate — never on a token q calls impossible.
    var draw: usize = 0;
    while (draw < 8) : (draw += 1) {
        const p2 = try shortlistProposal(sl, sampling, s);
        defer _ = mlx.mlx_array_free(p2.id);
        defer _ = mlx.mlx_array_free(p2.q);
        const drawn = try proposalTestRead(allocator, p2.id, 1, s);
        defer allocator.free(drawn);
        const tok: u32 = @intFromFloat(drawn[0]);
        try testing.expect(std.mem.indexOfScalar(u32, &ids, tok) != null);
    }
}

test "shortlistProposalRows: every row's q belongs to that row's own shortlist" {
    // The axis-bug class: one batched filter + one categorical over [K, 32] must
    // stay row-independent. Three rows with DISJOINT candidate ids and different
    // logits, so a cross-row leak or a flattened reduction is visible.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const allocator = testing.allocator;
    const V: c_int = 4096;
    const N: usize = 3;
    const M: usize = 32;

    var ids: [N][M]u32 = undefined;
    var logits: [N][M]f32 = undefined;
    var sl: [N]mtp_mod.Shortlist = undefined;
    for (0..N) |r| {
        for (0..M) |i| {
            ids[r][i] = @intCast(11 + r * 41 + i * 127); // disjoint per row
            // Row r peaks at a different position, so an argmax read off the
            // wrong row lands on the wrong id.
            logits[r][i] = if (i == (r * 7 + 3) % M) 6.0 else @as(f32, @floatFromInt(i)) * 0.05;
        }
        const id_shape = [_]c_int{@intCast(M)};
        const ex_shape = [_]c_int{ 1, 1, @intCast(M) };
        sl[r] = .{
            .cands = mlx.mlx_array_new_data(&ids[r], &id_shape, 1, .uint32),
            .exact = mlx.mlx_array_new_data(&logits[r], &ex_shape, 3, .float32),
            .rows = V,
        };
    }
    defer for (&sl) |*x| x.deinit();

    const sampling = SamplingParams{ .temperature = 0.6, .top_p = 0.95, .top_k = 20, .draw_root = 1 };
    const rows = [_]usize{ 0, 1, 2 };
    const draws = [_]SamplingParams{ sampling, sampling, sampling };
    const out = try shortlistProposalRows(&sl, &rows, sampling, &draws, s);
    defer for (0..N) |j| {
        _ = mlx.mlx_array_free(out.ids[j]);
        _ = mlx.mlx_array_free(out.qs[j]);
    };

    for (0..N) |r| {
        const q = try proposalTestRead(allocator, out.qs[r], @intCast(V), s);
        defer allocator.free(q);
        var sum: f64 = 0;
        var peak: usize = 0;
        for (q, 0..) |v, i| {
            sum += v;
            if (v != 0) try testing.expect(std.mem.indexOfScalar(u32, &ids[r], @intCast(i)) != null);
            if (v > q[peak]) peak = i;
        }
        try testing.expect(@abs(sum - 1.0) < 1e-4);
        try testing.expectEqual(ids[r][(r * 7 + 3) % M], @as(u32, @intCast(peak)));
        const drawn = try proposalTestRead(allocator, out.ids[r], 1, s);
        defer allocator.free(drawn);
        try testing.expect(std.mem.indexOfScalar(u32, &ids[r], @intFromFloat(drawn[0])) != null);
    }
}

/// Toy-vocab helpers for the host-level exactness simulations.
const ToyDist = struct {
    fn draw(dist: []const f64, rnd: std.Random) usize {
        const u = rnd.float(f64);
        var acc: f64 = 0;
        for (dist, 0..) |mass, i| {
            acc += mass;
            if (u < acc) return i;
        }
        return dist.len - 1;
    }

    /// normalize(max(p - q, 0)): the reject residual.
    fn residual(comptime V: usize, p: [V]f64, q: [V]f64) [V]f64 {
        var r: [V]f64 = undefined;
        var sum: f64 = 0;
        for (&r, p, q) |*x, pi, qi| {
            x.* = @max(pi - qi, 0);
            sum += x.*;
        }
        for (&r) |*x| x.* /= sum;
        return r;
    }

    fn oneHot(comptime V: usize, id: usize) [V]f64 {
        var d: [V]f64 = @splat(0);
        d[id] = 1;
        return d;
    }
};

test "spec sampling exactness: a sampled depth then a one-hot depth reproduce the target chain (toy vocab)" {
    // Two draft depths over V = 4, run through the engine's exact acceptance
    // (`exactPrefix`): depth 0 is drawn from q0 and handed to the verify as q0,
    // depth 1 is a point mass after the depth-0 token (a one-hot q, as a copied draft carries).
    // Rejecting at a depth resamples normalize(max(p - q, 0)); a reject at depth 0
    // leaves depth 1 to the next round, i.e. to the target itself. Every emitted
    // pair must follow the target's joint p0(x0) p1(x1 | x0).
    const V = 4;
    const p0 = [V]f64{ 0.1, 0.2, 0.3, 0.4 };
    const p1 = [V][V]f64{
        .{ 0.7, 0.1, 0.1, 0.1 },
        .{ 0.1, 0.2, 0.3, 0.4 },
        .{ 0.25, 0.25, 0.25, 0.25 },
        .{ 0.05, 0.05, 0.1, 0.8 },
    };
    const q0 = [V]f64{ 0.4, 0.3, 0.2, 0.1 };
    // The head's depth-1 argmax per depth-0 token: the target's mode on two rows, not on the others.
    const head_argmax = [V]usize{ 0, 1, 3, 2 };

    var prng = std.Random.DefaultPrng.init(0x6A11);
    var counts = std.mem.zeroes([V][V]u64);
    var tail_accepts: u64 = 0;
    const N: usize = 400_000;
    for (0..N) |_| {
        const d0 = ToyDist.draw(&q0, prng.random());
        const d1 = head_argmax[d0];
        const p_at = [_]f32{ @floatCast(p0[d0]), @floatCast(p1[d0][d1]) };
        const q_at = [_]f32{ @floatCast(q0[d0]), 1.0 };
        const accepted = mtp_acceptance.exactPrefix(&p_at, &q_at, &prng);
        var x0 = d0;
        var x1 = d1;
        switch (accepted) {
            0 => {
                x0 = ToyDist.draw(&ToyDist.residual(V, p0, q0), prng.random());
                x1 = ToyDist.draw(&p1[x0], prng.random());
            },
            1 => x1 = ToyDist.draw(&ToyDist.residual(V, p1[d0], ToyDist.oneHot(V, d1)), prng.random()),
            else => tail_accepts += 1,
        }
        counts[x0][x1] += 1;
    }
    for (0..V) |a| {
        for (0..V) |b| {
            const freq = @as(f64, @floatFromInt(counts[a][b])) / @as(f64, @floatFromInt(N));
            try testing.expect(@abs(freq - p0[a] * p1[a][b]) < 0.004);
        }
    }
    // The argmax tail lands (0.17 of rounds here), so the joint is not the target by rejection alone.
    try testing.expect(tail_accepts > N / 10);
}

fn evalLazyToken(lazy: mlx.mlx_array) !u32 {
    defer _ = mlx.mlx_array_free(lazy);
    try mlx.check(mlx.mlx_array_eval(lazy));
    var val: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&val, lazy));
    return @intCast(val);
}

test "fillSuppressMask: padding rows past the tokenizer's last defined id are suppressed" {
    // A config's `vocab_size` is a padded matrix dimension, not a vocabulary.
    // qwen4_exp declares 248320 while the tokenizer defines 248044 + 33 =
    // 248077 ids: 243 rows that decode to NOTHING, carry whatever the
    // initializer left, and were sampleable — a drawn one emits no text while
    // consuming a step and entering the KV. Same mask, second row class.
    var buf: [16]bool = undefined;
    fillSuppressMask(&buf, &[_]u32{3}, 12);
    for (buf, 0..) |v, i| {
        const want = (i == 3) or (i >= 12);
        try testing.expectEqual(want, v);
    }

    // No padding known (0) and a fully-defined vocab (== len) both add
    // nothing: a mask over the WHOLE vocab is -inf everywhere, and argmax
    // over that row returns id 0 — the all-false-mask class from the other
    // side. The reserved id must still be the only true.
    for ([_]usize{ 0, 16, 99 }) |defined| {
        fillSuppressMask(&buf, &[_]u32{3}, defined);
        for (buf, 0..) |v, i| try testing.expectEqual(i == 3, v);
    }
}

test "suppress_mask: the mask is an array of the stream it is built for, the engine's own on the engine's" {
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was_enabled);
    const ours = try buildSuppressMask(&[_]u32{1}, 6, 8, mlx.engine.stream());
    defer _ = mlx.mlx_array_free(ours);
    try std.testing.expect(mlx.engine.isOurs(ours));
    try std.testing.expectEqualSlices(bool, &.{ false, true, false, false, false, false, true, true }, mlx.mlx_array_data_bool(ours).?[0..8]);
}

test "suppress_mask: a mask the engine could not apply fails the draw by its error, and the suppressed id is not drawn in its place" {
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was_enabled);
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    const row = [_]f32{ 0, 9, 1, 2, 3, 4, 5, 6 };
    const logits = mlx.mlx_array_new_data(&row, &[_]c_int{ 1, 1, 8 }, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);
    // Id 1, and the reserved ids from 6 up.
    const mask = try buildSuppressMask(&[_]u32{1}, 6, 8, s);
    defer _ = mlx.mlx_array_free(mask);
    defer mlx.engine.fault.disarm();
    mlx.engine.fault.arm(1);
    const refused = sampleTokenLazy(logits, .{ .temperature = 0.0, .suppress_mask = mask }, s);
    mlx.engine.fault.disarm();
    if (refused) |tok| {
        _ = mlx.mlx_array_free(tok);
        return error.TestUnexpectedResult;
    } else |_| {}
    try std.testing.expect(mlx.takeErrorIf("PoolOverBudget"));
    const drawn = try sampleTokenLazy(logits, .{ .temperature = 0.0, .suppress_mask = mask }, s);
    defer _ = mlx.mlx_array_free(drawn);
    try mlx.check(mlx.mlx_array_eval(drawn));
    try std.testing.expectEqual(@as(u32, 5), mlx.mlx_array_data_uint32(drawn).?[0]);
}

test "sampler: on the engine joined unseeded rows draw each row under its own request's key, as its one-row draw does, and a probabilities draw takes its request's key (#106)" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was_enabled);
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    const V = 600;
    const n = 3;
    var flat: [n * V]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x106);
    for (&flat) |*x| x.* = prng.random().floatNorm(f32) * 2;
    var rows: [n]mlx.mlx_array = undefined;
    for (&rows, 0..) |*r, j| r.* = mlx.mlx_array_new_data(flat[j * V ..].ptr, &[_]c_int{ 1, 1, V }, 3, .float32);
    defer for (rows) |r| {
        _ = mlx.mlx_array_free(r);
    };
    // One sampler, no seed: the rows may draw as one.
    var params: [n]SamplingParams = undefined;
    for (&params, 0..) |*p, j| p.* = .{ .temperature = 0.6, .top_p = 0.95, .top_k = 20, .draw_root = 11 + 7 * j, .draw = 40 + j };
    const solo = params;
    var joined: [n]i32 = undefined;
    try sampleRows(&joined, &rows, &params, s);
    for (rows, solo, joined) |r, p, got| {
        var one = [_]SamplingParams{p};
        var want: [1]i32 = undefined;
        try sampleRows(&want, &.{r}, &one, s);
        try testing.expectEqual(want[0], got);
    }
    const probs = try probsAtLastPos(rows[0], solo[0], s);
    defer _ = mlx.mlx_array_free(probs);
    _ = try sampleFromProbs(probs, solo[0], s);
}

test "sampler: on the engine a draft off a shortlist holding the target's kept ids draws the target's token at its position" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was_enabled);
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    const a = testing.allocator;
    const V = 1500;
    const rows = 4;
    const first_draw = 40;
    const flat = try a.alloc(f32, rows * V);
    defer a.free(flat);
    var prng = std.Random.DefaultPrng.init(0x5EED);
    for (flat) |*x| x.* = prng.random().floatNorm(f32) * 2;
    const logits = mlx.mlx_array_new_data(flat.ptr, &[_]c_int{ 1, rows, V }, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);
    var sampling: SamplingParams = .{ .temperature = 0.8, .top_k = 20, .draw_root = 5, .draw = first_draw };
    const target = try verifyDraws(logits, rows - 1, sampling, s);
    defer _ = mlx.mlx_array_free(target);
    try mlx.check(mlx.mlx_array_eval(target));
    const want = mlx.mlx_array_data_uint32(target).?[0..rows];

    const order = try a.alloc(u32, V);
    defer a.free(order);
    var drafts: [rows]u32 = undefined;
    for (&drafts, 0..) |*d, r| {
        // The row's 32 largest ids, the top-k's 20 among them, listed out of order as a coarse readout lists them.
        const row: []const f32 = flat[r * V ..][0..V];
        for (order, 0..) |*o, i| o.* = @intCast(i);
        std.mem.sortUnstable(u32, order, row, struct {
            fn above(x: []const f32, i: u32, j: u32) bool {
                return if (x[i] != x[j]) x[i] > x[j] else i < j;
            }
        }.above);
        var ids: [32]u32 = order[0..32].*;
        std.mem.reverse(u32, &ids);
        var vals: [32]f32 = undefined;
        for (&vals, ids) |*v, id| v.* = row[id];
        const cands = mlx.mlx_array_new_data(&ids, &[_]c_int{32}, 1, .uint32);
        defer _ = mlx.mlx_array_free(cands);
        const exact = mlx.mlx_array_new_data(&vals, &[_]c_int{ 1, 32 }, 2, .float32);
        defer _ = mlx.mlx_array_free(exact);
        sampling.draw = first_draw + r;
        const id = try shortlistDraw(.{ .cands = cands, .exact = exact, .rows = V }, sampling, s);
        defer _ = mlx.mlx_array_free(id);
        try mlx.check(mlx.mlx_array_eval(id));
        d.* = @intCast(mlx.mlx_array_data_int32(id).?[0]);
    }
    try testing.expectEqualSlices(u32, want, &drafts);
    try testing.expect(!std.mem.allEqual(u32, want, want[0]));
}

test "sampler: on the engine a sampled step, the sync sampler and a block's rows each draw the rule's token for their position" {
    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("test_support.zig").restoreEngine(was_enabled);
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    const a = testing.allocator;
    const V = 1500;
    const n = 3;
    const first_draw = 10;
    const flat = try a.alloc(f32, n * V);
    defer a.free(flat);
    var prng = std.Random.DefaultPrng.init(0x51);
    for (flat) |*x| x.* = prng.random().floatNorm(f32) * 2;
    // Id 7 would win every unmasked draw; it and the reserved ids from V - 4 up are suppressed.
    for (0..n) |r| flat[r * V + 7] = 60;
    const mask = try buildSuppressMask(&[_]u32{7}, V - 4, V, s);
    defer _ = mlx.mlx_array_free(mask);
    var sampling: SamplingParams = .{ .temperature = 0.8, .top_k = 40, .top_p = 0.95, .draw_root = 99, .suppress_mask = mask };

    const ruled = try a.alloc(f32, V);
    defer a.free(ruled);
    const order = try a.alloc(u32, V);
    defer a.free(order);
    var want: [n]u32 = undefined;
    for (&want, 0..) |*w, r| {
        @memcpy(ruled, flat[r * V ..][0..V]);
        ruled[7] = -std.math.inf(f32);
        @memset(ruled[V - 4 ..], -std.math.inf(f32));
        const rule = sampler_draw.hostDraw(ruled, order, sampling.temperature, sampling.top_p, sampling.top_k, sampling.min_p, random.drawKey(99, first_draw + r));
        // The data makes every call a clear one, so the rule's id is the only right answer.
        try testing.expect(rule.gap > 1e-3 and rule.nucleus_margin > 1e-4);
        w.* = rule.id;

        const step = mlx.mlx_array_new_data(flat[r * V ..].ptr, &[_]c_int{ 1, 1, V }, 3, .float32);
        defer _ = mlx.mlx_array_free(step);
        sampling.draw = first_draw + r;
        const lazy = try sampleTokenLazy(step, sampling, s);
        defer _ = mlx.mlx_array_free(lazy);
        try mlx.check(mlx.mlx_array_eval(lazy));
        try testing.expectEqual(rule.id, mlx.mlx_array_data_uint32(lazy).?[0]);
        try testing.expectEqual(rule.id, (try sampleToken(step, sampling, null, s)).token_id);
    }

    const block = mlx.mlx_array_new_data(flat.ptr, &[_]c_int{ n, V }, 2, .float32);
    defer _ = mlx.mlx_array_free(block);
    var masked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked);
    try applySuppressMask(&masked, block, mask, s);
    sampling.draw = first_draw;
    try mlx.check(mlx.mlx_array_eval(masked));
    const dispatched = mlx.engine.stats().dispatches;
    const drawn = try engineDraws(masked, sampling, s);
    defer _ = mlx.mlx_array_free(drawn);
    try mlx.check(mlx.mlx_array_eval(drawn));
    try testing.expectEqualSlices(u32, &want, mlx.mlx_array_data_uint32(drawn).?[0..n]);
    // The block's rows are one launch.
    try testing.expectEqual(dispatched + 1, mlx.engine.stats().dispatches);
}

test "suppress_mask: a suppressed id is unreachable from both samplers, everything else stays" {
    // A collapsed distribution can rank `<|fim_hole|>` (a reserved FIM marker) in the
    // top-5 at every degenerate position, and greedy DREW it live. A reserved
    // marker in chat output is always a bug, so the sampler carries a
    // model-lifetime suppression mask. Contract pinned here: with the mask,
    // neither sampler can return a suppressed id on any of its paths (greedy
    // fast path, greedy general, categorical, sync sampleToken); with a null
    // mask the same logits DO pick it (red-on-revert).
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    const V: usize = 8;
    const mask = try buildSuppressMask(&[_]u32{3}, 0, V, s);
    defer _ = mlx.mlx_array_free(mask);

    // id 3 (suppressed) dominates, id 5 is the runner-up, the rest are so far
    // down that after masking the categorical underflows to exactly id 5.
    var data = [_]f32{ -1000, -1000, -1000, 100, -1000, 50, -1000, -1000 };

    // Greedy fast path: [1, 1, V].
    const shape3 = [_]c_int{ 1, 1, V };
    const logits3 = mlx.mlx_array_new_data(&data, &shape3, 3, .float32);
    defer _ = mlx.mlx_array_free(logits3);
    const masked_sp = SamplingParams{ .temperature = 0.0, .suppress_mask = mask };
    const open_sp = SamplingParams{ .temperature = 0.0 };
    try testing.expectEqual(@as(u32, 5), try evalLazyToken(try sampleTokenLazy(logits3, masked_sp, s)));
    try testing.expectEqual(@as(u32, 3), try evalLazyToken(try sampleTokenLazy(logits3, open_sp, s)));

    // Categorical path at temp 1.0 (exercises the seq_len==1 reshape arm and
    // the sampler proper; the masked lane's probability is exactly 0 and the
    // -1000 lanes underflow, so the draw is deterministic).
    const masked_t1 = SamplingParams{ .temperature = 1.0, .suppress_mask = mask, .draw_root = 1 };
    try testing.expectEqual(@as(u32, 5), try evalLazyToken(try sampleTokenLazy(logits3, masked_t1, s)));

    // Sync sampler (the penalty path): the same policy.
    const r = try sampleToken(logits3, masked_sp, null, s);
    try testing.expectEqual(@as(u32, 5), r.token_id);

    // Stochastic-verify filters: a suppressed draft's acceptance probability
    // must be exactly 0 (always rejected), and the residual it corrects from
    // can never re-draw it.
    const probs = try probsAtLastPos(logits3, masked_t1, s);
    defer _ = mlx.mlx_array_free(probs);
    try testing.expectEqual(@as(f32, 0.0), try probAt(probs, 3, s));
    try testing.expect(try probAt(probs, 5, s) > 0.99);
}

test "suppress_mask: fillSuppressMaskWith merges script-banned ids, separates no-op from rollback, and installs cleanly on repeat calls" {
    var buf: [6]bool = undefined;
    const added = fillSuppressMaskWith(&buf, &.{1}, &.{ 1, 3, 4, 4, 99 }, 5);
    try testing.expectEqual(@as(usize, 2), added.extra_applied);
    try testing.expect(!added.rolled_back);
    try testing.expectEqualSlices(bool, &.{ false, true, false, true, true, true }, &buf);

    // Extra IDs that are already masked or out of range produce extra_applied=0 WITHOUT rollback.
    const noop = fillSuppressMaskWith(&buf, &.{1}, &.{ 1, 5, 99 }, 5);
    try testing.expectEqual(@as(usize, 0), noop.extra_applied);
    try testing.expect(!noop.rolled_back);
    try testing.expectEqualSlices(bool, &.{ false, true, false, false, false, true }, &buf);

    // Every unmasked row covered -> must roll back extra_ids, flag rolled_back, and preserve base mask.
    const rolled = fillSuppressMaskWith(&buf, &.{1}, &.{ 0, 2, 3, 4 }, 5);
    try testing.expectEqual(@as(usize, 0), rolled.extra_applied);
    try testing.expect(rolled.rolled_back);
    try testing.expectEqualSlices(bool, &.{ false, true, false, false, false, true }, &buf);
}

test "suppress_mask: ban-script cjk blocks CJK and split-BPE tokens while keeping non-CJK, EOS, and input tokenization intact" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const a = testing.allocator;

    // Real byte-level BPE tokenizer:
    //   0: "hello" (ASCII)
    //   1: "äºº" (UTF-8 0xE4 0xBA 0xBA = "人", CJK)
    //   2: "æ¸"  (UTF-8 0xE6 0xB8 = split-BPE CJK prefix)
    //   3: "ï¼"  (UTF-8 0xEF 0xBC = split-BPE fullwidth prefix)
    //   4: "Â«"  (UTF-8 0xC2 0xAB = "«", non-CJK)
    //   5: "<|endoftext|>" (added EOS token)
    const raw_tok =
        \\{
        \\  "model": {
        \\    "type": "BPE",
        \\    "ignore_merges": true,
        \\    "vocab": {
        \\      "hello": 0,
        \\      "\u00e4\u00ba\u00ba": 1,
        \\      "\u00e6\u00b8": 2,
        \\      "\u00ef\u00bc": 3,
        \\      "\u00c2\u00ab": 4
        \\    },
        \\    "merges": []
        \\  },
        \\  "added_tokens": [
        \\    {"id": 5, "content": "<|endoftext|>", "special": true}
        \\  ]
        \\}
    ;
    var tok = try tokenizer_mod.parseTokenizerContent(testing.io, a, raw_tok);
    defer tok.deinit();

    const banned = try script_ban.collectIds(a, &tok, .cjk, &.{5});
    defer a.free(banned);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, banned);

    // Input tokenization stays completely unchanged: CJK text still encodes to id 1.
    const encoded = try tok.encode(a, "\u{4EBA}");
    defer a.free(encoded);
    try testing.expectEqualSlices(u32, &.{1}, encoded);

    const built = try buildSuppressMaskWith(&.{}, banned, tok.definedVocabSize(), 6, s);
    defer _ = mlx.mlx_array_free(built.mask);
    try testing.expectEqual(@as(usize, 3), built.extra_applied);

    // CJK tokens (1, 2, 3) dominate raw logits; non-CJK id 4 ("«") is next highest.
    var data = [_]f32{ -1000, 100, 90, 80, 50, -1000 };
    const shape3 = [_]c_int{ 1, 1, 6 };
    const logits3 = mlx.mlx_array_new_data(&data, &shape3, 3, .float32);
    defer _ = mlx.mlx_array_free(logits3);

    try testing.expectEqual(@as(u32, 1), try evalLazyToken(try sampleTokenLazy(logits3, .{ .temperature = 0.0 }, s)));
    try testing.expectEqual(@as(u32, 4), try evalLazyToken(try sampleTokenLazy(logits3, .{ .temperature = 0.0, .suppress_mask = built.mask }, s)));
    try testing.expectEqual(@as(u32, 4), try evalLazyToken(try sampleTokenLazy(logits3, .{ .temperature = 1.0, .suppress_mask = built.mask, .draw_root = 1 }, s)));
    try testing.expectEqual(@as(u32, 4), (try sampleToken(logits3, .{ .temperature = 0.0, .suppress_mask = built.mask }, null, s)).token_id);

    // EOS id 5 stays unmasked and reachable.
    var eos_data = [_]f32{ -1000, 100, -1000, -1000, -1000, 60 };
    const eos_logits = mlx.mlx_array_new_data(&eos_data, &shape3, 3, .float32);
    defer _ = mlx.mlx_array_free(eos_logits);
    try testing.expectEqual(@as(u32, 5), try evalLazyToken(try sampleTokenLazy(eos_logits, .{ .temperature = 0.0, .suppress_mask = built.mask }, s)));

    // Repeat calls to installSuppressMaskWith free any pre-existing xfm.suppress_mask cleanly.
    var xfm = @import("test_support.zig").testTrunk("qwen4_exp");
    xfm.config.vocab_size = 6;
    xfm.s = s;
    xfm.suppress_mask = null;
    defer if (xfm.suppress_mask) |m| {
        _ = mlx.mlx_array_free(m);
    };

    sut.installSuppressMaskWith(&xfm, &tok, &.{5}, .cjk, "--ban-script");
    try testing.expect(xfm.suppress_mask != null);
    try testing.expectEqual(@as(u32, 4), try evalLazyToken(try sampleTokenLazy(logits3, .{ .temperature = 0.0, .suppress_mask = xfm.suppress_mask }, s)));

    // Re-installing replaces and frees the prior mask; turning off frees and clears to null.
    sut.installSuppressMaskWith(&xfm, &tok, &.{5}, .cjk, "--ban-script");
    try testing.expect(xfm.suppress_mask != null);
    sut.installSuppressMaskWith(&xfm, &tok, &.{5}, .off, "default");
    try testing.expect(xfm.suppress_mask == null);
}

/// Deterministic Gaussian logits (Box-Muller over an xorshift stream): diffuse
/// enough that the nucleus for top_p 0.95 spans thousands of tokens, which is
/// where a narrow cumulative accumulator loses the tail.
fn samplerTestRow(host: []f32, seed: u64, sigma: f32) void {
    var rng: u64 = seed | 1;
    var i: usize = 0;
    while (i < host.len) : (i += 2) {
        var u: [2]f64 = undefined;
        for (&u) |*d| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            d.* = (@as(f64, @floatFromInt(rng >> 11)) + 1.0) / 9007199254740994.0;
        }
        const r = @sqrt(-2.0 * @log(u[0]));
        const a = 6.283185307179586 * u[1];
        host[i] = @floatCast(r * @cos(a) * @as(f64, sigma));
        if (i + 1 < host.len) host[i + 1] = @floatCast(r * @sin(a) * @as(f64, sigma));
    }
}

/// Nucleus the sampler is meant to keep, in f64: ranked descending, a column is
/// in when less than top_p of the mass outranks it.
fn samplerTestExactKeep(allocator: std.mem.Allocator, row: []const f32, top_p: f32) !usize {
    const sorted = try allocator.alloc(f64, row.len);
    defer allocator.free(sorted);
    for (row, sorted) |x, *d| d.* = @floatCast(x);
    std.mem.sortUnstable(f64, sorted, {}, comptime std.sort.desc(f64));
    const mx = sorted[0];
    var z: f64 = 0;
    for (sorted) |d| z += @exp(d - mx);
    var above: f64 = 0;
    var keep: usize = 0;
    for (sorted) |d| {
        if (above >= @as(f64, @floatCast(top_p))) break;
        above += @exp(d - mx) / z;
        keep += 1;
    }
    return keep;
}

/// Read an mlx array back as f32 host values. A slice is a strided VIEW, so the
/// read goes through a contiguous copy and a flat reshape, never the base
/// pointer.
fn samplerTestReadFlat(allocator: std.mem.Allocator, arr: mlx.mlx_array, n: usize, s: mlx.mlx_stream) ![]f32 {
    var as_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(as_f32);
    try mlx.check(mlx.mlx_astype(&as_f32, arr, .float32, s));
    var dense = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dense);
    try mlx.check(mlx.mlx_contiguous(&dense, as_f32, false, s));
    const flat_shape = [_]c_int{@intCast(n)};
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, dense, &flat_shape, 1, s));
    try mlx.check(mlx.mlx_array_eval(flat));
    const out = try allocator.alloc(f32, n);
    @memcpy(out, mlx.mlx_array_data_float32(flat).?[0..n]);
    return out;
}

/// Bit equality of two mlx arrays read back as f32: both routes end in one
/// `where` over the same logits, so agreeing on the kept columns is agreeing on
/// every byte.
fn samplerTestExpectSameBits(a: mlx.mlx_array, b: mlx.mlx_array, n: usize, s: mlx.mlx_stream) !void {
    const ad = try samplerTestReadFlat(testing.allocator, a, n, s);
    defer testing.allocator.free(ad);
    const bd = try samplerTestReadFlat(testing.allocator, b, n, s);
    defer testing.allocator.free(bd);
    for (ad, bd, 0..) |x, y, i| {
        if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) {
            std.debug.print("mismatch at {d}: {d} vs {d}\n", .{ i, x, y });
            return error.FilteredLogitsDiffer;
        }
    }
}

fn samplerTestKeptCount(row: []const f32) usize {
    var n: usize = 0;
    for (row) |x| {
        if (x != -std.math.inf(f32)) n += 1;
    }
    return n;
}

test "sampler ranks break ties by the lowest original index" {
    // The contract both filters and both of their routes share. mlx's stable
    // merge sort is what delivers it; if a bump breaks stability this fails.
    const s = mlx.gpuStream();
    const data = [_]f32{ 2.0, 5.0, 5.0, 5.0, 1.0, 5.0 };
    const shape = [_]c_int{ 1, 6 };
    const logits = mlx.mlx_array_new_data(&data, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);
    var ranks = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ranks);
    try ranksDescending(&ranks, logits, s);
    var as_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(as_f32);
    try mlx.check(mlx.mlx_astype(&as_f32, ranks, .float32, s));
    const got = try samplerTestReadFlat(testing.allocator, as_f32, 6, s);
    defer testing.allocator.free(got);
    // The four tied 5.0s come first in ascending column order, then 2.0, then 1.0.
    try testing.expectEqualSlices(f32, &[_]f32{ 1, 2, 3, 5, 0, 4 }, got);
}

test "applyTopP keeps the exact nucleus on a bf16 vocab row" {
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const v: usize = 248320;
    const host = try allocator.alloc(f32, v);
    defer allocator.free(host);
    const rounded = try allocator.alloc(f32, v);
    defer allocator.free(rounded);

    for ([_]u64{ 1, 2, 3, 4, 5, 6 }) |seed| {
        samplerTestRow(host, seed *% 0x9E3779B97F4A7C15, 4.0);
        const shape = [_]c_int{ 1, @intCast(v) };
        const f32_row = mlx.mlx_array_new_data(host.ptr, &shape, 2, .float32);
        defer _ = mlx.mlx_array_free(f32_row);
        var bf16_row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bf16_row);
        try mlx.check(mlx.mlx_astype(&bf16_row, f32_row, .bfloat16, s));

        // The reference reads the row the kernel sees: bf16-rounded values.
        var rt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rt);
        try mlx.check(mlx.mlx_astype(&rt, bf16_row, .float32, s));
        const rt_host = try samplerTestReadFlat(allocator, rt, v, s);
        defer allocator.free(rt_host);
        @memcpy(rounded, rt_host);
        const want = try samplerTestExactKeep(allocator, rounded, 0.95);

        var res = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(res);
        try applyTopP(&res, bf16_row, 0.95, 0, s);
        const res_host = try samplerTestReadFlat(allocator, res, v, s);
        defer allocator.free(res_host);
        // The boundary column's own probability is ~1e-5 here while the f32 scan
        // carries ~1e-7 of error, so the exclusive mass can cross top_p one
        // column early or late against the f64 reference. The defect this pins
        // was 148 columns wide.
        const got = samplerTestKeptCount(res_host);
        const diff = @as(i64, @intCast(want)) - @as(i64, @intCast(got));
        try testing.expect(diff >= -1 and diff <= 1);
    }
}

test "applyTopP at top_p 0 keeps exactly the argmax" {
    // The nucleus is "mass strictly above the rank < top_p"; rank 0 sees 0, so a
    // literal 0 kept nothing and the sampler drew uniformly from the vocabulary.
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const v: usize = 8192;
    const host = try allocator.alloc(f32, v);
    defer allocator.free(host);
    samplerTestRow(host, 0x9E3779B97F4A7C15, 4.0);
    const shape = [_]c_int{ 1, @intCast(v) };
    const row = mlx.mlx_array_new_data(host.ptr, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(row);
    for ([_]u32{ 0, 40 }) |bound| {
        var res = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(res);
        try applyTopP(&res, row, 0.0, bound, s);
        const res_host = try samplerTestReadFlat(allocator, res, v, s);
        defer allocator.free(res_host);
        try testing.expectEqual(@as(usize, 1), samplerTestKeptCount(res_host));
        var best: usize = 0;
        for (host, 0..) |x, i| if (x > host[best]) {
            best = i;
        };
        try testing.expect(std.math.isFinite(res_host[best]));
    }
}

test "topRanksDescending returns the exact top m values and column ids" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    for ([_]usize{ 8192, 248320 }) |v| {
        const rows: usize = 3;
        const host = try allocator.alloc(f32, rows * v);
        defer allocator.free(host);
        for (0..rows) |r| samplerTestRow(host[r * v ..][0..v], (r + 1) *% 0xD1B54A32D192ED03, 4.0);
        // Row 2 quantized to 0.25 steps: thousands of exact ties.
        for (host[2 * v ..][0..v]) |*x| x.* = @round(x.* * 4.0) / 4.0;
        const shape = [_]c_int{ @intCast(rows), @intCast(v) };
        const block = mlx.mlx_array_new_data(host.ptr, &shape, 2, .float32);
        defer _ = mlx.mlx_array_free(block);

        for ([_]u32{ 1, 20, 257 }) |m| {
            var vals = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(vals);
            var ids = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ids);
            try topRanksDescending(&vals, &ids, block, m, s);
            // The whole row's ranking, restricted to its first m: the bar the
            // shortlist has to reproduce, ties included.
            var order = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(order);
            try ranksDescending(&order, block, s);
            var ref_ids = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_ids);
            try sliceLastAxis(&ref_ids, order, 0, m, s);
            var ref_vals = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_vals);
            try mlx.check(mlx.mlx_take_along_axis(&ref_vals, block, ref_ids, -1, s));
            var ids_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ids_f);
            try mlx.check(mlx.mlx_astype(&ids_f, ids, .float32, s));
            var ref_ids_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_ids_f);
            try mlx.check(mlx.mlx_astype(&ref_ids_f, ref_ids, .float32, s));
            try samplerTestExpectSameBits(vals, ref_vals, rows * m, s);
            try samplerTestExpectSameBits(ids_f, ref_ids_f, rows * m, s);
        }
    }
}

test "applyTopK keeps exactly k columns, the highest ranked ones" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const v: usize = 248320;
    const rows: usize = 3;
    const host = try allocator.alloc(f32, rows * v);
    defer allocator.free(host);
    for (0..rows) |r| samplerTestRow(host[r * v ..][0..v], (r + 7) *% 0xD1B54A32D192ED03, 4.0);
    // Row 1 quantized to 1.0 steps: a value cutoff would keep thousands here.
    for (host[v..][0..v]) |*x| x.* = @round(x.*);
    const shape = [_]c_int{ @intCast(rows), @intCast(v) };
    const block = mlx.mlx_array_new_data(host.ptr, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(block);

    for ([_]u32{ 1, 20, 64 }) |k| {
        var res = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(res);
        try applyTopK(&res, block, k, s);
        const rd = try samplerTestReadFlat(allocator, res, rows * v, s);
        defer allocator.free(rd);
        for (0..rows) |r| {
            try testing.expectEqual(@as(usize, k), samplerTestKeptCount(rd[r * v ..][0..v]));
        }
        // Same columns as ranking the whole row.
        var order = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(order);
        try ranksDescending(&order, block, s);
        var ref_ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_ids);
        try sliceLastAxis(&ref_ids, order, 0, k, s);
        var ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref);
        try keepByIndex(&ref, block, ref_ids, s);
        try samplerTestExpectSameBits(res, ref, rows * v, s);
    }
}

test "shortlist top-p equals the whole row's ranking, ties and 248320-wide rows" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    for ([_]usize{ 8192, 248320 }) |v| {
        const rows: usize = 4;
        const host = try allocator.alloc(f32, rows * v);
        defer allocator.free(host);
        for (0..rows) |r| samplerTestRow(host[r * v ..][0..v], (r + 11) *% 0xD1B54A32D192ED03, 4.0);
        // Row 2: 0.25-step ties. Row 3: every column identical — the extreme the
        // rank contract exists for.
        for (host[2 * v ..][0..v]) |*x| x.* = @round(x.* * 4.0) / 4.0;
        for (host[3 * v ..][0..v]) |*x| x.* = 1.5;

        const shape = [_]c_int{ @intCast(rows), @intCast(v) };
        const block = mlx.mlx_array_new_data(host.ptr, &shape, 2, .float32);
        defer _ = mlx.mlx_array_free(block);

        for ([_]struct { p: f32, k: u32 }{
            .{ .p = 0.95, .k = 20 },
            .{ .p = 0.8, .k = 50 },
            .{ .p = 0.99, .k = 5 },
            .{ .p = 0.5, .k = 1 },
            .{ .p = 0.95, .k = 257 },
            .{ .p = 1e-6, .k = 20 },
        }) |cfg| {
            var masked = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(masked);
            try applyTopK(&masked, block, cfg.k, s);

            var short = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(short);
            try applyTopP(&short, masked, cfg.p, cfg.k, s);
            var full = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(full);
            try applyTopP(&full, masked, cfg.p, 0, s);
            try samplerTestExpectSameBits(short, full, rows * v, s);

            // Same filtered logits and the same key must draw the same token: the bits above already match, so two
            // keys stand for the rest.
            for (0..2) |d| {
                const key = try seedKey(.{ .seed = 12345, .draw = @intCast(d) });
                defer _ = mlx.mlx_array_free(key);
                var a = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(a);
                var b = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(b);
                try mlx.check(mlx.mlx_random_categorical(&a, short, -1, key, s));
                try mlx.check(mlx.mlx_random_categorical(&b, full, -1, key, s));
                try samplerTestExpectSameBits(a, b, rows, s);
            }
        }
    }
}

test "shortlist top-p holds on rank-3 [B, L, V] blocks" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const v: usize = 8192;
    const rows: usize = 3;
    const host = try allocator.alloc(f32, rows * v);
    defer allocator.free(host);
    for (0..rows) |r| samplerTestRow(host[r * v ..][0..v], (r + 23) *% 0xD1B54A32D192ED03, 4.0);
    const shape = [_]c_int{ 1, @intCast(rows), @intCast(v) };
    const block = mlx.mlx_array_new_data(host.ptr, &shape, 3, .float32);
    defer _ = mlx.mlx_array_free(block);

    var masked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked);
    try applyTopK(&masked, block, 20, s);
    var short = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(short);
    try applyTopP(&short, masked, 0.95, 20, s);
    var full = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(full);
    try applyTopP(&full, masked, 0.95, 0, s);
    try samplerTestExpectSameBits(short, full, rows * v, s);

    // Per-ROW cutoffs: a block-wide filter would mask whole rows to -inf.
    const sd = try samplerTestReadFlat(allocator, short, rows * v, s);
    defer allocator.free(sd);
    for (0..rows) |r| {
        const kept = samplerTestKeptCount(sd[r * v ..][0..v]);
        try testing.expect(kept > 0 and kept <= 20);
    }
}

test "a group's joined probability block slices row-for-row into the per-row filter" {
    // Ragged widths, three rows: the axis-bug class ("one row cannot reveal an
    // axis bug"), and the offsets the projection's own walk produces.
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const v: usize = 8192;
    const widths = [_]u32{ 3, 2, 4 };
    const sampling = SamplingParams{ .temperature = 1.0, .top_p = 0.95, .top_k = 20 };

    var rows: [widths.len]mlx.mlx_array = undefined;
    var built: usize = 0;
    defer for (rows[0..built]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (widths, 0..) |w, r| {
        const host = try allocator.alloc(f32, @as(usize, w) * v);
        defer allocator.free(host);
        for (0..w) |p| samplerTestRow(host[p * v ..][0..v], (r * 8 + p + 1) *% 0xD1B54A32D192ED03, 4.0);
        const shape = [_]c_int{ 1, @intCast(w), @intCast(v) };
        const f32_rows = mlx.mlx_array_new_data(host.ptr, &shape, 3, .float32);
        defer _ = mlx.mlx_array_free(f32_rows);
        rows[r] = mlx.mlx_array_new();
        built = r + 1;
        // bf16 like the verify block the lm_head produces.
        try mlx.check(mlx.mlx_astype(&rows[r], f32_rows, .bfloat16, s));
    }

    var joined = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(joined);
    {
        const vec = mlx.mlx_vector_array_new_data(&rows, widths.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 1, s));
    }
    const block = try groupProbsBlock(joined, sampling, s);
    defer _ = mlx.mlx_array_free(block);

    var offset: c_int = 0;
    for (widths, 0..) |w, r| {
        const got = try groupProbsRow(block, offset, w, s);
        defer _ = mlx.mlx_array_free(got);
        const want = try probsAllPositions(rows[r], sampling, s);
        defer _ = mlx.mlx_array_free(want);
        const g_shape = mlx.getShape(got);
        try testing.expectEqual(@as(c_int, 1), g_shape[0]);
        try testing.expectEqual(@as(c_int, @intCast(w)), g_shape[1]);
        try samplerTestExpectSameBits(got, want, @as(usize, w) * v, s);
        offset += @intCast(w);
    }
}

/// The composition every sampling site ran before `filterTopKTopP`: top-k, then
/// top-p bounded by that same k. The reference the one-pass filter is pinned to.
fn samplerTestComposed(res: *mlx.mlx_array, logits: mlx.mlx_array, top_p: f32, top_k: u32, s: mlx.mlx_stream) !void {
    var after_k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(after_k);
    if (top_k > 0) {
        try applyTopK(&after_k, logits, top_k, s);
    } else {
        try mlx.check(mlx.mlx_array_set(&after_k, logits));
    }
    if (top_p < 1.0) return applyTopP(res, after_k, top_p, top_k, s);
    return mlx.check(mlx.mlx_array_set(res, after_k));
}

test "filterTopKTopP is byte-identical to the two-pass composition" {
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const Setting = struct { p: f32, k: u32 };
    const settings = [_]Setting{
        .{ .p = 0.95, .k = 20 }, .{ .p = 0.9, .k = 1 },  .{ .p = 1.0, .k = 20 },
        .{ .p = 0.95, .k = 0 },  .{ .p = 0.5, .k = 50 }, .{ .p = 0.95, .k = 999999 },
    };
    for ([_]usize{ 8192, 248320 }) |v| {
        const rows: usize = 3;
        const host = try allocator.alloc(f32, rows * v);
        defer allocator.free(host);
        samplerTestRow(host[0..v], 0x9E3779B97F4A7C15, 4.0);
        // Row 1 quantized to 0.25 steps: thousands of exact ties at the cutoff.
        samplerTestRow(host[v..][0..v], 0xD1B54A32D192ED03, 4.0);
        for (host[v..][0..v]) |*x| x.* = @round(x.* * 4.0) / 4.0;
        // Row 2 all equal: every column ties, so the ranking alone decides.
        @memset(host[2 * v ..][0..v], 1.25);

        // `[m, V]` and `[1, L, V]`: the mask must stay per ROW on both ranks.
        for ([_]usize{ 2, 3 }) |rank| {
            const shape2 = [_]c_int{ @intCast(rows), @intCast(v) };
            const shape3 = [_]c_int{ 1, @intCast(rows), @intCast(v) };
            const shape: []const c_int = if (rank == 2) &shape2 else &shape3;
            const f32_block = mlx.mlx_array_new_data(host.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(f32_block);
            var block = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(block);
            try mlx.check(mlx.mlx_astype(&block, f32_block, .bfloat16, s));
            for (settings) |cfg| {
                var want = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(want);
                try samplerTestComposed(&want, block, cfg.p, cfg.k, s);
                var got = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(got);
                try filterTopKTopP(&got, block, cfg.p, cfg.k, s);
                samplerTestExpectSameBits(got, want, rows * v, s) catch |e| {
                    std.debug.print("v={d} rank={d} top_p={d} top_k={d}\n", .{ v, rank, cfg.p, cfg.k });
                    return e;
                };
            }
        }
    }
}

test "no block decoder commits an argmax over a suppressed id" {
    // A row whose raw argmax is a padding id past the defined vocabulary, plus a
    // flagged special: both must lose to the best legal column. Run at the block
    // widths the committing decoders verify at (MTP and the gemma drafter `1 + m`,
    // block drafter), so a per-position axis bug cannot hide. WHICH decoders
    // are covered is a compile-time property: every commit site takes a
    // `CommittedArgmax`, and only `verifyArgmax` returns one.
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const v: usize = 512;
    const defined: usize = 500;
    const flagged = [_]u32{7};
    for ([_]usize{ 2, 3, 5 }) |rows| try suppressedArgmaxCase(allocator, s, v, defined, &flagged, rows);
}

fn suppressedArgmaxCase(allocator: std.mem.Allocator, s: mlx.mlx_stream, v: usize, defined: usize, flagged: []const u32, rows: usize) !void {
    const host = try allocator.alloc(f32, rows * v);
    defer allocator.free(host);
    @memset(host, 0.0);
    for (0..rows) |r| {
        const row = host[r * v ..][0..v];
        row[505] = 9.0; // padding row: highest of all
        row[7] = 8.0; // flagged special: second
        row[100 + r] = 7.0; // the best LEGAL id, different per position
    }
    const shape = [_]c_int{ 1, @intCast(rows), @intCast(v) };
    const f32_block = try mlx.newData(host.ptr, &shape, .float32);
    defer _ = mlx.mlx_array_free(f32_block);
    var block = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(block);
    try mlx.check(mlx.mlx_astype(&block, f32_block, .bfloat16, s));
    const mask = try buildSuppressMask(flagged, defined, v, s);
    defer _ = mlx.mlx_array_free(mask);

    var raw = try verifyArgmax(block, null, s);
    defer raw.deinit();
    const raw_ids = try samplerTestReadFlat(allocator, raw.lazy(), rows, s);
    defer allocator.free(raw_ids);
    for (raw_ids) |id| try testing.expectEqual(@as(f32, 505), id);

    var masked = try verifyArgmax(block, mask, s);
    defer masked.deinit();
    const ids = try samplerTestReadFlat(allocator, masked.lazy(), rows, s);
    defer allocator.free(ids);
    for (ids, 0..) |id, r| try testing.expectEqual(@as(f32, @floatFromInt(100 + r)), id);
}

test "argmax-only requests: greedy with nothing that reads past the argmax" {
    const greedy: SamplingParams = .{ .temperature = 0.0 };
    try std.testing.expect(argmaxOnlyRequest(greedy));
    try std.testing.expect(argmaxOnlyRequest(.{ .temperature = 0.8, .top_k = 1 }));
    try std.testing.expect(!argmaxOnlyRequest(.{ .temperature = 0.7 }));
    try std.testing.expect(!argmaxOnlyRequest(.{ .temperature = 0.0, .repeat_penalty = 1.1 }));
    try std.testing.expect(!argmaxOnlyRequest(.{ .temperature = 0.0, .presence_penalty = 0.5 }));
    var cf: CallForce = undefined;
    try std.testing.expect(!argmaxOnlyRequest(.{ .temperature = 0.0, .call_force = &cf }));
    var c: Constraint = undefined;
    try std.testing.expect(!argmaxOnlyRequest(.{ .temperature = 0.0, .constraint = &c }));
}

test "a lazy penalty allocation failure fails the request instead of sampling unpenalized" {
    const s = mlx.gpuStream();
    const host = [_]f32{ 5, 4, 3, 2 };
    const logits = mlx.mlx_array_new_data(&host, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);
    for (0..1) |fail_index| {
        var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_index });
        try expectError(error.OutOfMemory, penalizedSampleLazy(failing.allocator(), logits, .{ .temperature = 0, .presence_penalty = 2 }, &.{0}, s));
    }
}

test "sampler: MLX errors in probsAllPositions, probsAtLastPos, sampleTokenLazy, sampleRowsLazy, sampleRowsLazyConcat, and seedKey propagate without clobbering the latched error" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var msg: [256]u8 = undefined;
    defer mlx.armLatchingFaultForTest(0);
    defer _ = mlx.takeError(&msg);

    {
        mlx.armLatchingMemoryFaultForTest(1);
        const res = seedKey(.{ .seed = 42 });
        const fired = mlx.latchingFaultFiredForTest();
        mlx.armLatchingFaultForTest(0);
        try testing.expect(fired);
        if (res) |arr| {
            _ = mlx.mlx_array_free(arr);
            return error.TestUnexpectedResult;
        } else |err| {
            try testing.expectEqual(error.TensorError, err);
        }
        const latched = mlx.takeError(&msg) orelse return error.MissingLatchedError;
        try testing.expect(std.mem.indexOf(u8, latched, "Insufficient Memory") != null);
    }

    const V: usize = 8;
    const mask = try buildSuppressMask(&[_]u32{3}, 0, V, s);
    defer _ = mlx.mlx_array_free(mask);
    var data = [_]f32{ 0.1, 0.2, 0.3, 10.0, 0.4, 5.0, 0.5, 0.6 };
    const shape3 = [_]c_int{ 1, 1, V };
    const row0 = mlx.mlx_array_new_data(&data, &shape3, 3, .float32);
    defer _ = mlx.mlx_array_free(row0);
    const row1 = mlx.mlx_array_new_data(&data, &shape3, 3, .float32);
    defer _ = mlx.mlx_array_free(row1);
    const rows = [_]mlx.mlx_array{ row0, row1 };

    const sp = SamplingParams{
        .temperature = 0.7,
        .top_k = 4,
        .top_p = 0.9,
        .min_p = 0.05,
        .suppress_mask = mask,
        .draw_root = 42,
    };
    const row_params = [_]SamplingParams{ sp, sp };
    var seeded_sp = sp;
    seeded_sp.seed = 42;
    const seeded_row_params = [_]SamplingParams{ seeded_sp, seeded_sp };

    const Case = enum { probs_all, probs_last, token_lazy, rows_lazy, rows_lazy_concat };
    for ([_]Case{ .probs_all, .probs_last, .token_lazy, .rows_lazy, .rows_lazy_concat }) |c| {
        var k: u64 = 1;
        while (true) : (k += 1) {
            mlx.armLatchingMemoryFaultForTest(k);
            const res = switch (c) {
                .probs_all => probsAllPositions(row0, sp, s),
                .probs_last => probsAtLastPos(row0, sp, s),
                .token_lazy => sampleTokenLazy(row0, seeded_sp, s),
                .rows_lazy => sampleRowsLazy(&rows, &row_params, s),
                .rows_lazy_concat => sampleRowsLazy(&rows, &seeded_row_params, s),
            };
            const fired = mlx.latchingFaultFiredForTest();
            mlx.armLatchingFaultForTest(0);
            if (!fired) {
                const arr = try res;
                _ = mlx.mlx_array_free(arr);
                try testing.expect(k > 5);
                break;
            }
            if (res) |arr| {
                _ = mlx.mlx_array_free(arr);
                return error.TestUnexpectedResult;
            } else |err| {
                try testing.expectEqual(error.TensorError, err);
            }
            const latched = mlx.takeError(&msg) orelse return error.MissingLatchedError;
            try testing.expect(std.mem.indexOf(u8, latched, "Insufficient Memory") != null);
        }
    }
}

test "seen_penalty: Counter follows growing ids and starts over when they are not the ones it tallied" {
    var c: seen_penalty.Counter = .{};
    defer c.deinit();
    const v = 8;
    try c.sync(&.{ 1, 2, 2 }, v);
    try testing.expectEqualSlices(i32, &.{ 0, 1, 2, 0, 0, 0, 0, 0 }, c.counts);
    try c.sync(&.{ 1, 2, 2, 7, 2, 99 }, v); // grown: only the tail is tallied; 99 is outside the vocab
    try testing.expectEqualSlices(i32, &.{ 0, 1, 3, 0, 0, 0, 0, 1 }, c.counts);
    try testing.expectEqual(@as(usize, 6), c.synced);
    try c.sync(&.{ 1, 2, 2, 7, 2, 99 }, v); // unchanged
    try testing.expectEqualSlices(i32, &.{ 0, 1, 3, 0, 0, 0, 0, 1 }, c.counts);
    try c.sync(&.{ 1, 2 }, v); // shorter: a new request on the same buffer
    try testing.expectEqualSlices(i32, &.{ 0, 1, 1, 0, 0, 0, 0, 0 }, c.counts);
    try c.sync(&.{ 4, 2, 5 }, v); // longer but another first id
    try testing.expectEqualSlices(i32, &.{ 0, 0, 1, 0, 1, 1, 0, 0 }, c.counts);
    try c.sync(&.{ 4, 2, 5, 6 }, 16); // another vocab
    try testing.expectEqual(@as(usize, 16), c.counts.len);
    try testing.expectEqual(@as(i32, 1), c.counts[6]);
    c.reset();
    try c.sync(&.{}, 16);
    for (c.counts) |n| try testing.expectEqual(@as(i32, 0), n);
}

test "seen_penalty: Counter's array is buildCounts' array" {
    const a = testing.allocator;
    var c: seen_penalty.Counter = .{};
    defer c.deinit();
    const ids = [_]u32{ 5, 3, 5, 9, 63, 64 };
    for (1..ids.len + 1) |n| {
        const got = try c.array(ids[0..n], 64);
        defer _ = mlx.mlx_array_free(got);
        const want = try seen_penalty.buildCounts(a, ids[0..n], 64);
        defer _ = mlx.mlx_array_free(want);
        try mlx.check(mlx.mlx_array_eval(got));
        try mlx.check(mlx.mlx_array_eval(want));
        try testing.expectEqualSlices(i32, mlx.mlx_array_data_int32(want).?[0..64], mlx.mlx_array_data_int32(got).?[0..64]);
    }
}

test "seen_penalty: shiftRows by the block of drafted columns equals the dense count tensor, duplicate and out-of-range ids included" {
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const v: usize = 40;
    const Case = struct { committed: []const u32, ids: []const i32 };
    const cases = [_]Case{
        .{ .committed = &.{ 3, 7, 7, 12 }, .ids = &.{ 7, 5, 5, 31, 3, 7 } },
        .{ .committed = &.{}, .ids = &.{ 9, 9, 9, 2 } },
        .{ .committed = &.{ 0, 39 }, .ids = &.{20} },
        .{ .committed = &.{1}, .ids = &.{ 39, 0, 39, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 } },
        // Stray ids clamp onto columns 0 and 39: they must count for nothing there, valid ids of those columns still do.
        .{ .committed = &.{ 0, 39, 39 }, .ids = &.{ -1, 0, 40, 39, 45, -7, 39, 0 } },
        .{ .committed = &.{ 0, 39 }, .ids = &.{ -1, 40, 45 } },
        .{ .committed = &.{5}, .ids = &.{ 0, -1, 39, 40, 0, 39 } },
    };
    const pens = [_]seen_penalty.Penalties{
        .{ .repeat = 1.3 },
        .{ .presence = 1.5 },
        .{ .repeat = 0.8, .presence = 0.25 },
        .{ .frequency = 0.6 },
        .{ .repeat = 1.2, .presence = 0.3, .frequency = 0.45 },
    };
    for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dtype| {
        for (cases) |c| {
            const rows = c.ids.len;
            var host: [17 * v]f32 = undefined;
            for (host[0 .. rows * v], 0..) |*x, i| x.* = @as(f32, @floatFromInt((i * 37) % 23)) * 0.375 - 4.0;
            const shape = [_]c_int{ 1, @intCast(rows), @intCast(v) };
            const raw = try mlx.newData(&host, &shape, .float32);
            defer _ = mlx.mlx_array_free(raw);
            var block = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(block);
            try mlx.check(mlx.mlx_astype(&block, raw, dtype, s));
            const id_shape = [_]c_int{ 1, @intCast(rows) };
            const ids = try mlx.newData(c.ids.ptr, &id_shape, .int32);
            defer _ = mlx.mlx_array_free(ids);
            const committed = try seen_penalty.buildCounts(a, c.committed, v);
            defer _ = mlx.mlx_array_free(committed);
            for (pens) |p| {
                var fast = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(fast);
                try seen_penalty.shiftRows(&fast, block, ids, committed, p, s);
                var dense = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(dense);
                try seen_penalty.shiftRowsDense(&dense, block, ids, committed, p, s);
                try testing.expectEqual(mlx.mlx_array_dtype(dense), mlx.mlx_array_dtype(fast));
                const got = try readFlat(a, fast, rows * v, s);
                defer a.free(got);
                const want = try readFlat(a, dense, rows * v, s);
                defer a.free(want);
                try testing.expectEqualSlices(f32, want, got);
            }
        }
    }
}

fn readFlat(allocator: std.mem.Allocator, arr: mlx.mlx_array, n: usize, s: mlx.mlx_stream) ![]f32 {
    var as_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(as_f32);
    try mlx.check(mlx.mlx_astype(&as_f32, arr, .float32, s));
    var dense = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dense);
    try mlx.check(mlx.mlx_contiguous(&dense, as_f32, false, s));
    try mlx.check(mlx.mlx_array_eval(dense));
    const out = try allocator.alloc(f32, n);
    @memcpy(out, mlx.mlx_array_data_float32(dense).?[0..n]);
    return out;
}

test "sampleStep: counted penalties and pre-sized padded grammar mask match uncounted/unpadded with zero per-token alloc" {
    const a = testing.allocator;
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    const defined_vocab: usize = 24;
    const logits_vocab: usize = 32;
    var host_logits: [logits_vocab]f32 = undefined;
    for (&host_logits, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.25 - 2.0;
    host_logits[10] = 6.0;
    host_logits[11] = 5.6;
    host_logits[28] = 99.0; // padding slot past defined_vocab; must stay masked out

    const shape = [_]c_int{ 1, 1, @intCast(logits_vocab) };
    const logits = try mlx.newData(&host_logits, &shape, .float32);
    defer _ = mlx.mlx_array_free(logits);

    var short_mask: [defined_vocab]bool = @splat(false);
    short_mask[10] = true;
    short_mask[11] = true;
    short_mask[12] = true;

    var padded_mask: [logits_vocab]bool = @splat(false);
    @memcpy(padded_mask[0..defined_vocab], &short_mask);

    const generated = [_]u32{ 10, 10, 10, 12 };
    const sp: SamplingParams = .{
        .temperature = 0.0,
        .repeat_penalty = 1.5,
        .presence_penalty = 0.4,
        .frequency_penalty = 0.5,
    };

    const ref_lazy = try sut.sampleStep(a, .{
        .logits = logits,
        .sampling = sp,
        .generated = &generated,
        .grammar = &short_mask,
    }, s);
    defer _ = mlx.mlx_array_free(ref_lazy);
    try mlx.check(mlx.mlx_array_eval(ref_lazy));
    var ref_tok: i32 = -1;
    try mlx.check(mlx.mlx_array_item_int32(&ref_tok, ref_lazy));

    var counter: seen_penalty.Counter = .{};
    defer counter.deinit();
    // With pre-sized padded_mask + incremental counter, sampleStep must not touch `allocator` at all!
    const fast_lazy = try sut.sampleStep(testing.failing_allocator, .{
        .logits = logits,
        .sampling = sp,
        .generated = &generated,
        .grammar = &padded_mask,
        .counter = &counter,
    }, s);
    defer _ = mlx.mlx_array_free(fast_lazy);
    try mlx.check(mlx.mlx_array_eval(fast_lazy));
    var fast_tok: i32 = -1;
    try mlx.check(mlx.mlx_array_item_int32(&fast_tok, fast_lazy));

    try testing.expectEqual(ref_tok, fast_tok);
    try testing.expectEqual(@as(i32, 11), fast_tok); // token 10 heavily penalized, padding 28 masked out

    // Second step with one more generated id reuses counter incrementally with zero allocator calls.
    const generated2 = [_]u32{ 10, 10, 10, 12, 11, 11, 11 };
    const ref2 = try sut.sampleStep(a, .{
        .logits = logits,
        .sampling = sp,
        .generated = &generated2,
        .grammar = &short_mask,
    }, s);
    defer _ = mlx.mlx_array_free(ref2);
    try mlx.check(mlx.mlx_array_eval(ref2));
    var ref2_tok: i32 = -1;
    try mlx.check(mlx.mlx_array_item_int32(&ref2_tok, ref2));

    const fast2 = try sut.sampleStep(testing.failing_allocator, .{
        .logits = logits,
        .sampling = sp,
        .generated = &generated2,
        .grammar = &padded_mask,
        .counter = &counter,
    }, s);
    defer _ = mlx.mlx_array_free(fast2);
    try mlx.check(mlx.mlx_array_eval(fast2));
    var fast2_tok: i32 = -1;
    try mlx.check(mlx.mlx_array_item_int32(&fast2_tok, fast2));
    try testing.expectEqual(ref2_tok, fast2_tok);
}

test "sampleStep: counted penalties under rollback/truncation/rewind/vocab-change and short/equal/long grammar masks" {
    const a = testing.allocator;
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    var counter: seen_penalty.Counter = .{};
    defer counter.deinit();

    const sp: SamplingParams = .{
        .temperature = 0.0,
        .repeat_penalty = 1.6,
        .presence_penalty = 0.5,
        .frequency_penalty = 0.7,
    };

    const sequences = [_][]const u32{
        &.{ 3, 3, 3, 5 }, // initial grow
        &.{ 3, 3, 3, 5, 4, 4 }, // append
        &.{ 3, 3 }, // rollback / truncation!
        &.{ 2, 3, 5 }, // different first id (slot reuse)!
        &.{ 2, 3, 6 }, // same length, different last id!
        &.{}, // empty after non-empty
        &.{ 4, 4, 4, 4, 4, 3, 3 }, // regrow
    };

    for ([_]usize{ 16, 24, 16 }) |vocab| {
        const host_logits = try a.alloc(f32, vocab);
        defer a.free(host_logits);
        for (host_logits, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.1 - 1.0;
        host_logits[3] = 5.0;
        host_logits[4] = 4.9;
        host_logits[5] = 4.8;
        host_logits[vocab - 1] = 100.0; // must be masked out when outside mask

        const shape = [_]c_int{ 1, 1, @intCast(vocab) };
        const logits = try mlx.newData(host_logits.ptr, &shape, .float32);
        defer _ = mlx.mlx_array_free(logits);

        // Test short (< vocab), equal (== vocab), and longer (> vocab) grammar masks!
        const m_short = try a.alloc(bool, vocab - 4);
        defer a.free(m_short);
        @memset(m_short, false);
        m_short[3] = true;
        m_short[4] = true;
        m_short[5] = true;

        const m_eq = try a.alloc(bool, vocab);
        defer a.free(m_eq);
        @memset(m_eq, false);
        @memcpy(m_eq[0..m_short.len], m_short);

        const m_long = try a.alloc(bool, vocab + 7);
        defer a.free(m_long);
        @memset(m_long, true); // even with true in tail > vocab, maskForLogitVocab truncates to vocab!
        @memcpy(m_long[0..vocab], m_eq);

        for (sequences) |seq| {
            for ([_][]const bool{ m_short, m_eq, m_long }) |mask| {
                const ref_lazy = try sut.sampleStep(a, .{
                    .logits = logits,
                    .sampling = sp,
                    .generated = seq,
                    .grammar = mask,
                }, s);
                defer _ = mlx.mlx_array_free(ref_lazy);
                try mlx.check(mlx.mlx_array_eval(ref_lazy));
                var ref_tok: i32 = -1;
                try mlx.check(mlx.mlx_array_item_int32(&ref_tok, ref_lazy));

                const fast_lazy = try sut.sampleStep(a, .{
                    .logits = logits,
                    .sampling = sp,
                    .generated = seq,
                    .grammar = mask,
                    .counter = &counter,
                }, s);
                defer _ = mlx.mlx_array_free(fast_lazy);
                try mlx.check(mlx.mlx_array_eval(fast_lazy));
                var fast_tok: i32 = -1;
                try mlx.check(mlx.mlx_array_item_int32(&fast_tok, fast_lazy));

                try testing.expectEqual(ref_tok, fast_tok);
            }
        }
    }
}

test "shortlistProposalRows: supports MAX_BATCH_ROWS rows on MLX and Cooler and rejects empty or wider batches" {
    try mlx.requireGpu();
    const N: usize = @import("trunk.zig").MAX_BATCH_ROWS;
    const M: usize = 32;
    const V: c_int = 256;

    const sampling = SamplingParams{ .temperature = 0.7, .top_p = 0.95, .top_k = 16, .draw_root = 1 };
    var too_many_rows: [N + 1]usize = @splat(0);
    var too_many_draws: [N + 1]SamplingParams = @splat(sampling);
    try expectError(error.BatchTooWide, shortlistProposalRows(&.{}, &.{}, sampling, &.{}, mlx.gpuStream()));
    try expectError(error.BatchTooWide, shortlistProposalRows(&.{}, &too_many_rows, sampling, &too_many_draws, mlx.gpuStream()));

    var cands_host: [M]u32 = undefined;
    var exact_host: [M]f32 = undefined;
    for (0..M) |i| {
        cands_host[i] = @intCast(i * 4 + 1);
        exact_host[i] = if (i == 5) 4.0 else 0.1;
    }
    const id_shape = [_]c_int{@intCast(M)};
    const ex_shape = [_]c_int{ 1, 1, @intCast(M) };
    const rows: [N]usize = @splat(0);
    var draws: [N]SamplingParams = @splat(sampling);
    for (&draws, 0..) |*d, j| {
        d.draw_root = 100 + j;
        d.draw = j;
    }

    for ([_]bool{true}) |use_engine| {
        const was_enabled = mlx.engine.enabled;
        mlx.engine.enabled = use_engine;
        defer @import("test_support.zig").restoreEngine(was_enabled);
        const s = if (use_engine) mlx.engine.stream() else mlx.gpuStream();
        const host = mlx.engine.enter(s);
        defer host.end();

        var sl0: mtp_mod.Shortlist = .{
            .cands = mlx.mlx_array_new_data(&cands_host, &id_shape, 1, .uint32),
            .exact = mlx.mlx_array_new_data(&exact_host, &ex_shape, 3, .float32),
            .rows = V,
        };
        defer sl0.deinit();

        const sls = [_]mtp_mod.Shortlist{sl0};
        const out = try shortlistProposalRows(&sls, &rows, sampling, &draws, s);
        defer for (0..N) |j| {
            _ = mlx.mlx_array_free(out.ids[j]);
            _ = mlx.mlx_array_free(out.qs[j]);
        };
        try testing.expect(out.ids[N - 1].ctx != null);
        try testing.expect(out.qs[N - 1].ctx != null);
        try mlx.check(mlx.mlx_array_eval(out.ids[N - 1]));
    }
}

test "sampler unbounded top_p shortlist and fallback match full ranking bitwise" {
    const s = mlx.gpuStream();
    const v = 1024;
    var data: [2 * v]f32 = @splat(0);
    data[17] = 16;
    data[940] = 16;
    for ([_]struct { dims: []const c_int, offset: usize = 0, p: f32 = 0.95, fast: bool, dtype: mlx.mlx_dtype = .float32 }{
        .{ .dims = &.{v}, .fast = true },
        .{ .dims = &.{ 1, v }, .offset = v, .fast = false },
        // Uniform row: the last shortlisted token ties the first omitted one.
        .{ .dims = &.{v}, .offset = v, .p = 255.5 / @as(f32, v), .fast = true },
        .{ .dims = &.{v}, .offset = v, .p = 256.0 / @as(f32, v), .fast = false },
        .{ .dims = &.{ 1, 2, v }, .fast = false },
        .{ .dims = &.{ 1, v }, .p = 0, .fast = true, .dtype = .bfloat16 },
        .{ .dims = &.{ 1, 1, v }, .fast = true, .dtype = .float16 },
        .{ .dims = &.{v}, .p = 0.5, .fast = false },
    }) |case| {
        const raw = mlx.mlx_array_new_data(data[case.offset..].ptr, case.dims.ptr, @intCast(case.dims.len), .float32);
        defer _ = mlx.mlx_array_free(raw);
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        try mlx.check(mlx.mlx_astype(&row, raw, case.dtype, s));
        // On Cooler streams `applyTopPRoute` skips the host-sync shortlist and matches full ranking bitwise.
        var got = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(got);
        try testing.expectEqual(false, try sut.applyTopPRoute(&got, row, case.p, 0, true, s));
        var full = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(full);
        _ = try sut.applyTopPRoute(&full, row, case.p, 0, false, s);
        try samplerTestExpectSameBits(got, full, mlx.mlx_array_size(row), s);
        // Exercise the shortlist kernel directly to verify shortlist acceptance and bitwise parity.
        var sl_out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sl_out);
        try testing.expectEqual(case.fast, try sut.tryNucleusForTest(&sl_out, row, case.p, s));
        if (case.fast) try samplerTestExpectSameBits(sl_out, full, mlx.mlx_array_size(row), s);
    }
}

test "sampler top_p validates rank even when the nucleus is disabled" {
    const s = mlx.gpuStream();
    const scalar = try mlx.newFloat(0);
    defer _ = mlx.mlx_array_free(scalar);
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    try expectError(error.UnsupportedSamplerRank, applyTopP(&out, scalar, 1, 0, s));
}

test "splithunt2: applyTopP treats NaN top_p as disabled matching filterTopKTopP" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const logits_data = [_]f32{ 1.0, 2.0, 0.5, -1.0 };
    const logits = mlx.mlx_array_new_data(&logits_data, &[_]c_int{ 1, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);

    var via_filter = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(via_filter);
    try sut.filterTopKTopP(&via_filter, logits, std.math.nan(f32), 0, s);

    var via_top_p = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(via_top_p);
    try applyTopP(&via_top_p, logits, std.math.nan(f32), 0, s);

    // NaN top_p must disable nucleus (pass all 4 logits through), matching filterTopKTopP.
    try samplerTestExpectSameBits(via_filter, via_top_p, 4, s);
}

test "splithunt2: MLX applyMinP preserves +inf logit (e.g. repeat_penalty) and finite logits beside NaN" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const pinf = std.math.inf(f32);
    const ninf = -std.math.inf(f32);
    const nan = std.math.nan(f32);

    // 1. +inf logit with suppressed id 0 and min_p > 0 must keep id 2 (+inf), never wipe row to all -inf / NaN.
    const row_inf = [_]f32{ ninf, 1.0, pinf, 0.0 };
    const l_inf = mlx.mlx_array_new_data(&row_inf, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(l_inf);
    const probs_inf = try sut.probsAtLastPos(l_inf, .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 0.05 }, s);
    defer _ = mlx.mlx_array_free(probs_inf);
    const p_vals = try sut.proposalTestRead(testing.allocator, probs_inf, 4, s);
    defer testing.allocator.free(p_vals);
    try testing.expect(!std.math.isNan(p_vals[2]));
    try testing.expectApproxEqAbs(@as(f32, 1.0), p_vals[2], 1e-6);

    // 2. Single NaN logit alongside valid finite logits with min_p > 0 must keep the top finite token (id 2).
    const row_nan = [_]f32{ nan, 1.0, 5.0, 0.0 };
    const l_nan = mlx.mlx_array_new_data(&row_nan, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(l_nan);
    const probs_nan = try sut.probsAtLastPos(l_nan, .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 0.05 }, s);
    defer _ = mlx.mlx_array_free(probs_nan);
    const pn_vals = try sut.proposalTestRead(testing.allocator, probs_nan, 4, s);
    defer testing.allocator.free(pn_vals);
    try testing.expect(!std.math.isNan(pn_vals[2]));
    try testing.expect(pn_vals[2] > 0.9);
}

test "splithunt2: topRanksDescending / applyTopK does not drop winning chunk on NaN sibling" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const v: usize = 1024;
    var host: [v]f32 = @splat(0.0);
    host[0] = std.math.nan(f32);
    host[1] = 100.0; // true maximum in chunk 0
    const logits = mlx.mlx_array_new_data(&host, &[_]c_int{ 1, v }, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);

    var top1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(top1);
    try sut.applyTopK(&top1, logits, 1, s);
    const out = try sut.proposalTestRead(testing.allocator, top1, v, s);
    defer testing.allocator.free(out);
    // Token 1 (logit 100.0) must survive top_k=1; chunk 0 must not be poisoned by NaN at index 0.
    try testing.expectEqual(@as(f32, 100.0), out[1]);
}

test "splithunt2: non-finite presence/frequency/repeat penalties must not poison unseen or zero logits to NaN" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const nan = std.math.nan(f32);
    const pinf = std.math.inf(f32);
    const ninf = -std.math.inf(f32);

    // Non-finite penalties must be treated as inactive (or safely clamped), never poisoning vocab to NaN.
    try testing.expect(!seen_penalty.repeatOn(pinf));
    try testing.expect(!seen_penalty.repeatOn(nan));
    try testing.expect(!(seen_penalty.Penalties{ .presence = nan }).active());
    try testing.expect(!(seen_penalty.Penalties{ .frequency = nan }).active());
    try testing.expect(!(seen_penalty.Penalties{ .presence = pinf }).active());
    try testing.expect(!(seen_penalty.Penalties{ .frequency = ninf }).active());
    var mix: sut.Mix = .{ .entry = .sync };
    mix.penalties(.{ .repeat = pinf, .presence = nan, .frequency = ninf });
    try testing.expect(!mix.repeat);
    try testing.expect(!mix.additive);

    // End-to-end sampleToken (greedy) with suppressed id 0 and NaN presence_penalty must still pick id 2 (not 0).
    const mask = try buildSuppressMask(&.{0}, 0, 4, s);
    defer _ = mlx.mlx_array_free(mask);
    const row = [_]f32{ 10.0, 1.0, 5.0, 0.0 };
    const logits = mlx.mlx_array_new_data(&row, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);
    const res = try sut.sampleToken(logits, .{
        .temperature = 0.0,
        .presence_penalty = nan,
        .suppress_mask = mask,
    }, &.{1}, s);
    try testing.expectEqual(@as(u32, 2), res.token_id);

    // Mixed finite + non-finite additive penalties in direct seen_penalty.apply must zero out only the non-finite term.
    const counts = try seen_penalty.buildCounts(testing.allocator, &.{1}, 4);
    defer _ = mlx.mlx_array_free(counts);
    var mixed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mixed);
    try seen_penalty.apply(&mixed, logits, counts, .{ .repeat = 1.0, .presence = 0.5, .frequency = nan }, s);
    const mixed_vals = try sut.proposalTestRead(testing.allocator, mixed, 4, s);
    defer testing.allocator.free(mixed_vals);
    try testing.expectApproxEqAbs(@as(f32, 10.0), mixed_vals[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.5), mixed_vals[1], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 5.0), mixed_vals[2], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.0), mixed_vals[3], 1e-6);
}

test "splithunt3: greedy sampleToken / sampleTokenLazy / sampleRowsLazy / verifyArgmax with NaN logit must pick finite max, not NaN or suppressed id" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const nan = std.math.nan(f32);
    const ninf = -std.math.inf(f32);

    // Suppressed id 0 (-inf), NaN at id 1, finite winner 10.0 at id 2.
    const row = [_]f32{ ninf, nan, 10.0, 1.0 };
    const logits = mlx.mlx_array_new_data(&row, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);
    const greedy = SamplingParams{ .temperature = 0.0 };

    const sync_res = try sut.sampleToken(logits, greedy, null, s);
    try testing.expectEqual(@as(u32, 2), sync_res.token_id);

    const lazy_tok = try evalLazyToken(try sampleTokenLazy(logits, greedy, s));
    try testing.expectEqual(@as(u32, 2), lazy_tok);

    var batch_out: [2]i32 = undefined;
    var batch_params = [_]SamplingParams{ greedy, greedy };
    try sut.sampleRows(&batch_out, &.{ logits, logits }, &batch_params, s);
    try testing.expectEqual(@as(i32, 2), batch_out[0]);

    var va = try sut.verifyArgmax(logits, null, s);
    defer va.deinit();
    try mlx.check(mlx.mlx_array_eval(va.lazy()));
    const va_ids = try va.ids(1);
    try testing.expectEqual(@as(i32, 2), va_ids[0]);
}

test "splithunt3: probsAtLastPos / probsAllPositions / applyTopP sanitize +inf and NaN logits even without min_p" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const pinf = std.math.inf(f32);
    const ninf = -std.math.inf(f32);
    const nan = std.math.nan(f32);

    // 1. +inf logit with min_p == 0 (plain softmax / greedy / top_p) must yield prob=1.0 at id 2, not all-NaN.
    const row_inf = [_]f32{ ninf, 1.0, pinf, 0.0 };
    const l_inf = mlx.mlx_array_new_data(&row_inf, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(l_inf);

    const p_plain = try sut.probsAtLastPos(l_inf, .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 0.0 }, s);
    defer _ = mlx.mlx_array_free(p_plain);
    const pv_plain = try sut.proposalTestRead(testing.allocator, p_plain, 4, s);
    defer testing.allocator.free(pv_plain);
    try testing.expect(!std.math.isNan(pv_plain[2]));
    try testing.expectApproxEqAbs(@as(f32, 1.0), pv_plain[2], 1e-6);

    const p_greedy = try sut.probsAtLastPos(l_inf, .{ .temperature = 0.0 }, s);
    defer _ = mlx.mlx_array_free(p_greedy);
    const pv_greedy = try sut.proposalTestRead(testing.allocator, p_greedy, 4, s);
    defer testing.allocator.free(pv_greedy);
    try testing.expect(!std.math.isNan(pv_greedy[2]));
    try testing.expectApproxEqAbs(@as(f32, 1.0), pv_greedy[2], 1e-6);

    // 2. Single NaN logit with min_p == 0 must not poison probsAtLastPos or applyTopP to all-NaN / all -inf.
    const row_nan = [_]f32{ nan, 1.0, 5.0, 0.0 };
    const l_nan = mlx.mlx_array_new_data(&row_nan, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(l_nan);

    const p_nan = try sut.probsAtLastPos(l_nan, .{ .temperature = 1.0, .top_p = 0.9, .top_k = 0, .min_p = 0.0 }, s);
    defer _ = mlx.mlx_array_free(p_nan);
    const pv_nan = try sut.proposalTestRead(testing.allocator, p_nan, 4, s);
    defer testing.allocator.free(pv_nan);
    try testing.expect(!std.math.isNan(pv_nan[2]));
    try testing.expect(pv_nan[2] > 0.9);
}

test "splithunt3: applyTopP rankedNucleus with single NaN logit must not collapse nucleus mass to top-1" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const nan = std.math.nan(f32);

    // Two tied finite winners (id 1 and id 2, each 50% mass) plus a single NaN at id 0.
    // Under top_p = 0.9, BOTH id 1 and id 2 must survive (`above = [0.0, 0.5, ...] < 0.9`).
    // Because rankedNucleus runs mlx_softmax_axis on unsanitized vals_f32, probs becomes all-NaN,
    // above becomes [0.0, NaN, NaN, NaN], and id 2 is erroneously masked to -inf!
    const row_nan = [_]f32{ nan, 10.0, 10.0, -100.0 };
    const l_nan = mlx.mlx_array_new_data(&row_nan, &[_]c_int{ 1, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(l_nan);
    var out_nan = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_nan);
    try applyTopP(&out_nan, l_nan, 0.9, 0, s);
    const v_nan = try sut.proposalTestRead(testing.allocator, out_nan, 4, s);
    defer testing.allocator.free(v_nan);
    try testing.expectEqual(@as(f32, 10.0), v_nan[1]);
    try testing.expectEqual(@as(f32, 10.0), v_nan[2]);
    try testing.expect(v_nan[0] == -std.math.inf(f32));
}

test "splithunt3: MLX categorical sampleToken / sampleTokenLazy with NaN or +inf logit picks finite/clamped winner" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const nan = std.math.nan(f32);
    const pinf = std.math.inf(f32);
    const ninf = -std.math.inf(f32);

    // Suppressed id 0, NaN at id 1, huge finite logit at id 2.
    const row_nan = [_]f32{ ninf, nan, 100.0, -100.0 };
    const l_nan = mlx.mlx_array_new_data(&row_nan, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(l_nan);
    const res_nan = try sut.sampleToken(l_nan, .{ .temperature = 1.0, .seed = 42, .draw_root = 42 }, null, s);
    try testing.expectEqual(@as(u32, 2), res_nan.token_id);

    // Suppressed id 0, +inf at id 2.
    const row_inf = [_]f32{ ninf, 1.0, pinf, 0.0 };
    const l_inf = mlx.mlx_array_new_data(&row_inf, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(l_inf);
    const res_inf = try sut.sampleToken(l_inf, .{ .temperature = 1.0, .seed = 42, .draw_root = 42 }, null, s);
    try testing.expectEqual(@as(u32, 2), res_inf.token_id);
}

test "splithunt3-siblings: dtype-preserving masks, tryNucleus NaN/+inf, batched sampleRows, and bf16/f16 probsAllPositions" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const nan = std.math.nan(f32);
    const pinf = std.math.inf(f32);
    const ninf = -std.math.inf(f32);

    // 1. applySuppressMask / applyGrammarMask / applyRowMasks preserve bf16 and f16 dtypes.
    const mask = try sut.buildSuppressMask(&.{0}, 0, 4, s);
    defer _ = mlx.mlx_array_free(mask);
    const row_base = [_]f32{ 5.0, 4.0, 3.0, 2.0 };
    const allowed = [_]bool{ true, false, true, true };
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        const raw = mlx.mlx_array_new_data(&row_base, &[_]c_int{ 1, 1, 4 }, 3, .float32);
        defer _ = mlx.mlx_array_free(raw);
        var l_dt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(l_dt);
        try mlx.check(mlx.mlx_astype(&l_dt, raw, dt, s));

        var sup = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sup);
        try applySuppressMask(&sup, l_dt, mask, s);
        try testing.expectEqual(dt, mlx.mlx_array_dtype(sup));

        var gram = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gram);
        try applyGrammarMask(testing.allocator, &gram, l_dt, &allowed, s);
        try testing.expectEqual(dt, mlx.mlx_array_dtype(gram));

        var rowm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rowm);
        try sut.applyRowMasks(&rowm, l_dt, &allowed, 1, 4, s);
        try testing.expectEqual(dt, mlx.mlx_array_dtype(rowm));
    }

    // 2. tryNucleus shortlist path (v = 512 > nucleus_width) with NaN and +inf logits.
    var big: [512]f32 = @splat(-100.0);
    big[0] = nan;
    big[7] = 10.0;
    big[300] = 10.0;
    const l_big = mlx.mlx_array_new_data(&big, &[_]c_int{ 1, 512 }, 2, .float32);
    defer _ = mlx.mlx_array_free(l_big);
    var out_big = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_big);
    try testing.expect(!try sut.applyTopPRoute(&out_big, l_big, 0.9, 0, true, s));
    const v_big = try sut.proposalTestRead(testing.allocator, out_big, 512, s);
    defer testing.allocator.free(v_big);
    try testing.expectEqual(@as(f32, 10.0), v_big[7]);
    try testing.expectEqual(@as(f32, 10.0), v_big[300]);
    try testing.expect(v_big[0] == ninf);
    var out_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_sl);
    try testing.expect(try sut.tryNucleusForTest(&out_sl, l_big, 0.9, s));
    const v_sl = try sut.proposalTestRead(testing.allocator, out_sl, 512, s);
    defer testing.allocator.free(v_sl);
    try testing.expectEqual(@as(f32, 10.0), v_sl[7]);
    try testing.expectEqual(@as(f32, 10.0), v_sl[300]);
    try testing.expect(v_sl[0] == ninf);

    // 3. Multi-row unseeded sampleRows (stacked [2, V] Gumbel path) with NaN / +inf.
    const row_nan = [_]f32{ ninf, nan, 100.0, -100.0 };
    const row_inf = [_]f32{ ninf, 1.0, pinf, 0.0 };
    const l_nan = mlx.mlx_array_new_data(&row_nan, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(l_nan);
    const l_inf = mlx.mlx_array_new_data(&row_inf, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(l_inf);
    var batch_out: [2]i32 = undefined;
    var batch_params = [_]SamplingParams{ .{ .temperature = 1.0, .draw_root = 1 }, .{ .temperature = 1.0, .draw_root = 2 } };
    try sut.sampleRows(&batch_out, &.{ l_nan, l_inf }, &batch_params, s);
    try testing.expectEqual(@as(i32, 2), batch_out[0]);
    try testing.expectEqual(@as(i32, 2), batch_out[1]);

    // 4. probsAllPositions on f16/bf16 with +inf clamps to dtypeMaxFinite (no NaN overflow).
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        var l_dt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(l_dt);
        try mlx.check(mlx.mlx_astype(&l_dt, l_inf, dt, s));
        const p_dt = try sut.probsAllPositions(l_dt, .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 0.0 }, s);
        defer _ = mlx.mlx_array_free(p_dt);
        const pv = try sut.proposalTestRead(testing.allocator, p_dt, 4, s);
        defer testing.allocator.free(pv);
        try testing.expect(!std.math.isNan(pv[2]));
        try testing.expectApproxEqAbs(@as(f32, 1.0), pv[2], 1e-3);
    }
}

test "proof-anchored SamplerFilters: out-of-range min_p, zero-temp probs, invalid-row fallback, and k_one_draw" {
    const a = testing.allocator;
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);

    {
        const row01 = [_]f32{ 0.0, 1.0 };
        var order2: [2]u32 = undefined;
        for ([_]f32{ 2.0, inf }) |q| {
            const d = sampler_draw.hostDraw(&row01, &order2, 1.0, 1.0, 0, q, .{ 3, 5 });
            try testing.expectEqual(@as(u32, 1), d.id);
            try testing.expectEqual(@as(usize, 1), d.kept);
        }
        const d_nan = sampler_draw.hostDraw(&row01, &order2, 1.0, 1.0, 0, nan, .{ 3, 5 });
        try testing.expectEqual(@as(usize, 2), d_nan.kept);

        const sup0_nan1 = [_]f32{ -inf, nan };
        try testing.expectEqual(@as(u32, 1), sampler_draw.hostDraw(&sup0_nan1, &order2, 1.0, 1.0, 0, 0, .{ 1, 2 }).id);
        const nan0_sup1 = [_]f32{ nan, -inf };
        try testing.expectEqual(@as(u32, 0), sampler_draw.hostDraw(&nan0_sup1, &order2, 1.0, 1.0, 0, 0, .{ 1, 2 }).id);
        const sup0_underflow1 = [_]f32{ -inf, -1e38 };
        try testing.expectEqual(@as(u32, 1), sampler_draw.hostDraw(&sup0_underflow1, &order2, 0.05, 1.0, 0, 0, .{ 1, 2 }).id);
        const all_sup = [_]f32{ -inf, -inf };
        try testing.expectEqual(@as(u32, 0), sampler_draw.hostDraw(&all_sup, &order2, 1.0, 1.0, 0, 0, .{ 1, 2 }).id);

        const tied = [_]f32{ 5.0, 5.0 };
        const d_k1 = sampler_draw.hostDraw(&tied, &order2, 1.0, 0.5, 1, 2.0, .{ 7, 9 });
        try testing.expectEqual(@as(u32, 0), d_k1.id);
        try testing.expectEqual(@as(usize, 1), d_k1.kept);
    }

    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const s = mlx.gpuStream();

    {
        const row01 = [_]f32{ 0.0, 1.0 };
        const l3 = try mlx.newData(&row01, &[_]c_int{ 1, 1, 2 }, .float32);
        defer _ = mlx.mlx_array_free(l3);
        for ([_]f32{ 2.0, inf, nan }) |q| {
            const sp = SamplingParams{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = q };
            const p_last = try probsAtLastPos(l3, sp, s);
            defer _ = mlx.mlx_array_free(p_last);
            const host_p = try proposalTestRead(a, p_last, 2, s);
            defer a.free(host_p);
            try testing.expect(std.math.isFinite(host_p[0]) and std.math.isFinite(host_p[1]));
            try testing.expectApproxEqAbs(@as(f32, 1.0), host_p[0] + host_p[1], 1e-5);
            if (q > 1.0) {
                try testing.expectEqual(@as(f32, 0.0), host_p[0]);
                try testing.expectApproxEqAbs(@as(f32, 1.0), host_p[1], 1e-5);
            }
        }
        const was = mlx.engine.enabled;
        mlx.engine.enabled = true;
        defer @import("tensor_helpers_test.zig").restoreEngine(was);
        const es = mlx.engine.stream();
        const got_minp = try sampler_draw.drawHost(a, es, &row01, 1, 2, .float32, 1.0, 1.0, 0, 2.0, &.{.{ 3, 5 }});
        defer a.free(got_minp);
        try testing.expectEqual(@as(u32, 1), got_minp[0]);

        const sup0_nan1 = [_]f32{ -inf, nan };
        const got_nan = try sampler_draw.drawHost(a, es, &sup0_nan1, 1, 2, .float32, 1.0, 1.0, 0, 0, &.{.{ 1, 2 }});
        defer a.free(got_nan);
        try testing.expectEqual(@as(u32, 1), got_nan[0]);

        const sup0_uf1 = [_]f32{ -inf, -1e38 };
        const got_uf = try sampler_draw.drawHost(a, es, &sup0_uf1, 1, 2, .float32, 0.05, 1.0, 0, 0, &.{.{ 1, 2 }});
        defer a.free(got_uf);
        try testing.expectEqual(@as(u32, 1), got_uf[0]);

        const l2 = try mlx.newData(&row01, &[_]c_int{ 1, 2 }, .float32);
        defer _ = mlx.mlx_array_free(l2);
        try expectError(error.SamplerDrawUnsupported, sampler_draw.routed(l2, inf, 1.0, 0, 0, &.{.{ 1, 2 }}, es));

        const got_k1 = try sampler_draw.drawHost(a, es, &row01, 1, 2, .float32, 1.0, 0.5, 1, 2.0, &.{.{ 7, 9 }});
        defer a.free(got_k1);
        try testing.expectEqual(@as(u32, 1), got_k1[0]);
        const tied = [_]f32{ 5.0, 5.0 };
        const got_tie = try sampler_draw.drawHost(a, es, &tied, 1, 2, .float32, 1.0, 0.5, 1, 2.0, &.{.{ 7, 9 }});
        defer a.free(got_tie);
        try testing.expectEqual(@as(u32, 0), got_tie[0]);

        {
            const scope = mlx.engine.enter(es);
            defer scope.end();
            const v_rows = [_]f32{
                -inf, nan, -inf, -inf, -inf, -inf, -inf, -inf,
                0.0,  1.0, -inf, -inf, -inf, -inf, -inf, -inf,
            };
            const d_rows = [_]f32{ -inf, nan, -inf, -inf, -inf, -inf, -inf, -inf };
            const v_arr = try mlx.newData(&v_rows, &[_]c_int{ 2, 8 }, .float32);
            defer _ = mlx.mlx_array_free(v_arr);
            const d_arr = try mlx.newData(&d_rows, &[_]c_int{ 1, 8 }, .float32);
            defer _ = mlx.mlx_array_free(d_arr);
            const rkeys = [_][6]u32{ .{ 1, 2, 3, 4, 5, 6 }, .{ 7, 8, 9, 10, 11, 12 } };
            const out_arr = try sampler_draw.rejectionVerdict(v_arr, d_arr, &.{ 0, 0 }, 1, 1.0, 1.0, 0, 2.0, &rkeys, es);
            defer _ = mlx.mlx_array_free(out_arr);
            try mlx.check(mlx.mlx_array_eval(out_arr));
            const res = try mlx.hostResult(u32, out_arr, null);
            try testing.expectEqual(@as(u32, 0), res[0]);
            try testing.expectEqual(@as(u32, 1), res[1]);
            try testing.expectEqual(@as(u32, 0), res[2]);
            try testing.expectEqual(@as(u32, 1), res[3]);
        }
    }

    {
        const row01 = [_]f32{ 0.0, 1.0 };
        const l3 = try mlx.newData(&row01, &[_]c_int{ 1, 1, 2 }, .float32);
        defer _ = mlx.mlx_array_free(l3);
        for ([_]f32{ 0.0, -1.0, 0.005, nan }) |temp| {
            const sp = SamplingParams{ .temperature = temp, .top_p = 0.9, .top_k = 2, .min_p = 0.1 };
            const p_all = try probsAllPositions(l3, sp, s);
            defer _ = mlx.mlx_array_free(p_all);
            const h_all = try proposalTestRead(a, p_all, 2, s);
            defer a.free(h_all);
            try testing.expectEqual(@as(f32, 0.0), h_all[0]);
            try testing.expectApproxEqAbs(@as(f32, 1.0), h_all[1], 1e-5);

            const p_last = try probsAtLastPos(l3, sp, s);
            defer _ = mlx.mlx_array_free(p_last);
            const h_last = try proposalTestRead(a, p_last, 2, s);
            defer a.free(h_last);
            try testing.expectEqual(@as(f32, 0.0), h_last[0]);
            try testing.expectApproxEqAbs(@as(f32, 1.0), h_last[1], 1e-5);
        }

        const tied = [_]f32{ 5.0, 5.0 };
        const lt3 = try mlx.newData(&tied, &[_]c_int{ 1, 1, 2 }, .float32);
        defer _ = mlx.mlx_array_free(lt3);
        const p_k1 = try probsAtLastPos(lt3, .{ .temperature = 1.0, .top_k = 1, .top_p = 0.5, .min_p = 2.0 }, s);
        defer _ = mlx.mlx_array_free(p_k1);
        const h_k1 = try proposalTestRead(a, p_k1, 2, s);
        defer a.free(h_k1);
        try testing.expectApproxEqAbs(@as(f32, 1.0), h_k1[0], 1e-5);
        try testing.expectEqual(@as(f32, 0.0), h_k1[1]);
    }
}

test "splithunt repro: sampler filteredProbsRows produces NaN on +inf temperature with suppressed logits" {
    const a = testing.allocator;
    const inf = std.math.inf(f32);

    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const s = mlx.gpuStream();

    const row = [_]f32{ -inf, 1.0 };
    const l3 = try mlx.newData(&row, &[_]c_int{ 1, 1, 2 }, .float32);
    defer _ = mlx.mlx_array_free(l3);

    const p_inf = try probsAtLastPos(l3, .{ .temperature = inf, .top_p = 1.0, .top_k = 0, .min_p = 0.0 }, s);
    defer _ = mlx.mlx_array_free(p_inf);
    const h_inf = try proposalTestRead(a, p_inf, 2, s);
    defer a.free(h_inf);
    try testing.expect(std.math.isFinite(h_inf[0]) and std.math.isFinite(h_inf[1]));
    try testing.expectEqual(@as(f32, 0.0), h_inf[0]);
    try testing.expectApproxEqAbs(@as(f32, 1.0), h_inf[1], 1e-5);
}

test "splithunt repro: sampler sampleTokenLazy bypasses greedy guard on NaN/+inf temperature" {
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);

    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const s = mlx.gpuStream();

    const row_hi1 = [_]f32{ -inf, 1.0 };
    const l3_hi1 = try mlx.newData(&row_hi1, &[_]c_int{ 1, 1, 2 }, .float32);
    defer _ = mlx.mlx_array_free(l3_hi1);
    const row_hi0 = [_]f32{ 1.0, -inf };
    const l3_hi0 = try mlx.newData(&row_hi0, &[_]c_int{ 1, 1, 2 }, .float32);
    defer _ = mlx.mlx_array_free(l3_hi0);

    for ([_]f32{ nan, inf }) |bad_t| {
        const tok1_arr = try sampleTokenLazy(l3_hi1, .{ .temperature = bad_t, .seed = 7 }, s);
        defer _ = mlx.mlx_array_free(tok1_arr);
        try mlx.check(mlx.mlx_array_eval(tok1_arr));
        var tok1: i32 = -1;
        try mlx.check(mlx.mlx_array_item_int32(&tok1, tok1_arr));
        try testing.expectEqual(@as(i32, 1), tok1);

        const tok0_arr = try sampleTokenLazy(l3_hi0, .{ .temperature = bad_t, .seed = 7 }, s);
        defer _ = mlx.mlx_array_free(tok0_arr);
        try mlx.check(mlx.mlx_array_eval(tok0_arr));
        var tok0: i32 = -1;
        try mlx.check(mlx.mlx_array_item_int32(&tok0, tok0_arr));
        try testing.expectEqual(@as(i32, 0), tok0);
    }
}

test "sampler draw: isGreedyTemperature and sampleRows handle non-finite temperatures as greedy" {
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);

    try testing.expect(sut.isGreedyTemperature(nan));
    try testing.expect(sut.isGreedyTemperature(inf));
    try testing.expect(sut.isGreedyTemperature(-inf));
    try testing.expect(sut.isGreedyTemperature(-1.0));
    try testing.expect(sut.isGreedyTemperature(0.0));
    try testing.expect(sut.isGreedyTemperature(0.009));
    try testing.expect(!sut.isGreedyTemperature(0.01));
    try testing.expect(!sut.isGreedyTemperature(1.0));

    try mlx.requireGpu();
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const s = mlx.gpuStream();

    const row0 = [_]f32{ -inf, 1.0 };
    const row1 = [_]f32{ 1.0, -inf };
    const l0 = try mlx.newData(&row0, &[_]c_int{ 1, 1, 2 }, .float32);
    defer _ = mlx.mlx_array_free(l0);
    const l1 = try mlx.newData(&row1, &[_]c_int{ 1, 1, 2 }, .float32);
    defer _ = mlx.mlx_array_free(l1);
    const rows_in = [_]mlx.mlx_array{ l0, l1 };
    for ([_]f32{ nan, inf }) |bad_t| {
        var params = [_]SamplingParams{ .{ .temperature = bad_t }, .{ .temperature = bad_t } };
        var out = [_]i32{ -1, -1 };
        try sampleRows(&out, &rows_in, &params, s);
        try testing.expectEqual(@as(i32, 1), out[0]);
        try testing.expectEqual(@as(i32, 0), out[1]);
    }
}
