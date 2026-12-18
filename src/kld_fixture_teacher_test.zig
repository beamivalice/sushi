//! Teacher-fixture tests extracted from `src/kld_fixture.zig` so `kld_fixture.zig` never
//! imports `arch_fixtures_test.zig` / `arch/registry.zig`. Rooted in `src/tests_host_core.zig`.
const std = @import("std");
const testing = std.testing;
const arch_fx = @import("arch_fixtures_test.zig");
const kf = @import("kld_fixture.zig");

test "kld fixture: the real teacher fixture reads back at full width" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var fixture_buf: [std.fs.max_path_bytes]u8 = undefined;
    const fixture = kf.teacherFixture(&fixture_buf, io, arch_fx.qwen_teacher_pack) orelse return error.SkipZigTest;

    var base = try kf.readBaseline(allocator, io, fixture);
    defer base.deinit();
    try testing.expectEqual(@as(usize, 60), base.prompts.len);
    try testing.expectEqual(@as(u32, 64), base.tokens_per_prompt);
    try testing.expectEqualStrings("wikitext2-test-00-robert-boulter", base.prompts[0].id);
    try testing.expectEqualStrings("prompts/00_wikitext2-test-00-robert-boulter", base.prompts[0].dir);

    const gen_path = try std.fmt.allocPrint(allocator, "{s}/prompts/00_wikitext2-test-00-robert-boulter/generated_tokens.txt", .{fixture});
    defer allocator.free(gen_path);
    const gen = try kf.readIdList(allocator, io, gen_path);
    defer allocator.free(gen);
    try testing.expectEqual(@as(usize, 64), gen.len);

    const tok_path = try std.fmt.allocPrint(allocator, "{s}/prompts/00_wikitext2-test-00-robert-boulter/prompt_tokens.txt", .{fixture});
    defer allocator.free(tok_path);
    const ptok = try kf.readIdList(allocator, io, tok_path);
    defer allocator.free(ptok);
    try testing.expectEqual(@as(usize, 343), ptok.len);

    const logits_path = try std.fmt.allocPrint(allocator, "{s}/prompts/00_wikitext2-test-00-robert-boulter/logits.f32", .{fixture});
    defer allocator.free(logits_path);
    const st = try std.Io.Dir.cwd().statFile(io, logits_path, .{});
    const vocab = st.size / (64 * @sizeOf(f32));
    try testing.expectEqual(@as(u64, 248320), vocab);
    try testing.expectEqual(@as(u64, 0), st.size % (64 * @sizeOf(f32)));
}

test "kld fixture: prompt source parses from a teacher fixture dir" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var fixture_buf: [std.fs.max_path_bytes]u8 = undefined;
    const fixture = kf.teacherFixture(&fixture_buf, io, arch_fx.qwen_teacher_pack) orelse return error.SkipZigTest;
    try testing.expectEqual(kf.SourceKind.fixture, try kf.classifySource(io, fixture));
    var from_fixture = try kf.loadPrompts(allocator, io, fixture, 2);
    defer from_fixture.deinit();
    try testing.expectEqual(@as(usize, 2), from_fixture.items.len);
    try testing.expectEqualStrings("wikitext2-test-00-robert-boulter", from_fixture.items[0].id);
    try testing.expect(std.mem.startsWith(u8, from_fixture.items[0].text, "= Robert Boulter ="));
}

test "kld fixture: the recorded strict NLL is the teacher's own log-softmax, as the capture wrote it" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var fixture_buf: [std.fs.max_path_bytes]u8 = undefined;
    const fixture = kf.teacherFixture(&fixture_buf, io, arch_fx.qwen_teacher_pack) orelse return error.SkipZigTest;

    var base = try kf.readBaseline(allocator, io, fixture);
    defer base.deinit();
    try testing.expectEqual(@as(usize, 343), base.prompts[0].prompt_tokens);

    const row = try allocator.alloc(f32, 248320);
    defer allocator.free(row);
    for (base.prompts[0..3]) |fp| {
        try testing.expectEqual(@as(usize, 64), fp.generated_tokens);
        const tokens = try kf.readPromptTokens(allocator, io, fixture, fp.dir);
        defer tokens.deinit(allocator);
        const generated = tokens.generated;

        const teacher = try kf.TeacherLogits.open(allocator, fixture, fp.dir, generated.len);
        defer teacher.close();
        try testing.expectEqual(row.len, teacher.vocab);

        var nll_sum: f64 = 0;
        for (generated, 0..) |token, position| {
            try teacher.readRow(position, row);
            try testing.expectEqual(token, kf.argmaxOf(row));
            const self_score = try kf.scoreRow(row, row, token);
            try testing.expectApproxEqAbs(@as(f64, 0), self_score.kld, 1e-12);
            try testing.expect(self_score.top1);
            try testing.expectApproxEqAbs(self_score.nll, kf.rowNll(row, token), 1e-12);
            nll_sum += self_score.nll;
        }
        const mean = nll_sum / @as(f64, @floatFromInt(generated.len));
        try testing.expectApproxEqAbs(fp.strict_nll_mean, mean, 1e-8);
        try testing.expectApproxEqAbs(fp.strict_perplexity, @exp(mean), 1e-7);
    }
}
