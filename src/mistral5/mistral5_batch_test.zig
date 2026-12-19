const std = @import("std");
const model = @import("mistral5_model.zig");
const native = @import("mistral5_sched.zig");
const sched = @import("../arch/sched.zig");
const Trunk = @import("../trunk.zig").Trunk;
const Slot = @import("../scheduler.zig").Slot;
const idx_mod = @import("mistral5_index.zig");
const expectError = @import("../test_expect.zig").expectError;
const needsScores = @import("mistral5_mtp.zig").needsScores;

test "mistral5 draft score boundary includes the step and every slot" {
    var a: model.Request = .{};
    var b: model.Request = .{};
    a.cache = .{ .pos = 1 };
    b.cache = .{ .pos = idx_mod.topk - 1 };
    try std.testing.expect(!needsScores(&.{ &a, &b }, 1));
    try std.testing.expect(needsScores(&.{ &a, &b }, 2));
}

test "mistral5 packed prefill caps each joined span at the chunk and group limits" {
    var xfm: Trunk = undefined;
    xfm.arch = .mistral5;
    xfm.arch_state = .{};
    xfm.config = .{ .model_type = "mistral5", .static_prefill_chunk = 512 };
    const mistral5_state = @import("mistral5_state.zig");
    var m: model.Model = undefined;
    m.stream = null;
    mistral5_state.of(&xfm).model = &m;
    try std.testing.expectEqual(64, native.packedMaxTokens(&xfm));
    xfm.config.static_prefill_chunk = 12;
    try std.testing.expectEqual(12, native.packedMaxTokens(&xfm));
    var loaded: @import("../model_registry.zig").LoadedModel = undefined;
    loaded.config = &xfm.config;
    loaded.handle = @import("../arch/handle.zig").handleOf(&xfm);
    var slot = Slot.initForTest(std.testing.io, std.testing.allocator, &loaded);
    var prompt: [13]u32 = @splat(1);
    slot.full_prompt = &prompt;
    slot.request = try sched.NativeRequest.create(.mistral5, std.testing.allocator, model.Request{});
    defer if (slot.request) |*r| r.deinit();
    try std.testing.expect(!native.packedPrefillEligible(&sched.slotViewConst(&slot)));
    slot.full_prompt = prompt[0..12];
    try std.testing.expect(native.packedPrefillEligible(&sched.slotViewConst(&slot)));
    slot.cached_tokens = 1;
    try std.testing.expect(!native.packedPrefillEligible(&sched.slotViewConst(&slot)));
    slot.cached_tokens = 0;
    slot.media_start = 0;
    try std.testing.expect(!native.packedPrefillEligible(&sched.slotViewConst(&slot)));
    slot.media_start = null;
    slot.vision_embeddings = @import("../tensor/api.zig").none;
    try std.testing.expect(!native.packedPrefillEligible(&sched.slotViewConst(&slot)));
    slot.vision_embeddings = null;
    var driver: @TypeOf(slot.prefillDriver().?.*) = undefined;
    driver.lookup = .{ .target = null, .rec = .none };
    driver.job = null;
    driver.hot_matched = 0;
    slot.setPrefillDriver(&driver);
    try std.testing.expect(!native.packedPrefillEligible(&sched.slotViewConst(&slot)));
    driver.lookup = null;
    try std.testing.expect(native.packedPrefillEligible(&sched.slotViewConst(&slot)));
    xfm.config.pinned_prefill_chunk = 10;
    try std.testing.expect(!native.packedPrefillEligible(&sched.slotViewConst(&slot)));
    xfm.config.pinned_prefill_chunk = 0;
    xfm.config.interleave_prefill_chunk = 8;
    try std.testing.expect(!native.packedPrefillEligible(&sched.slotViewConst(&slot)));
}

test "mistral5 packed prefill keeps unequal spans independent and rejects overflow before forwarding" {
    var a: model.Request = .{ .limit = 5 };
    var b: model.Request = .{ .limit = 7 };
    var layout: native.PackedLayout = .{ .limit = 12 };
    try expectError(error.Mistral5ContextExceeded, layout.append(&a, 0, 6));
    try expectError(error.Mistral5ContextExceeded, layout.append(&a, 4, 2));
    try expectError(error.Mistral5ContextExceeded, layout.append(&a, std.math.maxInt(usize), 1));
    try std.testing.expectEqual(0, try layout.append(&a, 0, 5));
    try expectError(error.InvalidMistral5Input, layout.append(&a, 0, 1));
    try expectError(error.PackedPrefillUnsupported, layout.append(&b, 0, 8));
    try std.testing.expectEqual(5, try layout.append(&b, 0, 7));
    try std.testing.expectEqual(12, layout.total);
    try std.testing.expect(layout.groups[0].req == &a and layout.groups[0].rows == 5);
    try std.testing.expect(layout.groups[1].req == &b and layout.groups[1].rows == 7);
}

test "mistral5 packed prefill honors streamed expert capacity and cache-dependent routing" {
    var xfm: Trunk = undefined;
    xfm.arch = .mistral5;
    xfm.arch_state = .{};
    const M5Config = @import("mistral5_config.zig").Config;
    const mistral5_state = @import("mistral5_state.zig");
    const c = try M5Config.parseParamsJson(std.testing.allocator, @import("mistral5_fixtures.zig").flash_config);
    xfm.config = .{ .model_type = "mistral_large5", .expert_streaming = true, .expert_cache_slots = 128 };
    M5Config.set(&xfm.config, c);
    defer if (M5Config.ofMut(&xfm.config)) |mc| mc.deinit(std.testing.allocator);
    var m: model.Model = undefined;
    var stream: @import("mistral5_stream.zig").StreamEngine = undefined;
    stream.cache_bias = 0;
    m.stream = &stream;
    mistral5_state.of(&xfm).model = &m;
    try std.testing.expect(native.packedMaxTokens(&xfm) >= 2);
    try std.testing.expectEqual(native.coolerRows(&xfm.config).rows, native.packedMaxTokens(&xfm));
    stream.cache_bias = 0.1;
    try std.testing.expectEqual(0, native.packedMaxTokens(&xfm));
    stream.cache_bias = 0;
    xfm.config.expert_cache_slots = 2;
    try std.testing.expectEqual(0, native.packedMaxTokens(&xfm));
}
