//! The registry's tests live apart from it: `registry.zig` is reached by the host tier, which links no MLX, and these
//! read every `arch.zig`.
const std = @import("std");
const opts = @import("build_options");
const registry = @import("registry.zig");
const traits = @import("traits.zig");

const Tag = registry.Tag;
const Mod = registry.Mod;
const tags = std.meta.tags(Tag);

test "every enabled arch exposes typed BillingTraits, KernelTraits, RuntimeTraits, PrefixTraits, SpecTraits, and SpecRoundTraits" {
    const testing = std.testing;
    @import("prefix.zig").assertContracts();
    inline for (tags) |t| {
        const M = Mod(t);
        const bt: traits.BillingTraits = M.billing_traits;
        const kt: traits.KernelTraits = M.kernel_traits;
        const rt: traits.RuntimeTraits = M.runtime_traits;
        const sr: traits.SpecRoundTraits = M.spec_round_traits;
        _ = .{ kt, sr };
        const PT = @TypeOf(M.prefix_traits);
        try testing.expect(PT == traits.PrefixTraits(PT.State, PT.Rows, PT.CacheState));
        const ST = @TypeOf(M.spec_traits);
        try testing.expect(ST == traits.SpecTraits(ST.Head, ST.Cache));

        // Cross-trait coupling invariants: prevent partial hook wiring from degrading into silent no-ops or leaks.
        try testing.expectEqual(bt.supports_adaptive, rt.adaptive_enabled != null);
        try testing.expectEqual(bt.supports_adaptive, rt.adaptive_attach_profiles != null);
        try testing.expectEqual(bt.supports_adaptive, rt.adaptive_rebind != null);
        try testing.expectEqual(bt.supports_adaptive, rt.adaptive_follow != null);
        try testing.expectEqual(bt.supports_adaptive, rt.adaptive_stamp_identity != null);
        try testing.expectEqual(bt.supports_adaptive, rt.adaptive_capture != null);
        try testing.expectEqual(bt.supports_adaptive, rt.adaptive_capture_all != null);
        try testing.expectEqual(bt.supports_adaptive, rt.adaptive_attach != null);

        const has_plan = rt.plan_build != null;
        try testing.expectEqual(has_plan, rt.plan_record != null);
        try testing.expectEqual(has_plan, rt.plan_arena != null);

        const has_sample = rt.sample_begin != null;
        try testing.expectEqual(has_sample, rt.sample_token != null);
        try testing.expectEqual(has_sample, rt.sample_forced != null);
        try testing.expectEqual(has_sample, rt.sample_end != null);
        try testing.expectEqual(has_sample, rt.sample_fail != null);

        const has_glue = rt.glue_begin != null;
        try testing.expectEqual(has_glue, rt.glue_keep != null);
        try testing.expectEqual(has_glue, rt.glue_end != null);
        try testing.expectEqual(has_glue, rt.glue_abort != null);

        const has_aux_head = rt.load_head != null;
        try testing.expectEqual(has_aux_head, rt.load_free_head != null);
        try testing.expectEqual(has_aux_head, rt.load_head_depth_cap != null);

        const has_ubench_mark = rt.load_ubench_mark != null;
        try testing.expectEqual(has_ubench_mark, rt.load_ubench_rollback != null);
        try testing.expectEqual(has_ubench_mark, rt.load_ubench_drop_mark != null);

        try testing.expectEqual(rt.serve_install != null, rt.serve_uninstall != null);
        try testing.expectEqual(rt.serve_enter_vision != null, rt.serve_leave_vision != null);
        try testing.expectEqual(rt.moe_router_logits != null, rt.moe_bias_routing != null);
        try testing.expectEqual(rt.macro_prefill_chunk_max != null, rt.forward_macro_prefill_ids != null);

        try testing.expectEqual(PT.CacheState != void, M.prefix_traits.live_record != null);

        const has_spec_head = ST.Head != void;
        try testing.expectEqual(has_spec_head, M.spec_traits.head_kind != null);
        try testing.expectEqual(has_spec_head, M.spec_traits.head_of != null);

        const has_spec_cache = ST.Cache != void;
        try testing.expectEqual(has_spec_cache, M.spec_traits.make_cache != null);
        try testing.expectEqual(has_spec_cache, M.spec_traits.forward != null);
        try testing.expectEqual(has_spec_cache, M.spec_traits.append_history != null);
        try testing.expectEqual(has_spec_cache, M.spec_traits.draft_select != null);

        try testing.expectEqual(M.spec_traits.batches_head_rows, M.spec_traits.forward_batched_step != null);
        try testing.expectEqual(M.spec_traits.batches_head_rows, M.spec_traits.draft_select_batched != null);
    }
}

test "every enabled arch's own tests are part of the build" {
    inline for (tags) |t| _ = Mod(t);
}

test "an empty arch list builds every arch, a named one only itself" {
    const testing = std.testing;
    try testing.expect(registry.selected(&.{}, "glm5"));
    try testing.expect(registry.selected(&.{ "qwen4", "glm5" }, "glm5"));
    try testing.expect(!registry.selected(&.{ "qwen4", "glm5" }, "dsv41"));
}

test "a model type resolves to the arch that claims it" {
    const testing = std.testing;
    inline for (.{ .{ "qwen4_exp", "qwen4" }, .{ "mimo_v2", "mimo2" }, .{ "glm5_next", "glm5" }, .{ "deepseek_v41", "dsv41" }, .{ "hy_v4_flash", "hy4flash" }, .{ "step5_vl", "step5" } }) |c| {
        if (comptime registry.selected(opts.archs, c[1])) try testing.expectEqualStrings(c[1], @tagName(registry.ofModelType(c[0]).?));
    }
    try testing.expectEqual(@as(?Tag, null), registry.ofModelType("mistral"));
    try testing.expectEqual(@as(?Tag, null), registry.ofModelType(""));
}

test "every enabled arch declares the operations the dispatch files call" {
    inline for (tags) |t| {
        inline for (.{ "model_types", "Config", "Model", "packs", "flags", "sched", "chat", "init", "deinit", "resetCache", "warmup", "forward", "lmHeadForDraft", "ownsModuleDecodeState", "expertStream" }) |decl| {
            if (!@hasDecl(Mod(t), decl)) @compileError(@tagName(t) ++ "/arch.zig lacks " ++ decl);
        }
    }
    comptime var defaults = 0;
    inline for (tags) |t| {
        if (@hasDecl(Mod(t), "default_arch")) defaults += 1;
    }
    try std.testing.expect(defaults <= 1);
}

test "an arch's registry line names its chat face's model types" {
    inline for (tags) |t| {
        const line = registry.lineModelTypes(t);
        try std.testing.expectEqual(Mod(t).chat.model_types.len, line.len);
        for (Mod(t).chat.model_types, line) |a, b| try std.testing.expectEqualStrings(a, b);
    }
}

test "an arch's chat face is the one its arch.zig re-exports" {
    inline for (tags) |t| try std.testing.expect(Mod(t).chat == registry.Chat(t));
}

test "served model types list each enabled arch's types once" {
    const testing = std.testing;
    var n: usize = 0;
    inline for (tags) |t| n += Mod(t).model_types.len;
    try testing.expectEqual(n, registry.served_model_types.len);
    for (registry.served_model_types, 0..) |t, i| {
        for (registry.served_model_types[i + 1 ..]) |u| try testing.expect(!std.mem.eql(u8, t, u));
    }
}
