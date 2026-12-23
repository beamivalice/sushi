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
    inline for (tags) |t| {
        const M = Mod(t);
        const bt: traits.BillingTraits = M.billing_traits;
        const kt: traits.KernelTraits = M.kernel_traits;
        const rt: traits.RuntimeTraits = M.runtime_traits;
        const sr: traits.SpecRoundTraits = M.spec_round_traits;
        _ = .{ kt, sr };
        const PT = @TypeOf(M.prefix_traits);
        try testing.expect(PT == traits.PrefixTraits(PT.State, PT.CacheState));
        const ST = @TypeOf(M.spec_traits);
        try testing.expect(ST == traits.SpecTraits(ST.Head, ST.Cache));

        // Cross-trait coupling invariants: prevent partial hook wiring from degrading into silent no-ops or leaks.
        try testing.expectEqual(bt.supports_adaptive, rt.adaptive_enabled != null);
        try testing.expectEqual(bt.supports_adaptive, rt.adaptive_attach_profiles != null);
        try testing.expectEqual(bt.supports_adaptive, rt.adaptive_rebind != null);
        try testing.expectEqual(bt.supports_adaptive, rt.adaptive_follow != null);
        try testing.expectEqual(bt.supports_adaptive, rt.adaptive_stamp_identity != null);
        try testing.expectEqual(bt.supports_adaptive, rt.adaptive_capture != null);
        try testing.expectEqual(bt.supports_adaptive, rt.adaptive_park_all != null);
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
    try testing.expect(registry.selected(&.{}, "step5"));
    try testing.expect(registry.selected(&.{ "qwen4", "step5" }, "step5"));
    try testing.expect(!registry.selected(&.{ "qwen4", "step5" }, "dsv41"));
}

test "a model type resolves to the arch that claims it" {
    const testing = std.testing;
    inline for (.{ .{ "qwen4_exp", "qwen4" }, .{ "deepseek_v41", "dsv41" }, .{ "step5_vl", "step5" } }) |c| {
        if (comptime registry.selected(opts.archs, c[1])) try testing.expectEqualStrings(c[1], @tagName(registry.ofModelType(c[0]).?));
    }
    try testing.expectEqual(@as(?Tag, null), registry.ofModelType("mistral"));
    try testing.expectEqual(@as(?Tag, null), registry.ofModelType("unknown_arch"));
    try testing.expectEqual(@as(?Tag, null), registry.ofModelType(""));
}

test "every enabled arch declares the operations the dispatch files call" {
    inline for (tags) |t| {
        inline for (.{ "model_types", "Config", "Model", "packs", "flags", "sched", "init", "deinit", "resetCache", "warmup", "forward", "lmHeadForDraft", "ownsModuleDecodeState", "expertStream" }) |decl| {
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
        const chat_types = registry.Chat(t).model_types;
        try std.testing.expectEqual(chat_types.len, line.len);
        for (chat_types, line) |a, b| try std.testing.expectEqualStrings(a, b);
    }
}

test "an arch's chat face matches its arch.zig model types" {
    inline for (tags) |t| {
        try std.testing.expectEqual(Mod(t).model_types.len, registry.Chat(t).model_types.len);
        for (Mod(t).model_types, registry.Chat(t).model_types) |a, b| try std.testing.expectEqualStrings(a, b);
    }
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

const known_sched_hooks = [_][]const u8{
    "facts",              "batches",              "rowCap",                          "row_cap_override",          "max_concurrent_slots", "modelBatches",     "padsBatch",                "batchArm",
    "readyToBatch",       "coolerRows",           "sampleJoinedRows",                "observeBatchedTick",        "batchedForward",       "rowsForward",      "plannerObservesPlainRows", "tickClass",
    "mtpGroupable",       "initRequest",          "checkKvQuant",                    "coldLoadBill",              "modelStateBytes",      "parkedStateBytes", "releaseParked",            "commitsAtCull",
    "prepareCommit",      "publishLive",          "commitOwn",                       "cancelledNeedsCheckpoints", "handoffHistory",       "mtpHeadCommit",    "restoreTarget",            "restoreEnd",
    "writeThrough",       "thoughtGrid",          "armThoughtPoint",                 "armDecodeEndPoint",       "takeDecodeEndPoint",   "afterSpecBlock",   "endRequest",               "resetForRetry",    "flushResident",            "logCheckpointsKept",
    "prepare_commit_label", "cancelled_entry_label", "rows_company_min",             "joined_rows_min",           "parkState",            "parkedBesideLive", "restorePause",             "restoreResume",
    "allowsHostedNarrow", "single_request_streamed_one_row", "packedPrefillEligible", "packedMaxTokens",          "forwardPrefillRows",
};

const internal_sched_exports = [_][]const u8{
    "evalGroupVerdicts",
    "groupBudget",
    "allocateDraftWidthsWithFloor",
    "groupCostPolicy",
    "PackedLayout",
    "slotCopyEligible",
    "plainGreedyBatchEligible",
    "verifyGreedyBatchEligible",
    "costPolicyFor",
    "GroupTraits",
};

fn isKnownSchedDecl(comptime name: []const u8) bool {
    @setEvalBranchQuota(100_000);
    inline for (known_sched_hooks) |h| if (std.mem.eql(u8, h, name)) return true;
    inline for (internal_sched_exports) |h| if (std.mem.eql(u8, h, name)) return true;
    return false;
}

test "every enabled arch publishes a sched module, with only its known public declarations" {
    inline for (tags) |t| {
        const M = Mod(t).sched;
        inline for (comptime std.meta.declarations(M)) |d| {
            if (comptime !isKnownSchedDecl(d)) @compileError(@tagName(t) ++ " sched module declares " ++ d ++ ", which no dispatch function reads");
        }
    }
}

fn namesTerm(comptime field: []const u8, comptime term: []const u8) bool {
    var i: usize = 0;
    while (i + term.len <= field.len) : (i += 1) {
        const starts = i == 0 or field[i - 1] == '_';
        const ends = i + term.len == field.len or field[i + term.len] == '_';
        if (starts and ends and std.mem.eql(u8, field[i..][0..term.len], term)) return true;
    }
    return false;
}

fn stem(comptime name: []const u8) []const u8 {
    var n = name.len;
    while (n > 0 and std.ascii.isDigit(name[n - 1])) n -= 1;
    return name[0..n];
}

test "no field of Trunk, ForwardCtx or Slot names an arch" {
    comptime {
        @setEvalBranchQuota(200_000);
        const handles = .{ @import("../trunk.zig").Trunk, @import("../trunk.zig").ForwardCtx, @import("../scheduler.zig").Slot };
        var offenders: []const u8 = "";
        for (handles) |T| for (@typeInfo(T).@"struct".field_names) |field| {
            const type_name = @typeName(T);
            const qualified = type_name[if (std.mem.lastIndexOfScalar(u8, type_name, '.')) |i| i + 1 else 0..] ++ "." ++ field;
            const names_arch = for (registry.registered_names) |arch| {
                if (std.mem.indexOf(u8, field, stem(arch)) != null) break true;
            } else for (registry.registered_seam_terms) |term| {
                if (namesTerm(field, term)) break true;
            } else false;
            if (names_arch) offenders = offenders ++ " " ++ qualified;
        };
        if (offenders.len > 0) @compileError("arch-named handle fields:" ++ offenders);
    }
}

test "arch flags: uniform MTP depth cap validation across deepseek_v41, qwen4_exp, and step5_vl" {
    const testing = std.testing;
    const model = @import("../model.zig");
    const arch_flags = @import("flags.zig");
    if (comptime @hasField(Tag, "dsv41")) {
        var ds = model.ModelConfig{ .model_type = "deepseek_v41" };
        ds.setOwnConfig(Mod(.dsv41).OwnConfig{ .dspark = .{ .block = 5 } });
        try testing.expectEqualStrings("--mtp-max-depth 6 is above deepseek_v41's DSpark block of 5 drafts; use 5 or lower", arch_flags.archFlagRefusal(&ds, .{ .mtp_max_depth = 6 }).?);
        try testing.expectEqualStrings("--mtp-min-depth 7 is above deepseek_v41's DSpark block of 5 drafts; use 5 or lower", arch_flags.archFlagRefusal(&ds, .{ .mtp_min_depth = 7 }).?);
        try testing.expectEqualStrings("--mtp-max-depth 6 is above deepseek_v41's DSpark block of 5 drafts; use 5 or lower", arch_flags.archFlagRefusal(&ds, .{ .mtp_min_depth = 7, .mtp_max_depth = 6 }).?);
        try testing.expect(arch_flags.archFlagRefusal(&ds, .{ .kv_quant = true, .mtp_max_depth = 5 }) == null);
        try testing.expect(arch_flags.kvQuantRequestRefusal(&ds, @import("../kv_quant_config.zig").KVQuantConfig.symI8()) == null);
        try testing.expect(arch_flags.kvQuantRequestRefusal(&ds, @import("../kv_quant_config.zig").KVQuantConfig.affine(8)) != null);
        try testing.expect(arch_flags.kvQuantRequestRefusal(&ds, @import("../kv_quant_config.zig").KVQuantConfig.affine(4)) != null);
        try testing.expect(arch_flags.kvQuantRequestRefusal(&ds, @import("../kv_quant_config.zig").KVQuantConfig.affine(6)) != null);
        try testing.expect(arch_flags.kvQuantRequestRefusal(&ds, .dense) != null);
        try testing.expect(arch_flags.archFlagRefusal(&ds, .{ .mtp_min_depth = 5, .mtp_max_depth = 5 }) == null);

        ds.setOwnConfig(Mod(.dsv41).OwnConfig{ .dspark = .{ .block = 0 } });
        try testing.expect(arch_flags.archFlagRefusal(&ds, .{ .mtp_max_depth = 6 }) == null);
    }
    if (comptime @hasField(Tag, "qwen4")) {
        var qw = model.ModelConfig{ .model_type = "qwen4_exp" };
        try testing.expect(arch_flags.archFlagRefusal(&qw, .{ .mtp_min_depth = 8, .mtp_max_depth = 8 }) == null);
        try testing.expectEqualStrings("--mtp-max-depth 9 is above qwen4_exp's MTP head of 8 drafts; use 8 or lower", arch_flags.archFlagRefusal(&qw, .{ .mtp_max_depth = 9 }).?);
        try testing.expectEqualStrings("--mtp-min-depth 9 is above qwen4_exp's MTP head of 8 drafts; use 8 or lower", arch_flags.archFlagRefusal(&qw, .{ .mtp_min_depth = 9 }).?);
    }
    if (comptime @hasField(Tag, "step5")) {
        var s5 = model.ModelConfig{ .model_type = "step5_vl" };
        try testing.expect(arch_flags.archFlagRefusal(&s5, .{ .mtp_max_depth = 4 }) == null);
        s5.setOwnConfig(Mod(.step5).OwnConfig{ .num_nextn_predict_layers = 3 });
        try testing.expectEqualStrings("--mtp-max-depth 4 is above step5_vl's MTP head of 3 drafts; use 3 or lower", arch_flags.archFlagRefusal(&s5, .{ .mtp_max_depth = 4 }).?);
        try testing.expectEqualStrings("--mtp-min-depth 4 is above step5_vl's MTP head of 3 drafts; use 3 or lower", arch_flags.archFlagRefusal(&s5, .{ .mtp_min_depth = 4 }).?);
        try testing.expect(arch_flags.archFlagRefusal(&s5, .{ .mtp_min_depth = 1, .mtp_max_depth = 3 }) == null);
        s5.setOwnConfig(Mod(.step5).OwnConfig{ .num_nextn_predict_layers = 5 });
        try testing.expectEqualStrings("--mtp-max-depth 4 is above step5_vl's verify window of 3 drafts; use 3 or lower", arch_flags.archFlagRefusal(&s5, .{ .mtp_max_depth = 4 }).?);
    }
}
