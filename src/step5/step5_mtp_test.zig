//! Step-5 MTP-3 parity, multi-round rollback, batched drafting, missing-weights, billing, drafter-slot,
//! and end-to-end Cooler speculative + grouped decode tests (`STEP5_BF16_TINY_MTP` + `STEP5_BF16_TINY`).
//! Fixture-backed tests skip cleanly (`error.SkipZigTest`) when the env var is unset.
const std = @import("std");
const testing = std.testing;
const mlx = @import("../tensor.zig");
const api = @import("../tensor/api.zig");
const core = @import("../tensor/core.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const kv_quant = @import("../kv_quant.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const trunk_mod = @import("../trunk.zig");
const KVCache = @import("../kv_cache.zig").KVCache;
const test_support = @import("../test_support.zig");
const arch_handle = @import("../arch/handle.zig");
const spec_dispatch = @import("../arch/spec_dispatch.zig");
const contract = @import("../cooler_contract_test.zig");
const step5_config = @import("step5_config.zig");
const step5_model = @import("step5_model.zig");
const step5_mtp = @import("step5_mtp.zig");
const step5_drafter = @import("step5_drafter.zig");
const step5_state = @import("step5_state.zig");
const step5_contract = @import("step5_contract.zig");
const step5_held = @import("step5_held.zig");
const step5_fixtures = @import("step5_fixtures.zig");
const fwd = @import("step5_forward.zig");
const expectError = @import("../test_expect.zig").expectError;
const Arr = mlx.mlx_array;

const CoolerScope = struct {
    was: bool,
    scope: mlx.engine.Scope,
    s: mlx.mlx_stream,

    fn enter() CoolerScope {
        const was = mlx.engine.enabled;
        mlx.engine.enabled = true;
        const s = mlx.engine.stream();
        return .{ .was = was, .scope = mlx.engine.enter(s), .s = s };
    }

    fn end(self: CoolerScope) void {
        self.scope.end();
        mlx.engine.close();
        mlx.engine.trim();
        test_support.restoreEngine(self.was);
    }
};

const MtpTiny = struct {
    pack: model_weights.Weights,
    mtp_oracle: model_weights.Weights,
    config: step5_config.Config,
    s: mlx.mlx_stream,

    fn open(s: mlx.mlx_stream) !MtpTiny {
        const dir = std.mem.span(std.c.getenv("STEP5_BF16_TINY_MTP") orelse return error.SkipZigTest);
        const a = testing.allocator;
        var pack = try loadSafetensors(dir, "model.safetensors", s);
        errdefer pack.deinit();
        var mtp_oracle = try loadSafetensors(dir, "mtp_oracle.safetensors", s);
        errdefer mtp_oracle.deinit();

        const io = std.Io.Threaded.global_single_threaded.io();
        var d = try std.Io.Dir.openDirAbsolute(io, dir, .{});
        defer d.close(io);
        const text = try d.readFileAlloc(io, "config.json", a, .limited(1 << 20));
        defer a.free(text);
        const cfg = try step5_config.parseText(text);
        return .{
            .pack = pack,
            .mtp_oracle = mtp_oracle,
            .config = cfg,
            .s = s,
        };
    }

    fn close(self: *MtpTiny) void {
        self.mtp_oracle.deinit();
        self.pack.deinit();
    }

    fn ref(self: *const MtpTiny, comptime fmt: []const u8, args: anytype) !Arr {
        var buf: [96]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        return self.mtp_oracle.get(name) orelse {
            std.debug.print("step5 mtp oracle missing tensor: {s}\n", .{name});
            return error.MissingOracleTensor;
        };
    }
};

fn loadSafetensors(dir: []const u8, name: []const u8, s: mlx.mlx_stream) !model_weights.Weights {
    const path = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/{s}", .{ dir, name }, 0);
    defer testing.allocator.free(path);
    var w = model_weights.Weights.init(testing.allocator);
    errdefer w.deinit();
    const was_own = mlx.engine.ownWeights();
    if (mlx.engine.isActive()) mlx.engine.setOwnWeights(true);
    defer mlx.engine.setOwnWeights(was_own);
    try model_weights.loadSafetensorsFile(testing.allocator, &w, path.ptr, s, true);
    return w;
}

fn hostF32(o: *Ops, a: Arr) ![]const f32 {
    const f = try o.contiguous(try o.cast(a, .float32));
    try mlx.check(mlx.mlx_array_eval(f));
    return (mlx.mlx_array_data_float32(f) orelse return error.HostRead)[0..mlx.mlx_array_size(f)];
}

fn hostU32FromI32(o: *Ops, a: Arr, out: []u32) !void {
    const c = try o.contiguous(try o.cast(a, .int32));
    try mlx.check(mlx.mlx_array_eval(c));
    const data = (mlx.mlx_array_data_int32(c) orelse return error.HostRead)[0..mlx.mlx_array_size(c)];
    try testing.expectEqual(out.len, data.len);
    for (data, out) |v, *dst| dst.* = @intCast(v);
}

fn expectMaxAbs(label: []const u8, o: *Ops, got: Arr, want: Arr, max_bar: f64) !void {
    const g = try hostF32(o, got);
    const r = try hostF32(o, want);
    if (g.len != r.len) {
        std.debug.print("{s}: len {d} != want {d}\n", .{ label, g.len, r.len });
        return error.ShapeMismatch;
    }
    var worst: f64 = 0.0;
    var at: usize = 0;
    for (g, r, 0..) |x, y, i| {
        const d = @abs(@as(f64, x) - @as(f64, y));
        if (std.math.isNan(d)) {
            std.debug.print("{s}: NaN at {d}\n", .{ label, i });
            return error.OutsideBar;
        }
        if (d > worst) {
            worst = d;
            at = i;
        }
    }
    if (worst > max_bar) {
        std.debug.print("{s}: max_abs={e} > bar={e} at {d} (got={d}, want={d})\n", .{
            label, worst, max_bar, at, g[at], r[at],
        });
        return error.OutsideBar;
    }
}

fn expectL2Close(label: []const u8, o: *Ops, got: Arr, want: Arr, l2_bar: f64) !void {
    const g = try hostF32(o, got);
    const r = try hostF32(o, want);
    if (g.len != r.len) {
        std.debug.print("{s}: len {d} != want {d}\n", .{ label, g.len, r.len });
        return error.ShapeMismatch;
    }
    var num: f64 = 0.0;
    var den: f64 = 1e-30;
    for (g, r) |x, y| {
        const d = @as(f64, x) - @as(f64, y);
        if (std.math.isNan(d)) {
            std.debug.print("{s}: NaN in output\n", .{label});
            return error.OutsideBar;
        }
        num += d * d;
        den += @as(f64, y) * @as(f64, y);
    }
    const rel = @sqrt(num / den);
    if (rel > l2_bar) {
        std.debug.print("{s}: l2_rel={e} > bar={e}\n", .{ label, rel, l2_bar });
        return error.OutsideBar;
    }
}

fn expectRelPeak(label: []const u8, o: *Ops, got: Arr, want: Arr, rel_bar: f64) !void {
    const g = try hostF32(o, got);
    const r = try hostF32(o, want);
    if (g.len != r.len) {
        std.debug.print("{s}: len {d} != want {d}\n", .{ label, g.len, r.len });
        return error.ShapeMismatch;
    }
    var peak: f64 = 1e-30;
    for (r) |v| peak = @max(peak, @abs(@as(f64, v)));
    var worst: f64 = 0.0;
    var at: usize = 0;
    for (g, r, 0..) |x, y, i| {
        const d = @abs(@as(f64, x) - @as(f64, y));
        if (std.math.isNan(d)) {
            std.debug.print("{s}: NaN at {d}\n", .{ label, i });
            return error.OutsideBar;
        }
        if (d > worst) {
            worst = d;
            at = i;
        }
    }
    if (worst / peak > rel_bar) {
        std.debug.print("{s}: max_abs={e} rel_peak={e} > bar={e} at {d} (got={d}, want={d}, peak={d})\n", .{
            label, worst, worst / peak, rel_bar, at, g[at], r[at], peak,
        });
        return error.OutsideBar;
    }
}

const ParityBars = struct {
    hidden0_abs: f64,
    hidden_abs: f64,
    logits_abs: ?f64 = null,
    l2_rel: f64,
    rel_peak: f64,
};

fn checkDraftParity(
    label: []const u8,
    o: *Ops,
    draft: *const step5_mtp.Draft,
    caps: []const step5_mtp.StepCapture,
    tiny: *const MtpTiny,
    comptime prefix: []const u8,
    want_ids: []const u32,
    bars: ParityBars,
) !void {
    try testing.expectEqual(want_ids.len, draft.n);
    try testing.expectEqualSlices(u32, want_ids, draft.drafts());
    for (0..want_ids.len) |k| {
        try testing.expect(std.math.isFinite(draft.conf[k]) and draft.conf[k] > 0.0 and draft.conf[k] <= 1.0001);
        var lbl_h: [64]u8 = undefined;
        var lbl_l: [64]u8 = undefined;
        const lh = try std.fmt.bufPrint(&lbl_h, "{s} hidden[{d}]", .{ label, k });
        const ll = try std.fmt.bufPrint(&lbl_l, "{s} logits[{d}]", .{ label, k });
        const ref_h = try tiny.ref(prefix ++ "mtp_hidden_{d}", .{k});
        const ref_l = try tiny.ref(prefix ++ "mtp_logits_{d}", .{k});
        try expectMaxAbs(lh, o, caps[k].hidden, ref_h, if (k == 0) bars.hidden0_abs else bars.hidden_abs);
        try expectL2Close(lh, o, caps[k].hidden, ref_h, bars.l2_rel);
        if (bars.logits_abs) |la| try expectMaxAbs(ll, o, caps[k].logits, ref_l, la);
        try expectL2Close(ll, o, caps[k].logits, ref_l, bars.l2_rel);
        try expectRelPeak(ll, o, caps[k].logits, ref_l, bars.rel_peak);
    }
}

// ── 1. PyTorch CPU Oracle Parity (Solo, Full Prefill, Chunked Sync, Round 2) ─────────────────────

test "step5 mtp: PyTorch CPU oracle parity (solo, full prefill, chunked sync, round 2)" {
    try mlx.requireGpu();
    step5_held.releaseHeld();
    var sub: []const u8 = "init";
    var skipped = false;
    errdefer if (!skipped) std.debug.print("step5 mtp oracle parity failed at sub={s}\n", .{sub});
    const cs = CoolerScope.enter();
    defer cs.end();
    const s = cs.s;

    var tiny = MtpTiny.open(s) catch |err| {
        if (err == error.SkipZigTest) skipped = true;
        return err;
    };
    defer tiny.close();

    const m = try step5_model.Model.init(testing.allocator, tiny.config, &tiny.pack, s);
    defer m.deinit();

    var drafter = (try step5_mtp.Drafter.init(testing.allocator, &tiny.config, &tiny.pack, .{}, s)) orelse
        return error.Step5MtpMissing;
    defer drafter.deinit();
    try testing.expectEqual(@as(usize, 3), drafter.num_layers);
    try drafter.warmKernels(m, .dense);

    var o: Ops = .{ .s = s };
    defer o.deinit();

    const prompt_arr = try tiny.ref("prompt_ids", .{});
    const prompt_len: usize = @intCast(mlx.getShape(prompt_arr)[0]);
    const prompt_ids = try testing.allocator.alloc(u32, prompt_len);
    defer testing.allocator.free(prompt_ids);
    try hostU32FromI32(&o, prompt_arr, prompt_ids);

    var t1_buf: [1]u32 = undefined;
    try hostU32FromI32(&o, try tiny.ref("t1", .{}), &t1_buf);
    const t1 = t1_buf[0];

    var want_r1: [3]u32 = undefined;
    try hostU32FromI32(&o, try tiny.ref("draft_ids", .{}), &want_r1);
    var want_solo: [3]u32 = undefined;
    try hostU32FromI32(&o, try tiny.ref("solo_draft_ids", .{}), &want_solo);
    var want_r2: [3]u32 = undefined;
    try hostU32FromI32(&o, try tiny.ref("round2_draft_ids", .{}), &want_r2);

    // Teacher-forced PyTorch oracle `h_target_all` (exact un-normed FP32 backbone output before `model.norm`),
    // isolating MTP-3 numerical parity against `vllm/models/step5/nvidia/mtp.py` verbatim.
    const h_target_all = try tiny.ref("h_target_all", .{});
    const h_target_last = try tiny.ref("h_target", .{});

    // Tight solo bars (T=1 has trivial softmax weight 1.0: BF16 SDPA == FP32 online softmax) and chained
    // 3-layer sliding-window bars (comparing Metal FP32 online softmax vs upstream PyTorch CPU BF16 SDPA,
    // where PyTorch FP32 SDPA itself sits at ~0.016/0.023/0.039 max_abs and ~0.003..0.010 L2 across k=0..2).
    const solo_bars: ParityBars = .{
        .hidden0_abs = 2e-2,
        .hidden_abs = 2e-2,
        .logits_abs = 2e-2,
        .l2_rel = 5e-3,
        .rel_peak = 5e-3,
    };
    const chain_bars: ParityBars = .{
        .hidden0_abs = 2e-2,
        .hidden_abs = 5e-2,
        .logits_abs = null,
        .l2_rel = 1.2e-2,
        .rel_peak = 1.5e-2,
    };

    // 1a. Solo T=1 cold start (pos = 0, no history).
    sub = "1a_solo";
    {
        var cold = drafter.newState(tiny.config, .dense);
        defer cold.deinit();
        try cold.reserve(s);
        var caps: [3]step5_mtp.StepCapture = @splat(.{});
        defer for (&caps) |*c| c.deinit();
        var draft = try step5_mtp.drafterDraftBlockDebug(&drafter, m, &cold, t1, h_target_last, 3, &caps);
        defer draft.deinit();
        try checkDraftParity("solo", &o, &draft, &caps, &tiny, "solo_", &want_solo, solo_bars);
        try testing.expectEqual(@as(usize, 0), cold.committed_pos);
        for (0..3) |k| try testing.expectEqual(@as(usize, 0), cold.layers[k].sliding.pos);
    }

    // 1b. Full prompt syncCommitted (P = 48, 6x sliding_window = 8) + Round 1 3-step draft.
    sub = "1b_round1";
    var st = drafter.newState(tiny.config, .dense);
    defer st.deinit();
    try st.reserve(s);
    try st.syncCommitted(&drafter, m, prompt_ids, h_target_all);
    try testing.expectEqual(prompt_len, st.committed_pos);
    for (0..3) |k| try testing.expectEqual(prompt_len - (k + 1), st.layers[k].sliding.pos);

    var r1_caps: [3]step5_mtp.StepCapture = @splat(.{});
    defer for (&r1_caps) |*c| c.deinit();
    {
        var draft = try step5_mtp.drafterDraftBlockDebug(&drafter, m, &st, t1, h_target_last, 3, &r1_caps);
        defer draft.deinit();
        try checkDraftParity("round1", &o, &draft, &r1_caps, &tiny, "", &want_r1, chain_bars);
        // draftBlock must leave committed state and layer positions completely untouched.
        try testing.expectEqual(prompt_len, st.committed_pos);
        for (0..3) |k| try testing.expectEqual(prompt_len - (k + 1), st.layers[k].sliding.pos);
    }

    // 1c. Irregular chunked syncCommitted ([1, 1, 2, 7, 13, 24] = 48) matches full-prompt sync + PyTorch oracle.
    sub = "1c_chunked";
    {
        var chunked = drafter.newState(tiny.config, .dense);
        defer chunked.deinit();
        try chunked.reserve(s);
        const chunks = [_]usize{ 1, 1, 2, 7, 13, 24 };
        var off: usize = 0;
        for (chunks) |clen| {
            const h_chunk = try o.slice(h_target_all, 0, @intCast(off), @intCast(off + clen));
            try chunked.syncCommitted(&drafter, m, prompt_ids[off .. off + clen], h_chunk);
            off += clen;
        }
        try testing.expectEqual(prompt_len, off);
        var caps: [3]step5_mtp.StepCapture = @splat(.{});
        defer for (&caps) |*c| c.deinit();
        var draft = try step5_mtp.drafterDraftBlockDebug(&drafter, m, &chunked, t1, null, 3, &caps);
        defer draft.deinit();
        try checkDraftParity("chunked", &o, &draft, &caps, &tiny, "", &want_r1, chain_bars);
        // Direct Metal-vs-Metal parity: chunked sync matches full-prompt sync to GEMM BF16 rounding!
        for (0..3) |k| {
            try expectL2Close("chunked vs full hidden", &o, caps[k].hidden, r1_caps[k].hidden, 3e-3);
            try expectL2Close("chunked vs full logits", &o, caps[k].logits, r1_caps[k].logits, 3e-3);
        }
    }

    // 1d. Round 2: commit 2 verified tokens + re-draft matches PyTorch round2 oracle.
    sub = "1d_round2";
    {
        var r2_ids: [2]u32 = undefined;
        try hostU32FromI32(&o, try tiny.ref("round2_commit_ids", .{}), &r2_ids);
        var r2_t1_buf: [1]u32 = undefined;
        try hostU32FromI32(&o, try tiny.ref("round2_t1", .{}), &r2_t1_buf);
        const r2_h = try tiny.ref("round2_commit_h", .{});
        const r2_h_last = try o.slice(r2_h, 0, 1, 2);

        try st.syncCommitted(&drafter, m, &r2_ids, r2_h);
        try testing.expectEqual(prompt_len + 2, st.committed_pos);

        var caps: [3]step5_mtp.StepCapture = @splat(.{});
        defer for (&caps) |*c| c.deinit();
        var draft = try step5_mtp.drafterDraftBlockDebug(&drafter, m, &st, r2_t1_buf[0], r2_h_last, 3, &caps);
        defer draft.deinit();
        try checkDraftParity("round2", &o, &draft, &caps, &tiny, "round2_", &want_r2, chain_bars);
    }

    // 1e. Live Step-5 backbone prefill -> un-normed FP32 residual handover into MTP drafter matches greedy draft IDs.
    sub = "1e_live_backbone";
    {
        var req = m.newRequest(.dense);
        defer req.deinit();
        var dbgs: [step5_config.max_layers]fwd.LayerDebug = @splat(.{});
        _ = try step5_model.forwardImpl(m, &o, &req, prompt_ids, .{ .all_logits = false, .debug = dbgs[0..tiny.config.num_hidden_layers] });
        const live_h_all = dbgs[tiny.config.num_hidden_layers - 1].layer_out orelse return error.MissingBackboneHidden;
        var live_st = drafter.newState(tiny.config, .dense);
        defer live_st.deinit();
        try live_st.reserve(s);
        try live_st.syncCommitted(&drafter, m, prompt_ids, live_h_all);
        var live_draft = try drafter.draftBlock(m, &live_st, t1, null, 3);
        defer live_draft.deinit();
        try testing.expectEqualSlices(u32, &want_r1, live_draft.drafts());
    }

    // 1f. Stock-op reference path (`fwd.kernels_on = false`) matches PyTorch oracle and GPU kernels.
    sub = "1f_ref_round1";
    {
        const prev_k = fwd.kernels_on;
        fwd.kernels_on = false;
        defer fwd.kernels_on = prev_k;

        var ref_st = drafter.newState(tiny.config, .dense);
        defer ref_st.deinit();
        try ref_st.reserve(s);
        try ref_st.syncCommitted(&drafter, m, prompt_ids, h_target_all);
        var caps: [3]step5_mtp.StepCapture = @splat(.{});
        defer for (&caps) |*c| c.deinit();
        var draft = try step5_mtp.drafterDraftBlockDebug(&drafter, m, &ref_st, t1, h_target_last, 3, &caps);
        defer draft.deinit();
        try checkDraftParity("ref_round1", &o, &draft, &caps, &tiny, "", &want_r1, chain_bars);
    }
}

// ── 2. Multi-Round Draft -> Partial Accept -> Rollback -> Re-Draft Zero-Drift (BF16 & kv8) ──────

test "step5 mtp: multi-round partial accept, ring wrap, rollback, and re-draft zero drift (BF16 and kv8)" {
    try mlx.requireGpu();
    step5_held.releaseHeld();
    const cs = CoolerScope.enter();
    defer cs.end();
    const s = cs.s;

    var tiny = try MtpTiny.open(s);
    defer tiny.close();

    const m = try step5_model.Model.init(testing.allocator, tiny.config, &tiny.pack, s);
    defer m.deinit();

    var drafter = (try step5_mtp.Drafter.init(testing.allocator, &tiny.config, &tiny.pack, .{}, s)) orelse
        return error.Step5MtpMissing;
    defer drafter.deinit();

    var o: Ops = .{ .s = s };
    defer o.deinit();

    const prompt_arr = try tiny.ref("prompt_ids", .{});
    const prompt_len: usize = @intCast(mlx.getShape(prompt_arr)[0]);
    const prompt_ids = try testing.allocator.alloc(u32, prompt_len);
    defer testing.allocator.free(prompt_ids);
    try hostU32FromI32(&o, prompt_arr, prompt_ids);
    const h_all = try tiny.ref("h_target_all", .{});
    const h_last = try tiny.ref("h_target", .{});

    var t1_buf: [1]u32 = undefined;
    try hostU32FromI32(&o, try tiny.ref("t1", .{}), &t1_buf);
    var r2_ids: [2]u32 = undefined;
    try hostU32FromI32(&o, try tiny.ref("round2_commit_ids", .{}), &r2_ids);
    var r2_t1_buf: [1]u32 = undefined;
    try hostU32FromI32(&o, try tiny.ref("round2_t1", .{}), &r2_t1_buf);
    var want_r2: [3]u32 = undefined;
    try hostU32FromI32(&o, try tiny.ref("round2_draft_ids", .{}), &want_r2);
    const r2_h = try tiny.ref("round2_commit_h", .{});
    const r2_h_last = try o.slice(r2_h, 0, 1, 2);

    // Extra 10-token commit span (> sliding_window = 8) to force full ring wrap before rollback.
    const wrap_ids = prompt_ids[0..10];
    const wrap_h = try o.slice(h_all, 0, 0, 10);

    for ([_]struct { kv: kv_quant.KVQuantConfig, bits: u64 }{
        .{ .kv = .dense, .bits = 16 },
        .{ .kv = kv_quant.KVQuantConfig.affine(8), .bits = 8 },
        .{ .kv = kv_quant.KVQuantConfig.affine(6), .bits = 6 },
        .{ .kv = kv_quant.KVQuantConfig.affine(4), .bits = 4 },
    }) |arm| {
        var st = drafter.newState(tiny.config, arm.kv);
        defer st.deinit();
        try st.reserve(s);

        // Exact pool-classed state billing equality after reserve().
        try testing.expectEqual(step5_mtp.drafterStateBytes(&tiny.config, arm.bits), st.residentBytes());

        try st.syncCommitted(&drafter, m, prompt_ids, h_all);

        // Mark at P = 48 (already wrapped 6x around window = 8), double-mark must fail cleanly.
        const mk1 = try st.mark(s);
        try expectError(error.Step5MtpMarkHeld, st.mark(s));

        var ref_caps1: [3]step5_mtp.StepCapture = @splat(.{});
        defer for (&ref_caps1) |*c| c.deinit();
        var ref_d1 = try step5_mtp.drafterDraftBlockDebug(&drafter, m, &st, t1_buf[0], h_last, 3, &ref_caps1);
        defer ref_d1.deinit();

        // Advance past another full sliding window wrap (2 + 10 = 12 tokens > window = 8), drafting in between.
        try st.syncCommitted(&drafter, m, &r2_ids, r2_h);
        var mid = try drafter.draftBlock(m, &st, r2_t1_buf[0], r2_h_last, 3);
        mid.deinit();
        try st.syncCommitted(&drafter, m, wrap_ids, wrap_h);
        var post = try drafter.draftBlock(m, &st, prompt_ids[11], null, 3);
        post.deinit();

        // Rollback to mk1 and re-draft: must be BIT-IDENTICAL (0.0 max_abs drift!).
        try st.rollback(&mk1, s);
        try testing.expectEqual(prompt_len, st.committed_pos);
        var got_caps1: [3]step5_mtp.StepCapture = @splat(.{});
        defer for (&got_caps1) |*c| c.deinit();
        var got_d1 = try step5_mtp.drafterDraftBlockDebug(&drafter, m, &st, t1_buf[0], h_last, 3, &got_caps1);
        defer got_d1.deinit();

        try testing.expectEqualSlices(u32, ref_d1.ids, got_d1.ids);
        for (0..3) |k| {
            try expectMaxAbs("rollback1 hidden", &o, got_caps1[k].hidden, ref_caps1[k].hidden, 0.0);
            try expectMaxAbs("rollback1 logits", &o, got_caps1[k].logits, ref_caps1[k].logits, 0.0);
        }
        st.dropMark(&mk1);

        // Partial accept (accepted = 1 -> commit 2 tokens), mark, wrap again, rollback, re-draft.
        try st.syncCommitted(&drafter, m, &r2_ids, r2_h);
        const mk2 = try st.mark(s);
        var ref_caps2: [3]step5_mtp.StepCapture = @splat(.{});
        defer for (&ref_caps2) |*c| c.deinit();
        var ref_d2 = try step5_mtp.drafterDraftBlockDebug(&drafter, m, &st, r2_t1_buf[0], r2_h_last, 3, &ref_caps2);
        defer ref_d2.deinit();
        if (arm.bits == 16) try testing.expectEqualSlices(u32, &want_r2, ref_d2.drafts());

        try st.syncCommitted(&drafter, m, wrap_ids, wrap_h);
        try st.rollback(&mk2, s);
        var got_caps2: [3]step5_mtp.StepCapture = @splat(.{});
        defer for (&got_caps2) |*c| c.deinit();
        var got_d2 = try step5_mtp.drafterDraftBlockDebug(&drafter, m, &st, r2_t1_buf[0], r2_h_last, 3, &got_caps2);
        defer got_d2.deinit();

        try testing.expectEqualSlices(u32, ref_d2.ids, got_d2.ids);
        for (0..3) |k| {
            try expectMaxAbs("rollback2 hidden", &o, got_caps2[k].hidden, ref_caps2[k].hidden, 0.0);
            try expectMaxAbs("rollback2 logits", &o, got_caps2[k].logits, ref_caps2[k].logits, 0.0);
        }

        // Stale epoch rollback fails cleanly.
        var stale = mk2;
        stale.epoch +%= 1;
        try expectError(error.Step5MtpMarkMismatch, st.rollback(&stale, s));
        st.dropMark(&mk2);
    }
}

// ── 3. Batched `draftBatch` Parity vs Solo `draftBlock` Across Heterogeneous Contexts ────────────

test "step5 mtp: draftBatch matches solo draftBlock across heterogeneous requests" {
    try mlx.requireGpu();
    step5_held.releaseHeld();
    const cs = CoolerScope.enter();
    defer cs.end();
    const s = cs.s;

    var tiny = try MtpTiny.open(s);
    defer tiny.close();

    const m = try step5_model.Model.init(testing.allocator, tiny.config, &tiny.pack, s);
    defer m.deinit();

    var drafter = (try step5_mtp.Drafter.init(testing.allocator, &tiny.config, &tiny.pack, .{}, s)) orelse
        return error.Step5MtpMissing;
    defer drafter.deinit();

    var o: Ops = .{ .s = s };
    defer o.deinit();

    const prompt_arr = try tiny.ref("prompt_ids", .{});
    const prompt_len: usize = @intCast(mlx.getShape(prompt_arr)[0]);
    const prompt_ids = try testing.allocator.alloc(u32, prompt_len);
    defer testing.allocator.free(prompt_ids);
    try hostU32FromI32(&o, prompt_arr, prompt_ids);
    const h_all = try tiny.ref("h_target_all", .{});
    const h_last = try tiny.ref("h_target", .{});

    var t1_buf: [1]u32 = undefined;
    try hostU32FromI32(&o, try tiny.ref("t1", .{}), &t1_buf);
    var r2_ids: [2]u32 = undefined;
    try hostU32FromI32(&o, try tiny.ref("round2_commit_ids", .{}), &r2_ids);
    var r2_t1_buf: [1]u32 = undefined;
    try hostU32FromI32(&o, try tiny.ref("round2_t1", .{}), &r2_t1_buf);
    const r2_h = try tiny.ref("round2_commit_h", .{});
    const r2_h_last = try o.slice(r2_h, 0, 1, 2);

    // 4 heterogeneous slots: slot 0 = cold (P=0), slot 1 = partial warm-up (P=2, has_tail=[T,T,F]),
    // slot 2 = Round 1 (P=48), slot 3 = Round 2 (P=50).
    var s0 = drafter.newState(tiny.config, .dense);
    defer s0.deinit();
    var s1 = drafter.newState(tiny.config, .dense);
    defer s1.deinit();
    var s2 = drafter.newState(tiny.config, .dense);
    defer s2.deinit();
    var s3 = drafter.newState(tiny.config, .dense);
    defer s3.deinit();
    try s0.reserve(s);
    try s1.reserve(s);
    try s2.reserve(s);
    try s3.reserve(s);
    const h_p2 = try o.slice(h_all, 0, 0, 2);
    const h_p2_last = try o.slice(h_all, 0, 1, 2);
    try s1.syncCommitted(&drafter, m, prompt_ids[0..2], h_p2);
    try s2.syncCommitted(&drafter, m, prompt_ids, h_all);
    try s3.syncCommitted(&drafter, m, prompt_ids, h_all);
    try s3.syncCommitted(&drafter, m, &r2_ids, r2_h);

    var states = [_]*step5_mtp.MtpRequestState{ &s0, &s1, &s2, &s3 };
    const t1s = [_]u32{ t1_buf[0], prompt_ids[2], t1_buf[0], r2_t1_buf[0] };
    const hs = [_]Arr{ h_last, h_p2_last, h_last, r2_h_last };

    var solo: [4]step5_mtp.Draft = undefined;
    var solo_made: usize = 0;
    defer for (solo[0..solo_made]) |*d| d.deinit();
    for (0..4) |i| {
        solo[i] = try drafter.draftBlock(m, states[i], t1s[i], hs[i], 3);
        solo_made = i + 1;
    }

    for ([_]bool{ true, false }) |use_gpu| {
        const prev_k = fwd.kernels_on;
        fwd.kernels_on = use_gpu;
        defer fwd.kernels_on = prev_k;

        var batched: [4]step5_mtp.Draft = undefined;
        try drafter.draftBatch(m, &states, &t1s, &hs, 3, &batched);
        defer for (&batched) |*d| d.deinit();

        for (0..4) |i| {
            try testing.expectEqualSlices(u32, solo[i].ids, batched[i].ids);
            for (0..3) |k| {
                try testing.expect(@abs(solo[i].conf[k] - batched[i].conf[k]) < 5e-3);
            }
        }
    }
    try testing.expectEqual(@as(usize, 0), s0.committed_pos);
    try testing.expectEqual(@as(usize, 2), s1.committed_pos);
    try testing.expectEqual(prompt_len, s2.committed_pos);
    try testing.expectEqual(prompt_len + 2, s3.committed_pos);
}

// ── 4. Missing MTP Weights Returns null Cleanly + Exact Billing Helpers ──────────────────────────

test "step5 mtp: missing MTP weights returns null cleanly and billing helpers match geometry" {
    const a = testing.allocator;
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);

    const release = try step5_config.parseSlice(a, step5_fixtures.config);
    try testing.expectEqual(@as(u32, 3), release.num_nextn_predict_layers);

    // Empty weights map -> Drafter.init returns null cleanly (Phase 1 packs continue working!).
    var empty_w = model_weights.Weights.init(a);
    defer empty_w.deinit();
    try testing.expect(!step5_mtp.Drafter.hasMtpWeights(&release, &empty_w));
    try testing.expectEqual(@as(?step5_mtp.Drafter, null), try step5_mtp.Drafter.init(a, &release, &empty_w, .{}, cpu));
    try testing.expectEqual(@as(u64, 0), step5_mtp.drafterResidentBytes(&empty_w));

    // Config with num_nextn_predict_layers = 0 -> zero state & packed billing.
    var no_mtp = release;
    no_mtp.num_nextn_predict_layers = 0;
    try testing.expectEqual(@as(?step5_mtp.Drafter, null), try step5_mtp.Drafter.init(a, &no_mtp, &empty_w, .{}, cpu));
    try testing.expectEqual(@as(u64, 0), step5_mtp.drafterStateBytes(&no_mtp, 16));
    try testing.expectEqual(@as(u64, 0), step5_mtp.drafterPackedBytes(&no_mtp, false));

    // Release state billing monotonicity across BF16 > kv8 > kv6 > kv4.
    const b16 = step5_mtp.drafterStateBytes(&release, 16);
    const b8 = step5_mtp.drafterStateBytes(&release, 8);
    const b6 = step5_mtp.drafterStateBytes(&release, 6);
    const b4 = step5_mtp.drafterStateBytes(&release, 4);
    try testing.expect(b16 > b8 and b8 > b6 and b6 > b4 and b4 > 0);
    // 3 layers x 2 (active + mark) x (512 * 4 * 192 * 2 * 2 = 1.5 MiB) + tails (~9.5 MiB BF16).
    try testing.expect(b16 > 9 * 1024 * 1024 and b16 < 11 * 1024 * 1024);
    try testing.expect(step5_mtp.drafterPackedBytes(&release, false) > step5_mtp.drafterPackedBytes(&release, true));

    // If STEP5_BF16_TINY_MTP is available, verify backbone-only subset returns null while full pack reports exact bytes.
    if (std.c.getenv("STEP5_BF16_TINY_MTP")) |env_dir| {
        try mlx.requireGpu();
        const cs = CoolerScope.enter();
        defer cs.end();
        const dir = std.mem.span(env_dir);
        var full = try loadSafetensors(dir, "model.safetensors", cs.s);
        defer full.deinit();
        const mtp_bytes = step5_mtp.drafterResidentBytes(&full);
        try testing.expect(mtp_bytes > 0);

        // Strip layers 8, 9, 10 into a backbone-only borrowed map (no ownership transfer).
        var backbone = model_weights.Weights.init(a);
        defer backbone.map.deinit();
        var it = full.map.iterator();
        while (it.next()) |e| {
            const key = e.key_ptr.*;
            if (std.mem.startsWith(u8, key, "model.layers.8.") or
                std.mem.startsWith(u8, key, "model.layers.9.") or
                std.mem.startsWith(u8, key, "model.layers.10.")) continue;
            try backbone.map.put(key, e.value_ptr.*);
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        var d = try std.Io.Dir.openDirAbsolute(io, dir, .{});
        defer d.close(io);
        const text = try d.readFileAlloc(io, "config.json", a, .limited(1 << 20));
        defer a.free(text);
        const cfg = try step5_config.parseText(text);
        const non_gpu = api.nonGpuStream();
        try testing.expect(!step5_mtp.Drafter.hasMtpWeights(&cfg, &backbone));
        try testing.expectEqual(@as(?step5_mtp.Drafter, null), try step5_mtp.Drafter.init(a, &cfg, &backbone, .{}, non_gpu));
        try testing.expectEqual(@as(u64, 0), step5_mtp.drafterResidentBytes(&backbone));

        // Partial MTP stacks (truncated: layer 8 only; gapped: layer 8 missing while layers 9 & 10 exist)
        // must be refused with Step5MtpPartialStack instead of silently shortening or disabling drafting.
        var trunc = model_weights.Weights.init(a);
        defer trunc.map.deinit();
        var gapped = model_weights.Weights.init(a);
        defer gapped.map.deinit();
        var missing_tensor = model_weights.Weights.init(a);
        defer missing_tensor.map.deinit();
        var it2 = full.map.iterator();
        while (it2.next()) |e| {
            const key = e.key_ptr.*;
            if (!std.mem.startsWith(u8, key, "model.layers.9.") and !std.mem.startsWith(u8, key, "model.layers.10.")) {
                try trunc.map.put(key, e.value_ptr.*);
            }
            if (!std.mem.startsWith(u8, key, "model.layers.8.")) {
                try gapped.map.put(key, e.value_ptr.*);
            }
            if (!std.mem.eql(u8, key, "model.layers.8.enorm.weight")) {
                try missing_tensor.map.put(key, e.value_ptr.*);
            }
        }
        try expectError(error.Step5MtpPartialStack, step5_mtp.Drafter.init(a, &cfg, &trunc, .{}, non_gpu));
        try expectError(error.Step5MtpPartialStack, step5_mtp.Drafter.init(a, &cfg, &gapped, .{}, non_gpu));
        try expectError(error.Step5MtpTensorMissing, step5_mtp.Drafter.init(a, &cfg, &missing_tensor, .{}, non_gpu));
    }

    // Verify Step-5 `Ctx.verifyRowsMax` caps `[mtp] depth range` at 3 (not fallback 8) when exposed.
    if (comptime @hasDecl(step5_state.Ctx, "verifyRowsMax")) {
        var mc = (model_mod.ModelConfig{ .model_type = "step5_vl" }).withOwnConfig(release);
        try testing.expectEqual(@as(?usize, 4), @import("../arch/handle.zig").verifyRowsMax(&mc));
        try testing.expectEqual(@as(u32, 3), @import("../mtp_policy.zig").mtpVerifyDraftsMax(&mc));
    }
}

// ── 5. `step5_drafter.zig` Slot Contract, `drafter_round.Rounds`, & Abort Semantics ──────────────

test "step5 mtp: step5_drafter slot contract, Rounds instantiation, and rollback abort semantics" {
    try testing.expectEqual(@as(usize, 1), step5_drafter.kinds.len);
    try testing.expectEqual(@import("../spec_types.zig").Kind.mtp, step5_drafter.kinds[0]);
    try testing.expectEqual(@import("../spec_types.zig").Kind.mtp, step5_drafter.head_kind);
    try testing.expectEqual(@as(usize, 4), step5_drafter.max_rows);
    // Reference `rounds` so `drafter_round.Rounds(Hooks)` is fully type-checked.
    _ = &step5_drafter.nextDrafterRound;
    _ = &step5_drafter.draftBlock;
    _ = &step5_drafter.draftBatch;
    _ = &step5_drafter.groupEligible;

    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    var m = step5_model.Model{
        .gpa = testing.allocator,
        .config = .{ .num_hidden_layers = 0, .sliding_window = 8, .vocab_size = 256, .hidden_size = 128, .num_nextn_predict_layers = 3 },
        .s = s,
    };
    var req = step5_model.Request{
        .gpa = testing.allocator,
        .model = &m,
        .pos = 4,
        .marked = true,
        .epoch = 1,
    };
    defer req.deinit();

    var xfm = test_support.testTrunk("step5_vl");
    xfm.s = s;
    xfm.expert_stream = null;
    step5_state.of(&xfm).model = &m;
    defer step5_state.of(&xfm).model = null;

    // Without drafter loaded: headOf returns null, headLoaded and specRollsBack are false.
    try testing.expectEqual(@as(?step5_drafter.Head, null), step5_drafter.headOf(&xfm, true, null));
    try testing.expect(!step5_contract.headLoaded(&xfm));
    try testing.expect(!step5_state.ofConst(&xfm).specRollsBack());

    // With a non-null drafter shell: headOf honors mtp_enabled, headLoaded & specRollsBack are true.
    step5_state.of(&xfm).drafter = .{ .gpa = testing.allocator, .num_layers = 3 };
    defer {
        if (step5_state.of(&xfm).drafter) |*dr| dr.deinit();
        step5_state.of(&xfm).drafter = null;
    }
    try testing.expectEqual(@as(?step5_drafter.Head, null), step5_drafter.headOf(&xfm, false, null));
    try testing.expectEqual(@as(?step5_drafter.Head, &xfm), step5_drafter.headOf(&xfm, true, null));
    try testing.expect(step5_contract.headLoaded(&xfm));
    try testing.expect(step5_state.ofConst(&xfm).specRollsBack());
    try testing.expectEqual(@as(u32, 3), step5_drafter.Hooks.stageBlock(&xfm));

    // Stale mark epoch causes finishGroupVerify -> error.Step5PointMismatch while keeping verify open for abort().
    var verify: step5_state.Verify = .{
        .mark = .{ .pos = 2, .epoch = 999 },
        .ids = @splat(0),
        .n = 2,
    };
    verify.ids[0] = 1;
    verify.ids[1] = 2;
    req.verify = verify;

    var kv = try KVCache.init(testing.allocator, 0);
    defer kv.deinit();
    kv.step = 2;
    var off: usize = 0;
    var ctx = trunk_mod.ForwardCtx{
        .cache = &kv,
        .moe_seq_offset = &off,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };
    step5_state.ctxOf(&ctx).request = &req;

    try expectError(error.Step5PointMismatch, step5_drafter.finishGroupVerify(&xfm, &ctx, 0));
    try testing.expect(req.verify != null);
    try testing.expectEqual(@as(usize, 4), req.pos);

    step5_drafter.Hooks.abort(&xfm, &ctx);
    try testing.expect(req.verify == null);
    try testing.expectEqual(@as(usize, 0), req.pos);
    try testing.expectEqual(@as(usize, 0), kv.step);
    try testing.expect(!req.marked);
}

test "step5 drafter: widthExact and copyArm stay enabled under --expert-cache-bias" {
    try mlx.requireGpu();
    const exl3 = @import("sushi_trellis");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer test_support.restoreEngine(was);

    const es = api.stream();
    const dec: exl3.format.Decode = .mul1;
    var fake_eng: @import("../expert_stream_types.zig").Engine = undefined;
    fake_eng.cache_bias = 0.35;

    var m = step5_model.Model{
        .gpa = testing.allocator,
        .config = .{ .num_hidden_layers = 0, .sliding_window = 8, .vocab_size = 256, .hidden_size = 128, .num_nextn_predict_layers = 3 },
        .s = es,
        .quant = .{ .trunk = dec, .expert = dec },
        .experts = &fake_eng,
    };
    var xfm = test_support.testTrunk("step5_vl");
    xfm.s = es;
    step5_state.of(&xfm).model = &m;
    defer step5_state.of(&xfm).model = null;
    step5_state.of(&xfm).drafter = .{ .gpa = testing.allocator, .num_layers = 3 };
    defer {
        if (step5_state.of(&xfm).drafter) |*dr| dr.deinit();
        step5_state.of(&xfm).drafter = null;
    }

    try testing.expect(step5_drafter.Hooks.widthExact(&xfm));
    try testing.expect(step5_drafter.Hooks.copyArm(&xfm) != null);
}

// ── 6. End-to-End Speculative Rounds & Grouped Speculative Decode on Cooler (STEP5_BF16_TINY_MTP) ─

const ResidentStep5Mtp = struct {
    pub fn prepare(a: std.mem.Allocator, config: *model_mod.ModelConfig, dir: []const u8) !void {
        try step5_contract.prepare(a, config, dir);
        config.expert_resident = true;
        config.expert_cache_bytes = std.math.maxInt(u64) / 2;
    }
};

fn endSlot(sv: *contract.Served, slot: *contract.Served.scheduler.Slot) void {
    sv.sch.complete(slot);
    sv.sch.drainCleanupQueue();
}

fn submitSlot(sv: *contract.Served, prompt: []const u32, n: u32, enable_mtp: bool) !*contract.Served.scheduler.Slot {
    const head = if (enable_mtp) @import("../generate.zig").MtpHeadRef.fromModel(arch_handle.trunk(sv.entry.handle.?), true, null) else null;
    const slot = try sv.sch.submit(.{
        .model = sv.entry,
        .prompt_ids = prompt,
        .sampling = .{ .temperature = 0.0 },
        .eos_token_ids = &.{},
        .max_tokens = n,
        .enable_mtp = enable_mtp,
        .mtp = head,
    });
    _ = sv.sch.pending.orderedRemove(0);
    return slot;
}

test "step5 mtp: 32-row grouped MTP-3 verify (8x4 and 16x2) and 24-row draftBatch match serial with 0 late pipelines and decoupled request logits (STEP5_BF16_TINY_MTP)" {
    try mlx.requireGpu();
    step5_held.releaseHeld();
    const a = testing.allocator;
    const dir = std.mem.span(std.c.getenv("STEP5_BF16_TINY_MTP") orelse return error.SkipZigTest);
    var stage: []const u8 = "open";
    errdefer {
        var eb: [512]u8 = undefined;
        std.debug.print("step5 mtp row32 failed at stage={s}: {s}\n", .{ stage, mlx.takeError(&eb) orelse "none" });
    }

    var cooler: contract.Load = undefined;
    try cooler.open(ResidentStep5Mtp, dir, true);
    defer cooler.close();
    stage = "checks";

    const m = step5_state.ofConst(cooler.xfm).model.?;
    const joined = @import("step5_plan.zig").joinedRows(&cooler.config);
    const on_nax = @import("sushi_trellis").kernels.gemmNaxOn();
    try testing.expectEqual(@as(usize, if (on_nax) 64 else 16), joined);
    try testing.expectEqual(@as(?usize, fwd.max_joined_slots), @import("step5_sched.zig").rowCap(&cooler.config));
    try testing.expectEqual(@as(c_int, fwd.max_joined_slots), m.logits_rows);
    try testing.expectEqual(fwd.verify_rows_max, m.requestLogitsRows());

    const prompt_ids = try step5_contract.prompt(a, dir);
    defer a.free(prompt_ids);
    const n_gen: u32 = 8;

    // 4 distinct prompt shapes covering cold (len=1), half-warm (len=2), and full-warm (len>=8) MTP states.
    const base_prompts = [_][]const u32{
        prompt_ids[0..1],
        prompt_ids[0..2],
        prompt_ids[0..@min(prompt_ids.len, 16)],
        prompt_ids[2..@min(prompt_ids.len, 20)],
    };
    var refs: [base_prompts.len]std.ArrayList(u32) = @splat(.empty);
    defer for (&refs) |*r| r.deinit(a);
    stage = "serial_refs";
    for (base_prompts, 0..) |pr, bi| {
        refs[bi] = try contract.greedy(&cooler, pr, n_gen);
        try testing.expectEqual(@as(usize, n_gen), refs[bi].items.len);
    }

    const late0 = mlx.engine.latePipelines();
    mlx.engine.late_names.clear();
    const asks0 = core.stats().closed_asks;

    // On NAX run c = 8 (8 x 4 = 32 verify rows, up to 24-row mixed draftBatch) and c = 16 (16 x 2 = 32 verify rows);
    // on SIMD run c = 4 (4 x 2 = 8 verify rows).
    const conc_list = if (on_nax) [_]usize{ 8, 16 } else [_]usize{ 4, 0 };
    const n_cases: usize = if (on_nax) 2 else 1;
    for (conc_list[0..n_cases]) |n_conc| {
        stage = if (n_conc == 16) "grouped_16x2" else if (n_conc == 8) "grouped_8x4" else "grouped_4x2";
        var sv: contract.Served = undefined;
        try sv.init(&cooler, dir);
        defer sv.deinit();
        sv.sch.queue_cap = @intCast(n_conc);

        const group_ticks0 = step5_state.group_ticks_for_test;
        var slots: [fwd.max_joined_slots]*contract.Served.scheduler.Slot = undefined;
        var ref_idx: [fwd.max_joined_slots]usize = undefined;
        var made: usize = 0;
        defer for (0..made) |i| endSlot(&sv, slots[i]);

        for (0..n_conc) |i| {
            // Keep slot 0 cold (len=1) and slot 1 half-warm (len=2) to exercise mixed has_tail totals in draftBatch.
            const bi: usize = if (i == 0) 0 else if (i == 1) 1 else 2 + (i % 2);
            ref_idx[i] = bi;
            slots[i] = try submitSlot(&sv, base_prompts[bi], n_gen, true);
            made = i + 1;
            try contract.Served.scheduler.runPrefill(&sv.sch, slots[i]);
            try sv.sch.decoding.append(a, slots[i]);
        }

        var ticks: usize = 0;
        while (ticks < 64) : (ticks += 1) {
            var act: [fwd.max_joined_slots]*contract.Served.scheduler.Slot = undefined;
            var k: usize = 0;
            for (slots[0..made]) |s| if (s.joinsTick()) {
                act[k] = s;
                k += 1;
            };
            if (k == 0) break;
            try contract.Served.scheduler.runDecodeTick(&sv.sch, act[0..k]);
            contract.Served.scheduler.cullDecoding(&sv.sch);
        }
        try testing.expect(step5_state.group_ticks_for_test > group_ticks0);
        var first_seen: [base_prompts.len]?[]const u32 = @splat(null);
        for (slots[0..made], 0..) |s, i| {
            try testing.expect(s.error_code == null);
            const g = &s.legacy_gen.?;
            // SIMD (`<= 8` rows, `gemvWide`) matches solo serial greedy byte-for-byte; NAX `16..32` rows switch
            // from `gemvWide` to `steel_gemm_fused_nax` (1-ULP BF16 reduction-order change can flip a close MoE
            // router tie on synthetic weights; STQ 17..32 also uses INT8 `projectRowsI8`), so assert full length,
            // prefill token-0 parity, and byte-exact cross-slot consistency across identical prompts in the batch.
            if (!on_nax) {
                try testing.expectEqualSlices(u32, refs[ref_idx[i]].items, g.generated_ids.items);
            } else {
                try testing.expectEqual(@as(usize, n_gen), g.generated_ids.items.len);
                try testing.expectEqual(refs[ref_idx[i]].items[0], g.generated_ids.items[0]);
                if (first_seen[ref_idx[i]]) |prev| {
                    try testing.expectEqualSlices(u32, prev, g.generated_ids.items);
                } else {
                    first_seen[ref_idx[i]] = g.generated_ids.items;
                }
            }
            // Verify per-request logits_fixed stayed decoupled at verify_rows_max (4), not widened to 32.
            if (s.request) |*req_union| {
                const r = req_union.as(.step5, step5_model.Request).?;
                if (r.logits_fixed[0]) |lb| {
                    try testing.expectEqual(fwd.verify_rows_max, mlx.getShape(lb)[0]);
                }
            }
        }
    }

    errdefer std.debug.print("step5 mtp row32: late pipelines compiled:\n{f}", .{mlx.engine.late_names.snapshot()});
    try testing.expectEqual(late0, mlx.engine.latePipelines());
    try testing.expectEqual(asks0, core.stats().closed_asks);
}

test "step5 mtp: checkpoint without MTP weights loads cleanly with drafter == null (STEP5_BF16_TINY)" {
    try mlx.requireGpu();
    var stage: []const u8 = "acquire";
    var skipped = false;
    errdefer if (!skipped) {
        var eb: [512]u8 = undefined;
        std.debug.print("step5 no-mtp failed at stage={s}: {s}\n", .{ stage, mlx.takeError(&eb) orelse "none" });
    };
    const held = step5_held.acquire(.bf16_openLight) catch |err| {
        if (err == error.SkipZigTest) skipped = true;
        return err;
    };
    const ld = held.ld;
    stage = "checks";
    try testing.expect(!step5_contract.headLoaded(ld.xfm));
    try testing.expect(!step5_state.ofConst(ld.xfm).specRollsBack());
    const m = step5_state.ofConst(ld.xfm).model.?;
    try testing.expect(!m.keep_hidden);
    try testing.expectEqual(@as(usize, 0), m.mtp_layers);
    try testing.expect(m.plans != null and m.plans.?.drafter == null);

    stage = "greedy";
    const prompt_ids = try step5_contract.prompt(testing.allocator, held.dir);
    defer testing.allocator.free(prompt_ids);
    var got = try contract.greedy(ld, prompt_ids[0..@min(prompt_ids.len, 16)], 4);
    defer got.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 4), got.items.len);
}

fn argmaxRow(o: *Ops, logits: Arr, row: usize, vocab: usize) !u32 {
    const data = try hostF32(o, logits);
    const slice = data[row * vocab .. (row + 1) * vocab];
    var best_i: usize = 0;
    var best_v: f32 = slice[0];
    for (slice[1..], 1..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

test "step5 mtp: Drafter.init drops packed QKV originals on GPU with fallback intact and skips packing on CPU (STEP5_BF16_TINY_MTP)" {
    try mlx.requireGpu();
    step5_held.releaseHeld();

    // 1. GPU stream: qkv_packed replaces q/k/v.w via zero-copy slices and drops originals from `pack`.
    {
        const cs = CoolerScope.enter();
        defer cs.end();
        const s = cs.s;
        var tiny = try MtpTiny.open(s);
        defer tiny.close();

        const m = try step5_model.Model.init(testing.allocator, tiny.config, &tiny.pack, s);
        defer m.deinit();
        try testing.expectEqual(fwd.verify_rows_max, m.logits_rows);

        var drafter = (try step5_mtp.Drafter.init(testing.allocator, &tiny.config, &tiny.pack, .{}, s)) orelse
            return error.Step5MtpMissing;
        defer drafter.deinit();

        for (0..drafter.num_layers) |k| {
            const l = tiny.config.num_hidden_layers + k;
            try testing.expect(drafter.layers[k].block.attn.qkv != null);
            var buf: [128]u8 = undefined;
            try testing.expect(tiny.pack.get(try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.q_proj.weight", .{l})) == null);
            try testing.expect(tiny.pack.get(try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.k_proj.weight", .{l})) == null);
            try testing.expect(tiny.pack.get(try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.v_proj.weight", .{l})) == null);
        }

        // Verify fused (`kernels_on = true`) and fallback (`kernels_on = false`, using zero-copy slices of qkv_packed) agree.
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const h_last = try tiny.ref("h_target", .{});
        var st_fused = drafter.newState(tiny.config, .dense);
        defer st_fused.deinit();
        try st_fused.reserve(s);
        var st_ref = drafter.newState(tiny.config, .dense);
        defer st_ref.deinit();
        try st_ref.reserve(s);

        var d_fused = try drafter.draftBlock(m, &st_fused, 3, h_last, drafter.num_layers);
        defer d_fused.deinit();

        const was_k = fwd.kernels_on;
        fwd.kernels_on = false;
        defer fwd.kernels_on = was_k;
        var d_ref = try drafter.draftBlock(m, &st_ref, 3, h_last, drafter.num_layers);
        defer d_ref.deinit();
        try testing.expectEqualSlices(u32, d_fused.ids, d_ref.ids);
    }

    // 2. Non-GPU stream: qkv_packed is NOT allocated and original q/k/v_proj.weight remain untouched in `pack`.
    {
        const cs = CoolerScope.enter();
        defer cs.end();
        var tiny_cpu = try MtpTiny.open(cs.s);
        defer tiny_cpu.close();

        var drafter_cpu = (try step5_mtp.Drafter.init(testing.allocator, &tiny_cpu.config, &tiny_cpu.pack, .{}, api.nonGpuStream())) orelse
            return error.Step5MtpMissing;
        defer drafter_cpu.deinit();

        for (0..drafter_cpu.num_layers) |k| {
            const l = tiny_cpu.config.num_hidden_layers + k;
            try testing.expect(drafter_cpu.layers[k].block.attn.qkv == null);
            var buf: [128]u8 = undefined;
            try testing.expect(tiny_cpu.pack.get(try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.q_proj.weight", .{l})) != null);
            try testing.expect(tiny_cpu.pack.get(try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.k_proj.weight", .{l})) != null);
            try testing.expect(tiny_cpu.pack.get(try std.fmt.bufPrint(&buf, "model.layers.{d}.self_attn.v_proj.weight", .{l})) != null);
        }
    }
}

test "step5 mtp: quantized KV (kv8 and kv4) sliding verify, grouped writeGroupBlock, and draftBatch match serial past sliding_window (STEP5_BF16_TINY_MTP)" {
    try mlx.requireGpu();
    step5_held.releaseHeld();
    const cs = CoolerScope.enter();
    defer cs.end();
    const s = cs.s;

    var tiny = try MtpTiny.open(s);
    defer tiny.close();

    const m = try step5_model.Model.init(testing.allocator, tiny.config, &tiny.pack, s);
    defer m.deinit();
    m.keep_hidden = true;

    var drafter = (try step5_mtp.Drafter.init(testing.allocator, &tiny.config, &tiny.pack, .{}, s)) orelse
        return error.Step5MtpMissing;
    defer drafter.deinit();

    const vocab: usize = tiny.config.vocab_size;
    try testing.expect(tiny.config.sliding_window <= 16);

    for ([_]kv_quant.KVQuantConfig{ kv_quant.KVQuantConfig.affine(8), kv_quant.KVQuantConfig.affine(4) }) |kv_cfg| {
        // 1. Plain serial token-by-token decode (`t == 1`) for 16 tokens crossing `sliding_window`.
        var serial_in: [16]u32 = undefined;
        var serial_out: [16]u32 = undefined;
        {
            var req = step5_model.Request.initServed(testing.allocator, tiny.config, kv_cfg);
            defer req.deinit();
            const lent = m.lend(&req);
            defer lent.end();

            var cur: u32 = 3;
            for (0..16) |step| {
                serial_in[step] = cur;
                const logits = try m.forwardReadout(&.{cur}, .last);
                defer _ = mlx.mlx_array_free(logits);
                var o: Ops = .{ .s = s };
                defer o.deinit();
                cur = try argmaxRow(&o, logits, 0, vocab);
                serial_out[step] = cur;
            }
        }

        // 2. Multi-row sliding verify (`t = 4` chunks crossing `sliding_window`) matches serial 16/16.
        {
            var req = step5_model.Request.initServed(testing.allocator, tiny.config, kv_cfg);
            defer req.deinit();
            const lent = m.lend(&req);
            defer lent.end();

            var pos: usize = 0;
            while (pos < 16) : (pos += 4) {
                const logits = try m.forwardReadout(serial_in[pos .. pos + 4], .all);
                defer _ = mlx.mlx_array_free(logits);
                var o: Ops = .{ .s = s };
                defer o.deinit();
                for (0..4) |j| {
                    try testing.expectEqual(serial_out[pos + j], try argmaxRow(&o, logits, j, vocab));
                }
            }
        }

        // 3. Grouped verify (`extendGroups` + `writeGroupBlock` with `m.plans == null`) matches serial 16/16.
        {
            var req_a = step5_model.Request.initServed(testing.allocator, tiny.config, kv_cfg);
            defer req_a.deinit();
            var req_b = step5_model.Request.initServed(testing.allocator, tiny.config, kv_cfg);
            defer req_b.deinit();

            var pos: usize = 0;
            while (pos < 16) : (pos += 4) {
                const chunk = serial_in[pos .. pos + 4];
                const groups = [_]step5_model.Model.Group{
                    .{ .request = &req_a, .ids = chunk },
                    .{ .request = &req_b, .ids = chunk },
                };
                const joined = try m.extendGroups(&groups);
                defer _ = mlx.mlx_array_free(joined);
                const va = try step5_model.writeGroupBlock(&req_a, joined, 0, 4, m.logits_rows, s);
                defer _ = mlx.mlx_array_free(va);
                const vb = try step5_model.writeGroupBlock(&req_b, joined, 4, 8, m.logits_rows, s);
                defer _ = mlx.mlx_array_free(vb);
                var o: Ops = .{ .s = s };
                defer o.deinit();
                for (0..4) |j| {
                    try testing.expectEqual(serial_out[pos + j], try argmaxRow(&o, va, j, vocab));
                    try testing.expectEqual(serial_out[pos + j], try argmaxRow(&o, vb, j, vocab));
                }
            }
        }

        // 4. `draftBatch` vs solo `draftBlock` under quantized KV past `sliding_window` (including mixed cold/warm tail).
        {
            var req_warm = step5_model.Request.initServed(testing.allocator, tiny.config, kv_cfg);
            defer req_warm.deinit();
            var st_warm = drafter.newState(tiny.config, kv_cfg);
            defer st_warm.deinit();
            try st_warm.reserve(s);
            {
                const lent = m.lend(&req_warm);
                defer lent.end();
                var pos: usize = 0;
                while (pos < 12) : (pos += 4) {
                    const logits = try m.forwardReadout(serial_in[pos .. pos + 4], .all);
                    _ = mlx.mlx_array_free(logits);
                    const h4 = m.takeVerifyHiddens(&req_warm, 4) orelse return error.Step5MtpNoHandover;
                    defer _ = mlx.mlx_array_free(h4);
                    try st_warm.syncCommitted(&drafter, m, serial_in[pos .. pos + 4], h4);
                }
            }
            const h_last = req_warm.last_hidden orelse return error.Step5MtpNoHandover;

            var st_cold = drafter.newState(tiny.config, kv_cfg);
            defer st_cold.deinit();
            try st_cold.reserve(s);

            var solo_warm = try drafter.draftBlock(m, &st_warm, serial_out[11], h_last, drafter.num_layers);
            defer solo_warm.deinit();
            var solo_cold = try drafter.draftBlock(m, &st_cold, serial_out[0], h_last, drafter.num_layers);
            defer solo_cold.deinit();

            var states = [_]*step5_mtp.MtpRequestState{ &st_cold, &st_warm };
            const t1s = [_]u32{ serial_out[0], serial_out[11] };
            const h_targets = [_]Arr{ h_last, h_last };
            var batch_out: [2]step5_mtp.Draft = undefined;
            try drafter.draftBatch(m, &states, &t1s, &h_targets, drafter.num_layers, &batch_out);
            defer for (&batch_out) |*b| b.deinit();

            try testing.expectEqualSlices(u32, solo_cold.ids, batch_out[0].ids);
            try testing.expectEqualSlices(u32, solo_warm.ids, batch_out[1].ids);
        }
    }
}

test "step5 mtp: end-to-end Cooler speculative rounds and grouped MTP-3 match serial decode with zero late kernels (STEP5_BF16_TINY_MTP)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    var stage: []const u8 = "open";
    var skipped = false;
    errdefer if (!skipped) {
        var eb: [512]u8 = undefined;
        std.debug.print("step5 mtp e2e failed at stage={s}: {s}\n", .{ stage, mlx.takeError(&eb) orelse "none" });
    };

    const held = step5_held.acquire(.bf16_mtp_resident) catch |err| {
        if (err == error.SkipZigTest) skipped = true;
        return err;
    };
    const cooler = held.ld;
    const dir = held.dir;
    stage = "checks";

    // Verify full MTP-3 wiring on the Cooler load.
    try testing.expect(step5_contract.headLoaded(cooler.xfm));
    try testing.expect(step5_state.ofConst(cooler.xfm).specRollsBack());
    const m = step5_state.ofConst(cooler.xfm).model.?;
    try testing.expect(m.keep_hidden);
    try testing.expectEqual(@as(usize, 3), m.mtp_layers);
    try testing.expect(m.plans != null and m.plans.?.drafter != null);

    const prompt_ids = try step5_contract.prompt(a, dir);
    defer a.free(prompt_ids);
    const p1 = prompt_ids[0..@min(prompt_ids.len, 24)];
    const p2 = prompt_ids[2..@min(prompt_ids.len, 22)];

    const late0 = mlx.engine.latePipelines();
    mlx.engine.late_names.clear();
    const asks0 = core.stats().closed_asks;

    // 1. Greedy serial vs MTP-3 speculative rounds (`.sweep` exercises widths 2..4 + partial accept + rollback).
    stage = "serial_greedy";
    const n_gen: u32 = 12;
    var serial_greedy = try contract.greedy(cooler, p1, n_gen);
    defer serial_greedy.deinit(a);
    try testing.expectEqual(@as(usize, n_gen), serial_greedy.items.len);

    {
        stage = "spec_greedy";
        const turn = arch_handle.turnFor(cooler.h, &cooler.config);
        defer turn.end();
        defer arch_handle.endRequest(&cooler.config);
        var spec_greedy = try step5_contract.specTokens(a, cooler.xfm, p1, n_gen);
        defer spec_greedy.deinit(a);
        try testing.expectEqualSlices(u32, serial_greedy.items, spec_greedy.items);

        stage = "spec_full";
        {
            var tok = @import("../text_chat.zig").tokenizer.Tokenizer.initEmpty(a);
            defer tok.deinit();
            try cooler.xfm.resetCache();
            var gen = try @import("../prefill_job.zig").initWithOptions(
                std.Io.Threaded.global_single_threaded.io(),
                a,
                cooler.xfm,
                &tok,
                p1,
                n_gen,
                .{ .temperature = 0.0 },
                &.{},
                .{ .drafter_enabled = true },
            );
            defer gen.deinit(a);
            // When Step-5 prefill priming hook is wired on Model, round 1 must begin with primed MTP history.
            if (comptime @hasField(step5_model.Model, "prime_tail_want")) {
                const req0 = step5_state.requestOf(&gen.ctx) orelse &m.own;
                const want_primed = @min(p1.len, step5_mtp.prime_tail_max);
                try testing.expectEqual(want_primed, req0.mtp_state.committed_pos);
                try testing.expectEqual(want_primed - 1, req0.mtp_state.layers[0].sliding.pos);
            }
            gen.drafter_diag = .{ .rows = 4 };
            var spec_full: std.ArrayList(u32) = .empty;
            defer spec_full.deinit(a);
            var rollbacks_seen: usize = 0;
            while (try step5_drafter.nextDrafterRound(&gen, a)) |r| {
                defer a.free(r.tokens);
                if (r.accepted_tokens + 1 < 4 and gen.completion_tokens < n_gen) rollbacks_seen += 1;
                try spec_full.appendSlice(a, r.tokens);
            }
            try testing.expectEqualSlices(u32, serial_greedy.items, spec_full.items);
            try testing.expect(gen.drafter_stats.drafted > 0);
            try testing.expect(gen.drafter_stats.rows_hist[4] > 0);
            try testing.expect(rollbacks_seen > 0 or gen.drafter_stats.accepted > 0);
        }

        // Deterministic e2e Cooler verify/finish matrix covering 0-accept rollback, partial-accept rollback (1 & 2),
        // and full-accept (3) on the planned Cooler arena, verifying next-token parity and state alignment for each.
        stage = "spec_accept_matrix";
        {
            const vocab = m.config.vocab_size;
            var tok = @import("../text_chat.zig").tokenizer.Tokenizer.initEmpty(a);
            defer tok.deinit();
            for ([_]usize{ 0, 1, 2, 3 }) |want_acc| {
                try cooler.xfm.resetCache();
                var gen = try @import("../prefill_job.zig").initWithOptions(
                    std.Io.Threaded.global_single_threaded.io(),
                    a,
                    cooler.xfm,
                    &tok,
                    p1,
                    n_gen,
                    .{ .temperature = 0.0 },
                    &.{},
                    .{ .drafter_enabled = true },
                );
                defer gen.deinit(a);
                const req0 = step5_state.requestOf(&gen.ctx) orelse &m.own;
                const mtp_before = req0.mtp_state.committed_pos;
                var block_ids: [4]u32 = .{
                    serial_greedy.items[0],
                    serial_greedy.items[1],
                    serial_greedy.items[2],
                    serial_greedy.items[3],
                };
                // Corrupt drafts starting at `1 + want_acc` so exact acceptance is `want_acc`.
                for (1 + want_acc..4) |j| block_ids[j] = (block_ids[j] + 1) % vocab;
                const lg = try step5_drafter.Hooks.verify(cooler.xfm, &gen.ctx, &block_ids);
                defer _ = mlx.mlx_array_free(lg);
                const v = try step5_drafter.rounds.sampleVerdict(&gen, lg, &block_ids, null);
                try testing.expectEqual(@as(u32, @intCast(want_acc)), v.accepted);
                try testing.expectEqual(serial_greedy.items[1 + want_acc], v.pending);
                try step5_drafter.Hooks.finish(cooler.xfm, &gen.ctx, v.accepted);
                const keep = 1 + want_acc;
                try testing.expectEqual(p1.len + keep, req0.pos);
                try testing.expectEqual(p1.len + keep, gen.ctx.cache.step);
                try testing.expectEqual(mtp_before + keep, req0.mtp_state.committed_pos);
                // Next verified token right after rollback/keep must equal serial_greedy[keep + 1].
                const lg_next = try step5_drafter.Hooks.verify(cooler.xfm, &gen.ctx, &.{v.pending});
                defer _ = mlx.mlx_array_free(lg_next);
                const v_next = try step5_drafter.rounds.sampleVerdict(&gen, lg_next, &.{v.pending}, null);
                try testing.expectEqual(serial_greedy.items[keep + 1], v_next.pending);
                try step5_drafter.Hooks.finish(cooler.xfm, &gen.ctx, 0);
            }
        }

        // EOS-in-draft coverage: stopping on an EOS token mid-generation (including inside a wide verify block)
        // cuts the verify at EOS and matches serial stop behavior token-for-token.
        stage = "spec_eos";
        {
            const eos_tok = serial_greedy.items[3];
            const eos_idx = std.mem.indexOfScalar(u32, serial_greedy.items, eos_tok).?;
            var tok = @import("../text_chat.zig").tokenizer.Tokenizer.initEmpty(a);
            defer tok.deinit();
            try cooler.xfm.resetCache();
            var gen = try @import("../prefill_job.zig").initWithOptions(
                std.Io.Threaded.global_single_threaded.io(),
                a,
                cooler.xfm,
                &tok,
                p1,
                n_gen,
                .{ .temperature = 0.0 },
                &.{eos_tok},
                .{ .drafter_enabled = true },
            );
            defer gen.deinit(a);
            // Verify `roundRows` explicitly truncates a 4-row draft block at an EOS draft token.
            const synth = [_]u32{ serial_greedy.items[0], serial_greedy.items[1], eos_tok, serial_greedy.items[2] };
            try testing.expectEqual(@as(usize, 3), step5_drafter.rounds.roundRows(&gen, &synth, 4));
            gen.drafter_diag = .{ .rows = 4 };
            var got_eos: std.ArrayList(u32) = .empty;
            defer got_eos.deinit(a);
            while (try step5_drafter.nextDrafterRound(&gen, a)) |r| {
                defer a.free(r.tokens);
                try got_eos.appendSlice(a, r.tokens);
            }
            try testing.expect(gen.done);
            try testing.expectEqualStrings("stop", gen.finish_reason);
            try testing.expectEqual(@as(?u32, eos_tok), gen.stop_token);
            try testing.expectEqualSlices(u32, serial_greedy.items[0..eos_idx], got_eos.items);
        }
    }

    // 2. Seeded sampling (`temperature = 0.7, top_p = 0.9, seed = 7`):
    //    - Width-1 drafter rounds (`drafter_diag = .{ .rows = 1 }`) match serial seeded decode 12/12 byte-for-byte
    //      (proving `draw_root`, `draw`, `advanceStep`, and `Hooks.sampledDraws` align identically with serial decode).
    //    - Multi-width `.sweep` and fixed-width `.off` (`drafterFixedRows` on BF16 where `widthExact == false`)
    //      are 100% deterministic across repeated runs (zero state leak across requests/rollbacks).
    stage = "serial_seeded";
    const seeded_sp: @import("../sampler.zig").SamplingParams = .{ .temperature = 0.7, .top_p = 0.9, .seed = 7 };
    var serial_seeded = try contract.serial(cooler, p1, n_gen, seeded_sp);
    defer serial_seeded.deinit(a);
    {
        stage = "spec_seeded_r1";
        const turn = arch_handle.turnFor(cooler.h, &cooler.config);
        defer turn.end();
        defer arch_handle.endRequest(&cooler.config);
        {
            var tok = @import("../text_chat.zig").tokenizer.Tokenizer.initEmpty(a);
            defer tok.deinit();
            try cooler.xfm.resetCache();
            var gen = try @import("../prefill_job.zig").initWithOptions(
                std.Io.Threaded.global_single_threaded.io(),
                a,
                cooler.xfm,
                &tok,
                p1,
                n_gen,
                seeded_sp,
                &.{},
                .{ .drafter_enabled = true },
            );
            defer gen.deinit(a);
            gen.drafter_diag = .{ .rows = 1 };
            var r1: std.ArrayList(u32) = .empty;
            defer r1.deinit(a);
            while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
                defer a.free(r.tokens);
                try r1.appendSlice(a, r.tokens);
            }
            try testing.expectEqualSlices(u32, serial_seeded.items, r1.items);
        }

        stage = "spec_seeded_sweep";
        var spec_seeded_1 = try step5_contract.specTokensWith(a, cooler.xfm, p1, n_gen, seeded_sp);
        defer spec_seeded_1.deinit(a);
        try testing.expectEqual(@as(usize, n_gen), spec_seeded_1.items.len);
        var spec_seeded_2 = try step5_contract.specTokensWith(a, cooler.xfm, p1, n_gen, seeded_sp);
        defer spec_seeded_2.deinit(a);
        try testing.expectEqualSlices(u32, spec_seeded_1.items, spec_seeded_2.items);

        stage = "spec_seeded_adaptive";
        var spec_adapt_1 = try step5_contract.specTokensAt(a, cooler.xfm, p1, n_gen, seeded_sp, 0);
        defer spec_adapt_1.deinit(a);
        var spec_adapt_2 = try step5_contract.specTokensAt(a, cooler.xfm, p1, n_gen, seeded_sp, 0);
        defer spec_adapt_2.deinit(a);
        try testing.expectEqualSlices(u32, spec_adapt_1.items, spec_adapt_2.items);
    }

    // 3. Grouped speculative decode: 3 concurrent MTP-3 slots (including a 1-token cold-tail slot to exercise
    //    mixed `has_tail` and `total_rows > PROJECT_ROWS_MAX` in `draftBatch`) match solo serial decode byte-for-byte.
    stage = "grouped";
    const p3 = prompt_ids[0..1];
    var serial_p2 = try contract.greedy(cooler, p2, n_gen);
    defer serial_p2.deinit(a);
    var serial_p3 = try contract.greedy(cooler, p3, n_gen);
    defer serial_p3.deinit(a);
    {
        var sv: contract.Served = undefined;
        try sv.init(cooler, dir);
        defer sv.deinit();
        sv.sch.queue_cap = 3;

        const group_ticks0 = step5_state.group_ticks_for_test;
        var slots: [3]*contract.Served.scheduler.Slot = undefined;
        var made: usize = 0;
        defer for (0..made) |i| endSlot(&sv, slots[i]);

        const prompts = [_][]const u32{ p1, p2, p3 };
        for (prompts, 0..) |pr, i| {
            slots[i] = try submitSlot(&sv, pr, n_gen, true);
            made = i + 1;
            try contract.Served.scheduler.runPrefill(&sv.sch, slots[i]);
            try sv.sch.decoding.append(a, slots[i]);
        }

        var ticks: usize = 0;
        while (ticks < 64) : (ticks += 1) {
            var act: [3]*contract.Served.scheduler.Slot = undefined;
            var k: usize = 0;
            for (slots[0..made]) |s| if (s.joinsTick()) {
                act[k] = s;
                k += 1;
            };
            if (k == 0) break;
            try contract.Served.scheduler.runDecodeTick(&sv.sch, act[0..k]);
            contract.Served.scheduler.cullDecoding(&sv.sch);
        }
        try testing.expect(step5_state.group_ticks_for_test > group_ticks0);
        const on_nax = @import("sushi_trellis").kernels.gemmNaxOn();
        for (slots[0..made], [_][]const u32{ serial_greedy.items, serial_p2.items, serial_p3.items }) |s, want| {
            try testing.expect(s.error_code == null);
            const g = &s.legacy_gen.?;
            // SIMD (`gemvWide`) matches solo serial greedy byte-for-byte; on M5 NAX `M = 4..15` routes through
            // Split-K NAX (`matmul.zig`, PR #765) whose 1-ULP BF16 reduction order can flip a close synthetic-weight
            // tie (same as the 32-row grouped test above), so assert full length and prefill token-0 parity on NAX.
            if (!on_nax) {
                try testing.expectEqualSlices(u32, want, g.generated_ids.items);
            } else {
                try testing.expectEqual(@as(usize, n_gen), g.generated_ids.items.len);
                try testing.expectEqual(want[0], g.generated_ids.items[0]);
            }
        }
    }

    errdefer std.debug.print("step5 mtp e2e: late pipelines compiled:\n{f}", .{mlx.engine.late_names.snapshot()});
    try testing.expectEqual(late0, mlx.engine.latePipelines());
    try testing.expectEqual(asks0, core.stats().closed_asks);
}

// ── 7. Prompt-Tail Priming on Planned Cooler Arena (Finding #7a) ─────────────────────────────────

test "step5 mtp: primeTailWant and primeTail prime MTP-3 on Cooler with oracle parity, zero closed asks, and zero late pipelines (STEP5_BF16_TINY_MTP)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const dir = std.mem.span(std.c.getenv("STEP5_BF16_TINY_MTP") orelse return error.SkipZigTest);
    var stage: []const u8 = "oracle_load";
    errdefer {
        var eb: [512]u8 = undefined;
        std.debug.print("step5 mtp primeTail failed at stage={s}: {s}\n", .{ stage, mlx.takeError(&eb) orelse "none" });
    }

    // Load PyTorch MTP oracle (`prompt_ids`, `t1`, `h_target_all`, `draft_ids`) directly from the safetensors file
    // on the host (zero MLX stream traffic while `step5_held` holds an active Cooler engine).
    var prompt_ids: []u32 = &.{};
    defer a.free(prompt_ids);
    var t1_buf: [1]u32 = undefined;
    var want_r1: [3]u32 = undefined;
    var h_all_f32: []f32 = &.{};
    defer a.free(h_all_f32);
    {
        const io = std.Io.Threaded.global_single_threaded.io();
        const oracle_path = try std.fmt.allocPrint(a, "{s}/mtp_oracle.safetensors", .{dir});
        defer a.free(oracle_path);
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, oracle_path, a, .limited(64 << 20));
        defer a.free(raw);
        if (raw.len < 8) return error.MissingOracleTensor;
        const hlen: usize = @intCast(std.mem.readInt(u64, raw[0..8], .little));
        if (8 + hlen > raw.len) return error.MissingOracleTensor;
        const parsed = try std.json.parseFromSlice(std.json.Value, a, raw[8 .. 8 + hlen], .{});
        defer parsed.deinit();
        const data_base = 8 + hlen;
        const sliceOf = struct {
            fn f(buf: []const u8, base: usize, obj: std.json.ObjectMap, key: []const u8) ![]const u8 {
                const entry = (obj.get(key) orelse return error.MissingOracleTensor).object;
                const offs = (entry.get("data_offsets") orelse return error.MissingOracleTensor).array.items;
                const lo: usize = @intCast(offs[0].integer);
                const hi: usize = @intCast(offs[1].integer);
                if (base + hi > buf.len or hi < lo) return error.MissingOracleTensor;
                return buf[base + lo .. base + hi];
            }
        }.f;
        const hdr = parsed.value.object;
        const p_bytes = try sliceOf(raw, data_base, hdr, "prompt_ids");
        prompt_ids = try a.alloc(u32, p_bytes.len / 4);
        for (prompt_ids, 0..) |*dst, i| dst.* = @intCast(std.mem.readInt(i32, p_bytes[i * 4 ..][0..4], .little));
        const t1_bytes = try sliceOf(raw, data_base, hdr, "t1");
        t1_buf[0] = @intCast(std.mem.readInt(i32, t1_bytes[0..4], .little));
        const dr_bytes = try sliceOf(raw, data_base, hdr, "draft_ids");
        for (&want_r1, 0..) |*dst, i| dst.* = @intCast(std.mem.readInt(i32, dr_bytes[i * 4 ..][0..4], .little));
        const h_bytes = try sliceOf(raw, data_base, hdr, "h_target_all");
        h_all_f32 = try a.alloc(f32, h_bytes.len / 4);
        for (h_all_f32, 0..) |*dst, i| dst.* = @bitCast(std.mem.readInt(u32, h_bytes[i * 4 ..][0..4], .little));
    }
    const prompt_len = prompt_ids.len;

    stage = "open";
    const held = try step5_held.acquire(.bf16_mtp_resident);
    const cooler = held.ld;

    const m = step5_state.ofConst(cooler.xfm).model.?;
    try testing.expect(m.plans != null and m.plans.?.drafter != null);
    const h_dim: usize = m.config.hidden_size;
    try testing.expectEqual(prompt_len * h_dim, h_all_f32.len);

    // Pure policy checks on `primeTailWant`.
    stage = "primeTailWant";
    try testing.expectEqual(@as(usize, 0), step5_drafter.primeTailWant(cooler.xfm, m, 2048, 512, false));
    try testing.expectEqual(@as(usize, 0), step5_drafter.primeTailWant(cooler.xfm, m, 2048, 1024, false));
    try testing.expectEqual(@as(usize, 511), step5_drafter.primeTailWant(cooler.xfm, m, 2047, 1, false));
    try testing.expectEqual(@as(usize, 24), step5_drafter.primeTailWant(cooler.xfm, m, 24, 0, false));
    try testing.expectEqual(@as(usize, 0), step5_drafter.primeTailWant(cooler.xfm, m, 24, 0, true));
    {
        const was_keep = m.keep_hidden;
        m.keep_hidden = false;
        defer m.keep_hidden = was_keep;
        try testing.expectEqual(@as(usize, 0), step5_drafter.primeTailWant(cooler.xfm, m, 24, 0, false));
    }

    const turn = arch_handle.turnFor(cooler.h, &cooler.config);
    defer turn.end();
    defer arch_handle.endRequest(&cooler.config);

    const late0 = mlx.engine.latePipelines();
    mlx.engine.late_names.clear();
    const asks0 = core.stats().closed_asks;

    // 1. Full 48-token prompt tail primed through narrow <=4 chunks matches PyTorch oracle Round-1 draft IDs.
    stage = "reset_and_reserve";
    try cooler.xfm.resetCache();
    var kv = try KVCache.init(a, 0);
    defer kv.deinit();
    var moe_off: usize = 0;
    var ctx = trunk_mod.ForwardCtx{
        .cache = &kv,
        .moe_seq_offset = &moe_off,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };
    const r = &m.own;
    {
        const scope = m.enterForward(r);
        defer scope.endForward();
        try m.reserveFor(prompt_len + 16);
        stage = "primeTail_full";
        try step5_drafter.primeTail(cooler.xfm, m, r, prompt_ids, h_all_f32, prompt_len);
    }
    stage = "draft1";
    try testing.expectEqual(prompt_len, r.mtp_state.committed_pos);
    for (0..3) |k| {
        try testing.expectEqual(prompt_len - (k + 1), r.mtp_state.layers[k].sliding.pos);
        try testing.expect(r.mtp_state.has_tail[k]);
    }
    // Draft Round 1 using primed `mtp_state` (with `r.last_hidden == null`, falling back to `tail_h[0]`).
    r.pos = prompt_len;
    kv.step = prompt_len;
    var draft1 = try step5_drafter.Hooks.draft(cooler.xfm, &ctx, t1_buf[0]);
    defer draft1.deinit();
    try testing.expectEqualSlices(u32, &want_r1, draft1.drafts());

    // 2. Partial-tail truncation (`tail_rows = 16 < prompt_len = 48`): empties stale history cleanly and syncs tail.
    stage = "primeTail_sub";
    const sub_rows: usize = 16;
    const sub_h = h_all_f32[(prompt_len - sub_rows) * h_dim .. prompt_len * h_dim];
    {
        const scope = m.enterForward(r);
        defer scope.endForward();
        try step5_drafter.primeTail(cooler.xfm, m, r, prompt_ids, sub_h, sub_rows);
    }
    stage = "draft_tail";
    try testing.expectEqual(sub_rows, r.mtp_state.committed_pos);
    for (0..3) |k| try testing.expectEqual(sub_rows - (k + 1), r.mtp_state.layers[k].sliding.pos);
    var draft_tail = try step5_drafter.Hooks.draft(cooler.xfm, &ctx, t1_buf[0]);
    defer draft_tail.deinit();
    try testing.expectEqualSlices(u32, &want_r1, draft_tail.drafts());

    stage = "late_and_asks";
    errdefer std.debug.print("step5 mtp primeTail: late pipelines:\n{f}", .{mlx.engine.late_names.snapshot()});
    try testing.expectEqual(late0, mlx.engine.latePipelines());
    try testing.expectEqual(asks0, core.stats().closed_asks);
}

// ── 8. Plain Fast Hooks (`setPlainKeepHidden` & `verifyPlain`) on Cooler (Finding #7b) ───────────

test "step5 mtp: plain rounds pipeline without hidden save or 3-layer MTP sync, and retrial hands over cleanly (STEP5_BF16_TINY_MTP)" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const held = try step5_held.acquire(.bf16_mtp_resident);
    const dir = held.dir;
    const Tokenizer = @import("../text_chat.zig").tokenizer.Tokenizer;
    const io = std.Io.Threaded.global_single_threaded.io();
    const prompt_ids = try step5_contract.prompt(a, dir);
    defer a.free(prompt_ids);
    const p = prompt_ids[0..@min(prompt_ids.len, 24)];

    const Run = struct { dispatches: u64, waits: u64, submits: u64, updates_copied: u64, in_flight: usize, toks: [4]u32 };

    // A. Drafting load in `.plain` gate stretch + `--max-mtp-ctx` `verifyPlain` + plain->retrial handover recovery.
    const mtp_run: Run = blk: {
        const cooler = held.ld;
        const m = step5_state.ofConst(cooler.xfm).model.?;

        const late0 = mlx.engine.latePipelines();
        mlx.engine.late_names.clear();
        const asks0 = core.stats().closed_asks;

        var want = try contract.greedy(cooler, p, 12);
        defer want.deinit(a);
        const pen_sp: @import("../sampler.zig").SamplingParams = .{ .temperature = 0.0, .repeat_penalty = 1.05 };
        var want_pen = try contract.serial(cooler, p, 8, pen_sp);
        defer want_pen.deinit(a);

        const turn = arch_handle.turnFor(cooler.h, &cooler.config);
        defer turn.end();
        defer arch_handle.endRequest(&cooler.config);

        // A1. Plain stretch pipelines one step in flight with `mtp_state.committed_pos == 0` (no MTP sync!).
        var out_run: Run = undefined;
        {
            var tok = Tokenizer.initEmpty(a);
            defer tok.deinit();
            try cooler.xfm.resetCache();
            var gen = try @import("../prefill_job.zig").initWithOptions(io, a, cooler.xfm, &tok, p, 12, .{ .temperature = 0.0 }, &.{}, .{ .drafter_enabled = true });
            defer gen.deinit(a);
            gen.drafter_policy.gate.mode = .plain;
            gen.drafter_policy.gate.plain_tokens = 4;
            if (try step5_drafter.nextDrafterRound(&gen, a)) |r| a.free(r.tokens);
            if (try step5_drafter.nextDrafterRound(&gen, a)) |r| a.free(r.tokens);
            const s0 = mlx.engine.stats();
            var toks: [4]u32 = undefined;
            var in_flight: usize = 0;
            for (&toks) |*t| {
                const r = (try step5_drafter.nextDrafterRound(&gen, a)).?;
                t.* = r.tokens[0];
                a.free(r.tokens);
                if (gen.pending != null and gen.ctx.cache.step == p.len + gen.completion_tokens + 1) in_flight += 1;
            }
            const req0 = step5_state.requestOf(&gen.ctx) orelse &m.own;
            try testing.expectEqual(@as(usize, 0), req0.mtp_state.committed_pos);
            try testing.expectEqual(@as(u64, 6), gen.drafter_stats.plain);
            const s1 = mlx.engine.stats();
            out_run = .{
                .dispatches = s1.dispatches - s0.dispatches,
                .waits = s1.waits - s0.waits,
                .submits = s1.submits - s0.submits,
                .updates_copied = s1.updates_copied - s0.updates_copied,
                .in_flight = in_flight,
                .toks = toks,
            };
        }

        // A2. `--max-mtp-ctx` ceiling with `samplesSync` exercises `Hooks.verifyPlain` directly (no hidden save / no MTP sync).
        {
            var tok = Tokenizer.initEmpty(a);
            defer tok.deinit();
            try cooler.xfm.resetCache();
            var gen = try @import("../prefill_job.zig").initWithOptions(io, a, cooler.xfm, &tok, p, 8, pen_sp, &.{}, .{ .drafter_enabled = true });
            defer gen.deinit(a);
            gen.opts.max_mtp_ctx = 1;
            var got: std.ArrayList(u32) = .empty;
            defer got.deinit(a);
            while (try step5_drafter.nextDrafterRound(&gen, a)) |r| {
                defer a.free(r.tokens);
                try got.appendSlice(a, r.tokens);
            }
            try testing.expectEqualSlices(u32, want_pen.items, got.items);
            try testing.expect(gen.spec_disabled_runtime and gen.spec_disable_reason == .max_ctx);
            try testing.expectEqual(@as(u64, 8), gen.drafter_stats.plain);
            const req0 = step5_state.requestOf(&gen.ctx) orelse &m.own;
            try testing.expect(!m.hasHandover(req0));
            try testing.expectEqual(@as(usize, 0), req0.mtp_state.committed_pos);
        }

        // A3. Plain stretch hands over fresh hidden to the retrial draft round and resumes drafting cleanly.
        {
            var tok = Tokenizer.initEmpty(a);
            defer tok.deinit();
            try cooler.xfm.resetCache();
            var gen = try @import("../prefill_job.zig").initWithOptions(io, a, cooler.xfm, &tok, p, 12, .{ .temperature = 0.0 }, &.{}, .{ .drafter_enabled = true });
            defer gen.deinit(a);
            gen.drafter_policy.gate.mode = .plain;
            gen.drafter_policy.gate.retrial = 6;
            gen.drafter_policy.gate.plain_tokens = 0;
            gen.drafter_policy.gate.ms = 1000;
            gen.drafter_policy.gate.tokens = 1;
            var got: std.ArrayList(u32) = .empty;
            defer got.deinit(a);
            while (try step5_drafter.nextDrafterRound(&gen, a)) |r| {
                defer a.free(r.tokens);
                try got.appendSlice(a, r.tokens);
            }
            try testing.expectEqualSlices(u32, want.items, got.items);
            try testing.expect(gen.drafter_stats.plain >= 6);
            try testing.expect(gen.drafter_stats.rounds > gen.drafter_stats.plain);
        }

        errdefer std.debug.print("step5 mtp plain hooks: late pipelines:\n{f}", .{mlx.engine.late_names.snapshot()});
        try testing.expectEqual(late0, mlx.engine.latePipelines());
        try testing.expectEqual(asks0, core.stats().closed_asks);
        break :blk out_run;
    };

    // B. Baseline plain load (`stream_mtp_head = false`): plain stretch must match launches/waits/copies and tokens.
    const plain_run: Run = blk: {
        const dir_copy = try a.dupe(u8, dir);
        defer a.free(dir_copy);
        step5_held.releaseHeld();
        const NoMtpLoad = struct {
            pub fn prepare(al: std.mem.Allocator, config: *model_mod.ModelConfig, d: []const u8) !void {
                try ResidentStep5Mtp.prepare(al, config, d);
                config.stream_mtp_head = false;
            }
        };
        var ld: contract.Load = undefined;
        try ld.openLight(NoMtpLoad, dir_copy, true);
        defer ld.close();
        const turn = arch_handle.turnFor(ld.h, &ld.config);
        defer turn.end();
        defer arch_handle.endRequest(&ld.config);
        var tok = Tokenizer.initEmpty(a);
        defer tok.deinit();
        try ld.xfm.resetCache();
        var gen = try @import("../prefill_job.zig").initWithOptions(io, a, ld.xfm, &tok, p, 12, .{ .temperature = 0.0 }, &.{}, .{});
        defer gen.deinit(a);
        _ = try gen.next(a);
        _ = try gen.next(a);
        const s0 = mlx.engine.stats();
        var toks: [4]u32 = undefined;
        var in_flight: usize = 0;
        for (&toks) |*t| {
            t.* = (try gen.next(a)).?;
            if (gen.pending != null and gen.ctx.cache.step == p.len + gen.completion_tokens + 1) in_flight += 1;
        }
        const s1 = mlx.engine.stats();
        break :blk .{
            .dispatches = s1.dispatches - s0.dispatches,
            .waits = s1.waits - s0.waits,
            .submits = s1.submits - s0.submits,
            .updates_copied = s1.updates_copied - s0.updates_copied,
            .in_flight = in_flight,
            .toks = toks,
        };
    };

    errdefer std.debug.print(
        "step5 mtp plain hook stats: plain(dispatches={d}, waits={d}, submits={d}, updates_copied={d}, in_flight={d}) vs mtp_plain(dispatches={d}, waits={d}, submits={d}, updates_copied={d}, in_flight={d})\n",
        .{
            plain_run.dispatches, plain_run.waits, plain_run.submits, plain_run.updates_copied, plain_run.in_flight,
            mtp_run.dispatches,   mtp_run.waits,   mtp_run.submits,   mtp_run.updates_copied,   mtp_run.in_flight,
        },
    );
    try testing.expectEqualSlices(u32, &plain_run.toks, &mtp_run.toks);
    try testing.expectEqual(@as(usize, 4), plain_run.in_flight);
    try testing.expectEqual(plain_run.in_flight, mtp_run.in_flight);
    try testing.expectEqual(plain_run.waits, mtp_run.waits);
    try testing.expect(mtp_run.updates_copied <= plain_run.updates_copied);
    try testing.expect(mtp_run.dispatches <= plain_run.dispatches);
    try testing.expect(mtp_run.submits <= plain_run.submits);
}

// ── 9. STQ `widthExact` Per-Width (2..4) Parity + Greedy & Seeded Equivalence (Finding #3) ───────

fn expectWidthExactRow(got: []const f32, want: []const f32) !void {
    try testing.expectEqual(want.len, got.len);
    var worst: f32 = 0;
    var peak: f32 = 1e-30;
    var ag: usize = 0;
    var aw: usize = 0;
    for (got, want, 0..) |x, y, i| {
        if (std.math.isNan(x) or std.math.isNan(y)) return error.OutsideBar;
        worst = @max(worst, @abs(x - y));
        peak = @max(peak, @abs(y));
        if (x > got[ag]) ag = i;
        if (y > want[aw]) aw = i;
    }
    // Strict `1e-5 * peak` bar (backed by `step5_forward.mmByRow` + chronological sliding ring).
    const tol: f32 = 1e-5;
    if (worst > tol * peak or ag != aw) {
        std.debug.print("step5 stq widthExact row: worst |Δ|={e:.3} peak={e:.3} rel={e:.3} (tol={e:.1}); argmax {d} vs {d}\n", .{ worst, peak, worst / peak, tol, ag, aw });
        return error.OutsideBar;
    }
}

test "step5 stq widthExact: every verify width 2..4 matches single-row serial decode across window/region/sparse boundaries, plus rows=1 vs rows=4 greedy & seeded parity (STEP5_STQ_TINY)" {
    try mlx.requireGpu();
    step5_held.releaseHeld();
    const a = testing.allocator;
    const dir = std.mem.span(std.c.getenv("STEP5_STQ_TINY") orelse return error.SkipZigTest);
    var stage: []const u8 = "open";
    errdefer {
        var eb: [512]u8 = undefined;
        std.debug.print("step5 stq widthExact failed at stage={s}: {s}\n", .{ stage, mlx.takeError(&eb) orelse "none" });
    }

    var cooler: contract.Load = undefined;
    try cooler.open(ResidentStep5Mtp, dir, true);
    defer cooler.close();

    stage = "widthExact_flag";
    try testing.expect(step5_drafter.Hooks.widthExact(cooler.xfm));
    try testing.expect(step5_contract.headLoaded(cooler.xfm));
    const m = step5_state.ofConst(cooler.xfm).model.?;
    const vocab: usize = m.config.vocab_size;

    // Deterministic 48-token prompt excluding image_token_id so every position crosses sliding_window and DSA sparse threshold.
    var ids: [48]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x57e5_5791);
    for (&ids) |*id| {
        var t = prng.random().uintLessThan(u32, m.config.vocab_size - 1) + 1;
        if (t == m.config.image_token_id) t = (t + 1) % m.config.vocab_size;
        id.* = t;
    }

    const late0 = mlx.engine.latePipelines();
    mlx.engine.late_names.clear();
    const asks0 = core.stats().closed_asks;

    // 1. End-to-end greedy & seeded parity: `rows=1` vs `rows=4` vs `.sweep` vs adaptive `.off` all match serial 16/16.
    const p1 = ids[0..36];
    const n_gen: u32 = 16;
    stage = "greedy_parity";
    var serial_greedy = try contract.greedy(&cooler, p1, n_gen);
    defer serial_greedy.deinit(a);
    try testing.expectEqual(@as(usize, n_gen), serial_greedy.items.len);

    const seeded_sp: @import("../sampler.zig").SamplingParams = .{ .temperature = 0.7, .top_p = 0.9, .seed = 7 };
    stage = "seeded_serial";
    var serial_seeded = try contract.serial(&cooler, p1, n_gen, seeded_sp);
    defer serial_seeded.deinit(a);
    try testing.expectEqual(@as(usize, n_gen), serial_seeded.items.len);

    {
        const turn = arch_handle.turnFor(cooler.h, &cooler.config);
        defer turn.end();
        defer arch_handle.endRequest(&cooler.config);

        // Greedy: rows=4, sweep, adaptive (.off).
        stage = "greedy_r4";
        var g_r4 = try step5_contract.specTokensAt(a, cooler.xfm, p1, n_gen, .{ .temperature = 0.0 }, 3);
        defer g_r4.deinit(a);
        try testing.expectEqualSlices(u32, serial_greedy.items, g_r4.items);

        stage = "greedy_sweep";
        var g_sweep = try step5_contract.specTokens(a, cooler.xfm, p1, n_gen);
        defer g_sweep.deinit(a);
        try testing.expectEqualSlices(u32, serial_greedy.items, g_sweep.items);

        stage = "greedy_adaptive";
        var g_adapt = try step5_contract.specTokensAt(a, cooler.xfm, p1, n_gen, .{ .temperature = 0.0 }, 0);
        defer g_adapt.deinit(a);
        try testing.expectEqualSlices(u32, serial_greedy.items, g_adapt.items);

        // Seeded: rows=1, rows=4, sweep, adaptive (.off) MUST all match serial seeded decode token-for-token!
        stage = "seeded_r1";
        {
            var tok = @import("../text_chat.zig").tokenizer.Tokenizer.initEmpty(a);
            defer tok.deinit();
            try cooler.xfm.resetCache();
            var gen = try @import("../prefill_job.zig").initWithOptions(
                std.Io.Threaded.global_single_threaded.io(),
                a,
                cooler.xfm,
                &tok,
                p1,
                n_gen,
                seeded_sp,
                &.{},
                .{ .drafter_enabled = true },
            );
            defer gen.deinit(a);
            gen.drafter_diag = .{ .rows = 1 };
            var s_r1: std.ArrayList(u32) = .empty;
            defer s_r1.deinit(a);
            while (try step5_drafter.nextDrafterRound(&gen, a)) |r| {
                defer a.free(r.tokens);
                try s_r1.appendSlice(a, r.tokens);
            }
            try testing.expectEqualSlices(u32, serial_seeded.items, s_r1.items);
        }

        stage = "seeded_r4";
        var s_r4 = try step5_contract.specTokensAt(a, cooler.xfm, p1, n_gen, seeded_sp, 3);
        defer s_r4.deinit(a);
        try testing.expectEqualSlices(u32, serial_seeded.items, s_r4.items);

        stage = "seeded_sweep";
        var s_sweep = try step5_contract.specTokensWith(a, cooler.xfm, p1, n_gen, seeded_sp);
        defer s_sweep.deinit(a);
        try testing.expectEqualSlices(u32, serial_seeded.items, s_sweep.items);

        stage = "seeded_adaptive";
        var s_adapt = try step5_contract.specTokensAt(a, cooler.xfm, p1, n_gen, seeded_sp, 0);
        defer s_adapt.deinit(a);
        try testing.expectEqualSlices(u32, serial_seeded.items, s_adapt.items);
    }

    // 2. Per-width 2..4 exactness across shallow, region, sliding-window, and DSA sparse threshold boundaries.
    stage = "per_width";
    {
        const turn = arch_handle.turnFor(cooler.h, &cooler.config);
        defer turn.end();
        defer arch_handle.endRequest(&cooler.config);

        const max_w: usize = step5_drafter.max_rows;
        const rsize: usize = if (m.config.sparse_config.enabled) m.config.sparse_config.region_block_size else 8;
        const w: usize = m.config.sliding_window;
        const thr: usize = if (m.config.sparse_config.enabled) @as(usize, m.config.sparse_config.topk) * rsize else w;
        const probes = [_]usize{ 1, rsize - 1, rsize, w - 1, w, w + 1, thr - 2, thr - 1, thr, thr + 1, thr + rsize - 1, thr + rsize };

        const serial_buf = try a.alloc(f32, max_w * vocab);
        defer a.free(serial_buf);
        const got_buf = try a.alloc(f32, max_w * vocab);
        defer a.free(got_buf);

        for (probes, 0..) |p0, pi| {
            if (p0 == 0 or p0 + max_w > ids.len) continue;
            var dup = false;
            for (probes[0..pi]) |prev| if (prev == p0) {
                dup = true;
                break;
            };
            if (dup) continue;

            // Single-row serial decode baseline for rows `0..max_w`.
            try cooler.xfm.resetCache();
            {
                const scope = m.enterForward(null);
                defer scope.endForward();
                try m.reserveFor(p0 + max_w);
                {
                    const pre = try @import("step5_plan.zig").run(m, ids[0..p0], null, .last);
                    _ = mlx.mlx_array_free(pre);
                }
                for (0..max_w) |r| {
                    const lg = try @import("step5_plan.zig").run(m, ids[p0 + r .. p0 + r + 1], null, .last);
                    defer _ = mlx.mlx_array_free(lg);
                    var eo: Ops = .{ .s = m.s };
                    defer eo.deinit();
                    const row = try hostF32(&eo, lg);
                    @memcpy(serial_buf[r * vocab .. (r + 1) * vocab], row[0..vocab]);
                }
            }

            // Every verify width `2..=4` must match serial single-row decode row-for-row.
            for (2..max_w + 1) |width| {
                errdefer std.debug.print("step5 stq widthExact probe: p0={d} width={d}\n", .{ p0, width });
                try cooler.xfm.resetCache();
                {
                    const scope = m.enterForward(null);
                    defer scope.endForward();
                    try m.reserveFor(p0 + width);
                    {
                        const pre = try @import("step5_plan.zig").run(m, ids[0..p0], null, .last);
                        _ = mlx.mlx_array_free(pre);
                    }
                    const lg = try @import("step5_plan.zig").run(m, ids[p0 .. p0 + width], null, .all);
                    defer _ = mlx.mlx_array_free(lg);
                    var wo: Ops = .{ .s = m.s };
                    defer wo.deinit();
                    const rows = try hostF32(&wo, lg);
                    @memcpy(got_buf[0 .. width * vocab], rows[0 .. width * vocab]);
                }
                for (0..width) |r| {
                    errdefer std.debug.print("step5 stq widthExact mismatch: p0={d} width={d} row={d}\n", .{ p0, width, r });
                    try expectWidthExactRow(
                        got_buf[r * vocab .. (r + 1) * vocab],
                        serial_buf[r * vocab .. (r + 1) * vocab],
                    );
                }
            }
        }
    }

    errdefer std.debug.print("step5 stq widthExact: late pipelines:\n{f}", .{mlx.engine.late_names.snapshot()});
    try testing.expectEqual(late0, mlx.engine.latePipelines());
    try testing.expectEqual(asks0, core.stats().closed_asks);
}

test "step5 mtp: resident joinedRows is 64 on NAX and 16 on SIMD while rowCap stays at max_joined_slots" {
    var cfg = @import("../model.zig").ModelConfig{ .model_type = "step5_vl" };
    cfg.expert_resident = true;
    {
        const scope = @import("sushi_trellis").device.forceMatrix(false);
        defer scope.end();
        try testing.expectEqual(@as(usize, 16), @import("step5_plan.zig").joinedRows(&cfg));
        try testing.expectEqual(@as(?usize, fwd.max_joined_slots), @import("step5_sched.zig").rowCap(&cfg));
    }
    {
        const scope = @import("sushi_trellis").device.forceMatrix(true);
        defer scope.end();
        try testing.expectEqual(@as(usize, 64), @import("step5_plan.zig").joinedRows(&cfg));
        try testing.expectEqual(@as(?usize, fwd.max_joined_slots), @import("step5_sched.zig").rowCap(&cfg));
    }
}
