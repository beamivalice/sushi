const std = @import("std");
const mlx = @import("../tensor.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const load_cooler = @import("../model_load/cooler_lifecycle.zig");
const load_streaming = @import("../model_load/streaming.zig");
const load_weights = @import("../model_load/weights.zig");
const streaming_budget = @import("../billing/budget.zig");
const report = @import("../ubench_report.zig");
const core = @import("../tensor/core.zig");
const log = @import("../log.zig");
const Trunk = @import("../trunk.zig").Trunk;
const dsv = @import("dsv41_model.zig");
const dsv_fwd = @import("dsv41_forward.zig");
const dsv_snap = @import("dsv41_snapshot.zig");
const dsv_moe = @import("dsv41_moe.zig");
const store = @import("dsv41_store.zig");
const serving = @import("dsv41_serving.zig");

pub const bench: report.Bench = .{
    .name = "dsv41.joined_decode",
    .scope = .dsv41,
    .kind = .pack,
    .what = "resident decode with one prefilled state per request (rolled back per round), stage breakdown (trunk_shared includes dense EXL3 trunk/attn linears; moe_routed includes fused shared at decode width), and solo parity check",
    .unit = .ms,
    .steps = 100,
    .axes = &.{.{ .name = "rows", .values = &.{ "1", "2", "4", "8", "16", "20", "24", "32" } }},
    .arms = &.{"forward"},
    .ref = "forward",
    .opts = &.{
        .{ .name = "kv", .help = "tokens prefilled per request before each rung (default 4096, up to 32768+)" },
        .{ .name = "stage", .help = "run a post-rung kernelProf stage breakdown pass (1=on default, 0=off)" },
        .{ .name = "verify", .help = "solo parity check on step 0: bit-exact at <3 rows, NAX FP tolerance at >=3 rows (1=on default, 0=off)" },
        .{ .name = "nax", .help = "opt >8-row joined forwards into lm_head_nax + shared_nax (0=exact default, 1=stochastic serving)" },
    },
    .run = runDecode,
};

pub const shape_bench: report.Bench = .{
    .name = "dsv41.joined_shape",
    .scope = .dsv41,
    .kind = .pack,
    .what = "16..32 total rows split as N requests x width rows (16x1 plain decode vs 8x2, 4x4, 2x8, 1x16, 5x4, 8x3, 8x4 grouped verify) with per-round KV rollback, isolating per-request KV/attention setup vs per-row compute",
    .unit = .ms,
    .steps = 100,
    .axes = &.{.{ .name = "shape", .values = &.{ "16x1", "8x2", "4x4", "2x8", "1x16", "5x4", "8x3", "8x4", "32x1", "16x4", "32x2", "16x6", "32x4", "32x6" }, .numeric = false }},
    .arms = &.{"forward"},
    .ref = "forward",
    .opts = &.{
        .{ .name = "kv", .help = "tokens prefilled per request before each rung (default 4096, up to 32768+)" },
        .{ .name = "stage", .help = "run a post-rung kernelProf stage breakdown pass (1=on default, 0=off)" },
        .{ .name = "verify", .help = "solo parity check on step 0: bit-exact at <3 rows, NAX FP tolerance at >=3 rows (1=on default, 0=off)" },
        .{ .name = "nax", .help = "opt >8-row joined forwards into lm_head_nax + shared_nax (0=exact default, 1=stochastic serving)" },
    },
    .run = runShape,
};

const StageStats = struct {
    attn_ns: u64 = 0,
    moe_ns: u64 = 0,
    trunk_ns: u64 = 0,
    head_ns: u64 = 0,
    other_ns: u64 = 0,
    attn_disp: u64 = 0,
    moe_disp: u64 = 0,
    trunk_disp: u64 = 0,
    head_disp: u64 = 0,
    other_disp: u64 = 0,

    fn totalNs(self: StageStats) u64 {
        return self.attn_ns + self.moe_ns + self.trunk_ns + self.head_ns + self.other_ns;
    }
};

const StageKind = enum { attn_kv, moe_routed, trunk_shared, lm_head, other };

fn hasAny(name: []const u8, needles: []const []const u8) bool {
    for (needles) |needle| if (std.mem.indexOf(u8, name, needle) != null) return true;
    return false;
}

fn classifyKernel(k: core.KernelStat, prof_steps: usize, total_rows: usize) StageKind {
    _ = prof_steps;
    // Check attention/KV/ring/rope finish kernels before lm_head size heuristics so full KV-ring writes are never misbucketed as lm_head.
    if (hasAny(k.name, &.{
        "dsv41_attn",
        "dsv41_index",
        "sushi_index",
        "sushi_topk",
        "dsv41_cand",
        "dsv41_rope",
        "dsv41_kv",
        "dsv41_q",
        "dsv41_comp",
        "sushi_trellis_rows_finish_rms_ring",
        "sushi_trellis_rows_finish_rope",
    })) return .attn_kv;
    const is_linear = hasAny(k.name, &.{ "sushi_trellis_rows_", "trellis_nax_rows", "dsv41_dense_f32x", "sushi_trellis_dense_row32_i8" });
    if (is_linear and !hasAny(k.name, &.{ "_ring", "_rope" })) {
        const disp = @max(@as(u64, 1), k.dispatches);
        const read_per_disp = k.read_bytes / disp;
        const write_per_disp = k.write_bytes / disp;
        const rows_per_disp: u64 = @min(total_rows, 8);
        if (read_per_disp >= 150_000_000 or write_per_disp >= rows_per_disp * 400_000) return .lm_head;
    }
    if (hasAny(k.name, &.{
        "dsv41_gate",
        "dsv41_route",
        "sushi_rg_",
        "sushi_trellis_rg_",
        "sushi_trellis_fz_",
        "sushi_trellis_pair_prep",
        "sushi_trellis_mid",
        "sushi_trellis_down_reduce",
        "sushi_trellis_prefill_reduce",
        "dsv41_moe_",
    })) return .moe_routed;
    if (is_linear or hasAny(k.name, &.{ "dsv41_hc_", "sushi_hc_", "dsv41_engram", "sushi_trellis_moe_" })) return .trunk_shared;
    return .other;
}

fn solo(xfm: *Trunk, req: *dsv.Request, ids: []const u32) !mlx.mlx_array {
    var ctx = xfm.defaultCtx();
    @import("dsv41_state.zig").ctxOf(&ctx).request = req;
    ctx.cache.step = req.position();
    const input = blk: {
        const side = mlx.engine.enter(xfm.outStream());
        defer side.end();
        break :blk try mlx.newData(ids.ptr, &.{ 1, @intCast(ids.len) }, .int32);
    };
    defer _ = mlx.mlx_array_free(input);
    return xfm.forwardWith(&ctx, input);
}

const max_total_rows: usize = @intCast(@import("sushi_trellis").policy.NAX_WIDE_JOINED_MAX);

const Sample = struct {
    xfm: *Trunk,
    m: *dsv.Model,
    reqs: []dsv.Request,
    snaps: []const store.Slot,
    slot_count: usize,
    dummy_ids: []const u32,
    vocab: u32,
    n_reqs: usize,
    width: usize,
    use_solo_at_one: bool,
    kv: usize,
    steps: usize,
    verify_on: bool,
    nax_on: bool = false,
    prng: std.Random.DefaultPrng = std.Random.DefaultPrng.init(0xd541),
    verified: usize = 0,
    checked: bool = false,
    dispatches: f64 = 0,
    differing: usize = 0,
    argmax_differing: usize = 0,
    non_finite: usize = 0,
    max_abs_diff: f32 = 0,
    rms_rel_diff: f64 = 0,
    logits_crc: u32 = 0,

    fn totalRows(self: *const Sample) usize {
        return self.n_reqs * self.width;
    }

    fn seedReq(xfm: *Trunk, vocab: u32, kv: usize, req: *dsv.Request, i: usize) !void {
        var prng = std.Random.DefaultPrng.init(0x7541 + i);
        var ids: [2048]u32 = undefined;
        var left = kv;
        while (left > 0) {
            const chunk = ids[0..@min(left, ids.len)];
            for (chunk) |*id| id.* = prng.random().uintLessThan(u32, vocab);
            _ = mlx.mlx_array_free(try solo(xfm, req, chunk));
            left -= chunk.len;
        }
    }

    fn resetToKv(self: *const Sample) !void {
        var rolled = false;
        for (self.reqs[0..self.n_reqs], 0..) |*req, i| {
            if (req.position() == self.kv) continue;
            rolled = true;
            const sc = try dsv.enterForward(self.m, req);
            defer sc.endForward();
            try dsv_snap.rollbackState(self.m, self.snaps[i * self.slot_count ..][0..self.slot_count], self.kv, self.dummy_ids);
        }
        if (rolled) try core.sync();
    }

    fn forward(self: *const Sample, ids: []const u32) !mlx.mlx_array {
        if (self.use_solo_at_one and self.n_reqs == 1 and self.width == 1) {
            return solo(self.xfm, &self.reqs[0], ids[0..1]);
        }
        var segs: [store.max_joined_slots]dsv_fwd.Seg = undefined;
        for (self.reqs[0..self.n_reqs], segs[0..self.n_reqs], 0..) |*req, *sg, i| {
            sg.* = .{ .request = req, .ids = ids[i * self.width ..][0..self.width] };
        }
        const push_nax = if (self.nax_on and self.totalRows() > @as(usize, @intCast(@import("sushi_trellis").project_rows.PROJECT_ROWS_MAX))) self.m.pushRowsLmHeadNax(true) else null;
        defer if (push_nax) |p| p.end();
        return serving.forwardRows(self.xfm, segs[0..self.n_reqs]);
    }

    fn check(self: *Sample, logits: mlx.mlx_array, ids: []const u32) !void {
        try mlx.check(mlx.mlx_array_eval(logits));
        const total_rows = self.totalRows();
        const stride = @as(usize, self.vocab) * @sizeOf(f32);
        if (mlx.mlx_array_dtype(logits) != .float32 or mlx.mlx_array_size(logits) != total_rows * self.vocab) return error.BadLogitShape;
        const raw = mlx.mlx_array_data_uint8(logits) orelse return error.NoLogits;
        const bytes = try std.heap.page_allocator.dupe(u8, raw[0 .. total_rows * stride]);
        defer std.heap.page_allocator.free(bytes);
        self.logits_crc = std.hash.Crc32.hash(bytes);
        self.checked = true;
        if (self.verify_on) {
            var sum_sq_diff: f64 = 0;
            var sum_sq_ref: f64 = 0;
            for (0..self.n_reqs) |i| {
                var req: dsv.Request = .{};
                defer req.deinit();
                try seedReq(self.xfm, self.vocab, self.kv, &req, i);
                for (0..self.width) |k| {
                    const row = i * self.width + k;
                    const one = try solo(self.xfm, &req, ids[row .. row + 1]);
                    defer _ = mlx.mlx_array_free(one);
                    try mlx.check(mlx.mlx_array_eval(one));
                    const want = mlx.mlx_array_data_uint8(one) orelse return error.NoLogits;
                    const wf: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, want[0..stride]));
                    const gf: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, bytes[row * stride ..][0..stride]));
                    var max_d: f32 = 0;
                    var w_idx: usize = 0;
                    var g_idx: usize = 0;
                    for (wf, gf, 0..) |a, b, idx| {
                        if (!std.math.isFinite(a) or !std.math.isFinite(b)) self.non_finite += 1;
                        const d = @abs(a - b);
                        max_d = @max(max_d, d);
                        sum_sq_diff += @as(f64, d) * @as(f64, d);
                        sum_sq_ref += @as(f64, a) * @as(f64, a);
                        if (a > wf[w_idx]) w_idx = idx;
                        if (b > gf[g_idx]) g_idx = idx;
                    }
                    self.max_abs_diff = @max(self.max_abs_diff, max_d);
                    if (w_idx != g_idx) self.argmax_differing += 1;
                    if (!std.mem.eql(u8, want[0..stride], bytes[row * stride ..][0..stride])) {
                        self.differing += 1;
                        if (self.differing == 1) {
                            log.info("[ubench-check] row {d} differs from solo (NAX vs SIMD at >=3 rows): max_abs_diff={e} argmax={d} vs {d} want[0..3]={d:.4},{d:.4},{d:.4} got={d:.4},{d:.4},{d:.4}\n", .{ row, max_d, w_idx, g_idx, wf[0], wf[1], wf[2], gf[0], gf[1], gf[2] });
                        }
                    }
                }
            }
            self.rms_rel_diff = @sqrt(sum_sq_diff) / @max(@sqrt(sum_sq_ref), 1e-6);
            self.verified = total_rows * stride;
        } else {
            self.verified = 0;
        }
    }
};

fn sampleForward(s: *Sample, _: usize) !f64 {
    try s.resetToKv();
    s.prng = std.Random.DefaultPrng.init(0xd541);
    var ids: [max_total_rows]u32 = undefined;
    const total_rows = s.totalRows();
    const start = mlx.engine.stats();
    var clock = @import("../expert_stream/metrics.zig").Clock.init();
    var elapsed: u64 = 0;
    for (0..s.steps) |step| {
        for (ids[0..total_rows]) |*id| id.* = s.prng.random().uintLessThan(u32, s.vocab);
        const out = try s.forward(ids[0..total_rows]);
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        elapsed += clock.lap();
        if (step == 0 and !s.checked) {
            try s.check(out, ids[0..total_rows]);
            _ = clock.lap();
        }
    }
    const steps: f64 = @floatFromInt(s.steps);
    s.dispatches = @as(f64, @floatFromInt(mlx.engine.stats().dispatches - start.dispatches)) / steps;
    return @as(f64, @floatFromInt(elapsed)) / steps;
}

fn profileStages(s: *Sample, label: []const u8) !StageStats {
    try s.resetToKv();
    s.prng = std.Random.DefaultPrng.init(0xd541);
    const prof_steps = @min(s.steps, 10);
    var ids: [max_total_rows]u32 = undefined;
    const total_rows = s.totalRows();
    try core.sync();
    const old_prof = core.setKernelProfHook(true);
    defer _ = core.setKernelProfHook(old_prof);
    core.resetKernelProfile();
    defer core.resetKernelProfile();
    for (0..prof_steps) |_| {
        for (ids[0..total_rows]) |*id| id.* = s.prng.random().uintLessThan(u32, s.vocab);
        const out = try s.forward(ids[0..total_rows]);
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
    }
    try core.sync();
    var st: StageStats = .{};
    const entries = core.kernelProfile();
    for (entries) |k| {
        switch (classifyKernel(k, prof_steps, total_rows)) {
            .attn_kv => {
                st.attn_ns += k.total_ns;
                st.attn_disp += k.dispatches;
            },
            .moe_routed => {
                st.moe_ns += k.total_ns;
                st.moe_disp += k.dispatches;
            },
            .trunk_shared => {
                st.trunk_ns += k.total_ns;
                st.trunk_disp += k.dispatches;
            },
            .lm_head => {
                st.head_ns += k.total_ns;
                st.head_disp += k.dispatches;
            },
            .other => {
                st.other_ns += k.total_ns;
                st.other_disp += k.dispatches;
            },
        }
    }
    const steps_f: f64 = @floatFromInt(prof_steps);
    log.info("[ubench-stage] {s}: total={d:.2}ms (attn_kv={d:.2}/{d}d moe_routed={d:.2}/{d}d trunk_shared={d:.2}/{d}d lm_head={d:.2}/{d}d other={d:.2}/{d}d)\n", .{
        label,
        @as(f64, @floatFromInt(st.totalNs())) / 1e6 / steps_f,
        @as(f64, @floatFromInt(st.attn_ns)) / 1e6 / steps_f,
        st.attn_disp / prof_steps,
        @as(f64, @floatFromInt(st.moe_ns)) / 1e6 / steps_f,
        st.moe_disp / prof_steps,
        @as(f64, @floatFromInt(st.trunk_ns)) / 1e6 / steps_f,
        st.trunk_disp / prof_steps,
        @as(f64, @floatFromInt(st.head_ns)) / 1e6 / steps_f,
        st.head_disp / prof_steps,
        @as(f64, @floatFromInt(st.other_ns)) / 1e6 / steps_f,
        st.other_disp / prof_steps,
    });
    const top_n = @min(entries.len, 12);
    for (entries[0..top_n]) |k| {
        log.info("  kernel {s} [{s}]: {d:.3}ms, {d}d, R={d:.1}MB\n", .{
            k.name,
            @tagName(classifyKernel(k, prof_steps, total_rows)),
            @as(f64, @floatFromInt(k.total_ns)) / 1e6 / steps_f,
            k.dispatches / prof_steps,
            @as(f64, @floatFromInt(k.read_bytes)) / (1024.0 * 1024.0) / steps_f,
        });
    }
    return st;
}

const RunOpts = struct {
    kv: usize,
    stage: bool,
    verify: bool,
    nax: bool,
};

fn parseFlag(run: *const report.Run, key: []const u8, default: bool) !bool {
    const v = run.opt(key) orelse return default;
    if (std.mem.eql(u8, v, "1") or std.mem.eql(u8, v, "true")) return true;
    if (std.mem.eql(u8, v, "0") or std.mem.eql(u8, v, "false")) return false;
    return error.BadOpt;
}

fn parseOpts(run: *const report.Run) !RunOpts {
    const kv = if (run.opt("kv")) |v| try std.fmt.parseUnsigned(usize, v, 10) else 4096;
    if (kv == 0) return error.BadOpt;
    return .{
        .kv = kv,
        .stage = try parseFlag(run, "stage", true),
        .verify = try parseFlag(run, "verify", true),
        .nax = try parseFlag(run, "nax", false),
    };
}

fn runRung(
    run: *report.Run,
    xfm: *Trunk,
    m: *dsv.Model,
    opts: RunOpts,
    n_reqs: usize,
    width: usize,
    use_solo_at_one: bool,
    label: []const u8,
) !void {
    const a = std.heap.page_allocator;
    const steps = run.steps(100);
    if (opts.kv + steps * width + 256 > m.cfg.max_pos) return error.BadOpt;
    const vocab: u32 = @intCast(m.cfg.vocab);
    const slot_count = dsv_snap.slotCount(m);
    const snap_buf = try a.alloc(store.Slot, n_reqs * slot_count);
    @memset(snap_buf, store.nil_slot);
    const dummy_ids = try a.alloc(u32, opts.kv);
    defer a.free(dummy_ids);
    @memset(dummy_ids, 0);

    var reqs: [store.max_joined_slots]dsv.Request = @splat(.{});
    defer for (reqs[0..n_reqs]) |*req| req.deinit();
    defer {
        for (snap_buf) |*sl| dsv_snap.freeSlot(sl);
        a.free(snap_buf);
    }

    for (reqs[0..n_reqs], 0..) |*req, i| {
        try Sample.seedReq(xfm, vocab, opts.kv, req, i);
        const sc = try dsv.enterForward(m, req);
        defer sc.endForward();
        try dsv_moe.pipeDrain(m.pipeCtx());
        const st = &(req.state orelse return error.Dsv41NoLiveState);
        const out_slots = snap_buf[i * slot_count ..][0..slot_count];
        if (st.points != null) {
            try store.captureFixedSlot(st, &m.cfg, dsv.stateStream(m), out_slots);
        } else {
            try dsv_snap.captureStateShared(m, out_slots);
        }
    }

    var sample: Sample = .{
        .xfm = xfm,
        .m = m,
        .reqs = reqs[0..n_reqs],
        .snaps = snap_buf,
        .slot_count = slot_count,
        .dummy_ids = dummy_ids,
        .vocab = vocab,
        .n_reqs = n_reqs,
        .width = width,
        .use_solo_at_one = use_solo_at_one,
        .kv = opts.kv,
        .steps = steps,
        .verify_on = opts.verify,
        .nax_on = opts.nax,
    };
    try run.interleave(label, &sample, sampleForward);
    try run.metric("forward", "dispatches", "", sample.dispatches);
    try run.metric("forward", "solo logit bytes", "B", @floatFromInt(sample.verified));
    try run.metric("forward", "rows differing", "", @floatFromInt(sample.differing));
    try run.metric("forward", "argmax differing", "", @floatFromInt(sample.argmax_differing));
    try run.metric("forward", "max abs diff", "", sample.max_abs_diff);
    try run.metric("forward", "rms rel diff", "", sample.rms_rel_diff);
    try run.metric("forward", "logits CRC32", "", @floatFromInt(sample.logits_crc));
    const total_rows_usize = n_reqs * width;
    if (sample.non_finite > 0) {
        run.invalid(try std.fmt.allocPrint(run.a, "{s}: non-finite logits ({d})", .{ label, sample.non_finite }));
    } else if (total_rows_usize < 3) {
        if (sample.differing > 0) run.invalid(try std.fmt.allocPrint(run.a, "{s}: joined logits differ from solo", .{label}));
    } else if (opts.verify) {
        // At >=3 rows, sharedNaxActive switches the shared expert to NAX matmul2d while 1-row solo runs SIMD GEMV;
        // across 40 layers on random tokens this gives ~0.11-0.15 RMS rel diff (~10x below broken-KV/wrong-token >1.0).
        if (sample.rms_rel_diff > 0.25) {
            run.invalid(try std.fmt.allocPrint(run.a, "{s}: NAX joined logits exceed 25% RMS diff vs solo ({d:.4})", .{ label, sample.rms_rel_diff }));
        }
    }
    const total_rows: f64 = @floatFromInt(total_rows_usize);
    const med_ns = run.lastMedianNs("forward");
    try run.metric("forward", "aggregate", "tok/s", total_rows * 1e9 / med_ns);
    try run.metric("forward", "per-row", "ms/tok", (med_ns / 1e6) / total_rows);
    if (opts.stage) {
        const st = try profileStages(&sample, label);
        const psteps: f64 = @floatFromInt(@min(steps, 10));
        try run.metric("forward", "prof_total", "ms", @as(f64, @floatFromInt(st.totalNs())) / 1e6 / psteps);
        try run.metric("forward", "attn_kv", "ms", @as(f64, @floatFromInt(st.attn_ns)) / 1e6 / psteps);
        try run.metric("forward", "moe_routed", "ms", @as(f64, @floatFromInt(st.moe_ns)) / 1e6 / psteps);
        try run.metric("forward", "trunk_shared", "ms", @as(f64, @floatFromInt(st.trunk_ns)) / 1e6 / psteps);
        try run.metric("forward", "lm_head", "ms", @as(f64, @floatFromInt(st.head_ns)) / 1e6 / psteps);
        try run.metric("forward", "other", "ms", @as(f64, @floatFromInt(st.other_ns)) / 1e6 / psteps);
        try run.metric("forward", "attn_kv disp", "", @as(f64, @floatFromInt(st.attn_disp)) / psteps);
        try run.metric("forward", "moe_routed disp", "", @as(f64, @floatFromInt(st.moe_disp)) / psteps);
        try run.metric("forward", "trunk_shared disp", "", @as(f64, @floatFromInt(st.trunk_disp)) / psteps);
        try run.metric("forward", "lm_head disp", "", @as(f64, @floatFromInt(st.head_disp)) / psteps);
    }
}

fn withLoadedModel(run: *report.Run, comptime body: fn (*report.Run, *Trunk, *dsv.Model, RunOpts) anyerror!void) !void {
    const a = std.heap.page_allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = run.pack.?;
    const opts = try parseOpts(run);
    var cfg = try model_parse.parseConfig(io, a, dir);
    defer cfg.deinit(a);
    const dsv_cfg = @import("dsv41_config.zig");
    if (dsv_cfg.ofPtr(&cfg) == null or !dsv_cfg.ofPtr(&cfg).?.widthExactLayout()) return error.Dsv41RowsNotWidthExact;
    cfg.stream_mtp_head = dsv_cfg.ofPtr(&cfg).?.dspark.block > 0;
    const job = load_cooler.JobTurn.begin(null, &cfg);
    defer job.end();
    const tier = streaming_budget.ramDefaultTierFor(&cfg) orelse return error.Dsv41RowsStreamed;
    var settle: @import("../billing/machine.zig").SettleBudget = .{};
    const budget = load_streaming.ramDefaultFor(io, a, &cfg, dir, tier, false, 0, &settle);
    if (!budget.resident) return error.Dsv41RowsStreamed;
    const plan = try load_streaming.planExpertStreaming(io, a, &cfg, dir, budget.bytes, false);
    if (!plan.cache.resident) return error.Dsv41RowsStreamed;
    streaming_budget.applyStreamingPlan(&cfg, plan, budget.bytes);
    cfg.expert_source_dir = try a.dupe(u8, dir);
    var weights = try model_weights.loadWeightsForConfig(io, a, dir, &cfg, false);
    defer weights.deinit();
    var xfm = try load_weights.initTrunk(io, a, &cfg, &weights);
    defer xfm.deinit();
    const m = @import("dsv41_state.zig").modelOf(&xfm).?;
    if (!m.serves_rows) return error.Dsv41RowsStreamed;
    try body(run, &xfm, m, opts);
}

fn decodeShapeForRows(rows: usize, slot_cap: usize) !struct { n: usize, w: usize } {
    if (rows == 0) return error.Dsv41RowsWidth;
    if (rows <= slot_cap) return .{ .n = rows, .w = 1 };
    const pref_max = @min(@as(usize, 8), slot_cap);
    var n: usize = pref_max;
    while (n >= 2) : (n -= 1) {
        if (rows % n == 0) return .{ .n = n, .w = rows / n };
    }
    var hi: usize = slot_cap;
    while (hi > pref_max) : (hi -= 1) {
        if (rows % hi == 0) return .{ .n = hi, .w = rows / hi };
    }
    return error.Dsv41RowsWidth;
}

fn runDecodeBody(run: *report.Run, xfm: *Trunk, m: *dsv.Model, opts: RunOpts) !void {
    const max_rows = m.maxJoinedRows();
    const slot_cap = @min(max_rows, @import("dsv41_store.zig").max_joined_slots);
    for (run.axis("rows")) |v| {
        const rows = try std.fmt.parseUnsigned(usize, v, 10);
        if (rows == 0 or rows > max_rows) return error.Dsv41RowsWidth;
        const sh = try decodeShapeForRows(rows, slot_cap);
        const label = if (sh.w == 1)
            try std.fmt.allocPrint(run.a, "{d} requests, {d} keys", .{ sh.n, opts.kv })
        else
            try std.fmt.allocPrint(run.a, "{d} rows ({d}x{d}), {d} keys", .{ rows, sh.n, sh.w, opts.kv });
        try runRung(run, xfm, m, opts, sh.n, sh.w, true, label);
    }
}

fn parseShape(v: []const u8) !struct { n: usize, w: usize } {
    const x = std.mem.indexOfScalar(u8, v, 'x') orelse return error.BadOpt;
    const n = try std.fmt.parseUnsigned(usize, v[0..x], 10);
    const w = try std.fmt.parseUnsigned(usize, v[x + 1 ..], 10);
    const max_total: usize = @intCast(@import("sushi_trellis").policy.NAX_WIDE_JOINED_MAX);
    if (n == 0 or w == 0 or n > @import("dsv41_store.zig").max_joined_slots or n * w > max_total) return error.Dsv41RowsWidth;
    return .{ .n = n, .w = w };
}

fn runShapeBody(run: *report.Run, xfm: *Trunk, m: *dsv.Model, opts: RunOpts) !void {
    for (run.axis("shape")) |v| {
        const sh = try parseShape(v);
        if (sh.n * sh.w > m.maxJoinedRows()) return error.Dsv41RowsWidth;
        const label = try std.fmt.allocPrint(run.a, "{d}x{d} ({d} reqs, {d} keys)", .{ sh.n, sh.w, sh.n, opts.kv });
        try runRung(run, xfm, m, opts, sh.n, sh.w, false, label);
    }
}

fn runDecode(run: *report.Run) !void {
    return withLoadedModel(run, runDecodeBody);
}

fn runShape(run: *report.Run) !void {
    return withLoadedModel(run, runShapeBody);
}
