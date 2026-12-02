//! Hy4-Flash joined decode and 16-row shape microbenches (`hy4.joined_decode`, `hy4.joined_shape`).
//! Times resident joined forwards across request counts and `(requests x width)` shapes at exact `[kv, kv + steps)`
//! context invariance, with post-rung kernel stage profiling (`--opt stage=1`) and solo parity verification (`--opt verify=1`).
const std = @import("std");
const mlx = @import("../mlx.zig");
const core = @import("../tensor/core.zig");
const model = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const load_cooler = @import("../model_load/cooler_lifecycle.zig");
const load_streaming = @import("../model_load/streaming.zig");
const load_weights = @import("../model_load/weights.zig");
const streaming_budget = @import("../streaming_budget.zig");
const report = @import("../ubench_report.zig");
const Trunk = @import("../trunk.zig").Trunk;
const GemmScope = @import("sushi_exl3").linear.GemmScope;
const hy4_model = @import("hy4_model.zig");
const hy4_plan = @import("hy4_plan.zig");
const fwd = @import("hy4_forward.zig");

const max_cap: usize = @intCast(@import("sushi_exl3").project_rows.NAX_ROWS_MAX);
const nax_max_abs_tol: f64 = 5.0;
const nax_rms_tol: f64 = 0.25;

pub const joined_decode: report.Bench = .{
    .name = "hy4.joined_decode",
    .scope = .hy4,
    .kind = .pack,
    .what = "resident joined decode on Hy4-Flash with one prefilled state per request, stage breakdown, and solo logit check",
    .unit = .ms,
    .steps = 30,
    .axes = &.{.{ .name = "rows", .values = &.{ "1", "2", "4", "8", "16" } }},
    .arms = &.{"forward"},
    .ref = "forward",
    .opts = &.{
        .{ .name = "kv", .help = "tokens prefilled per request before each sample (default 4096)" },
        .{ .name = "stage", .help = "run untimed post-rung kernel stage profiling pass (1 on, 0 off; default 1)" },
        .{ .name = "verify", .help = "check parity against solo decode (1 on, 0 off; default 1)" },
    },
    .run = runJoinedDecode,
};

pub const joined_shape: report.Bench = .{
    .name = "hy4.joined_shape",
    .scope = .hy4,
    .kind = .pack,
    .what = "resident 16-row joined forwards on Hy4-Flash across request x width shapes (16x1..1x16), isolating per-request vs per-row cost",
    .unit = .ms,
    .steps = 30,
    .axes = &.{.{ .name = "shape", .values = &.{ "16x1", "8x2", "4x4", "2x8", "1x16" }, .numeric = false }},
    .arms = &.{"forward"},
    .ref = "forward",
    .opts = &.{
        .{ .name = "kv", .help = "tokens prefilled per request before each sample (default 4096)" },
        .{ .name = "stage", .help = "run untimed post-rung kernel stage profiling pass (1 on, 0 off; default 1)" },
        .{ .name = "verify", .help = "check parity against solo decode (1 on, 0 off; default 1)" },
    },
    .run = runJoinedShape,
};

const Opts = struct {
    kv: usize,
    stage: bool,
    verify: bool,
};

fn parseFlagOpt(run: *const report.Run, key: []const u8, default: bool) !bool {
    const raw = run.opt(key) orelse return default;
    if (std.mem.eql(u8, raw, "1")) return true;
    if (std.mem.eql(u8, raw, "0")) return false;
    return error.BadOpt;
}

fn parseOpts(run: *const report.Run) !Opts {
    const kv = if (run.opt("kv")) |v| try std.fmt.parseUnsigned(usize, v, 10) else 4096;
    if (kv == 0) return error.BadOpt;
    return .{
        .kv = kv,
        .stage = try parseFlagOpt(run, "stage", true),
        .verify = try parseFlagOpt(run, "verify", true),
    };
}

const ShapeSpec = struct {
    n_reqs: usize,
    width: usize,
    label: []const u8,

    fn totalRows(self: ShapeSpec) usize {
        return self.n_reqs * self.width;
    }
};

fn parseShape(raw: []const u8) !ShapeSpec {
    const x_idx = std.mem.indexOfScalar(u8, raw, 'x') orelse return error.BadShape;
    const n_reqs = try std.fmt.parseUnsigned(usize, raw[0..x_idx], 10);
    const width = try std.fmt.parseUnsigned(usize, raw[x_idx + 1 ..], 10);
    if (n_reqs == 0 or width == 0) return error.BadShape;
    return .{ .n_reqs = n_reqs, .width = width, .label = raw };
}

const PackCtx = struct {
    a: std.mem.Allocator,
    cfg: model.ModelConfig,
    job: load_cooler.JobTurn,
    weights: model_weights.Weights,
    xfm: Trunk,
    m: *hy4_model.Model,
    max_rows: usize,

    fn open(self: *PackCtx, dir: []const u8) !void {
        const a = std.heap.page_allocator;
        const io = std.Io.Threaded.global_single_threaded.io();
        self.a = a;
        self.cfg = try model_parse.parseConfig(io, a, dir);
        errdefer self.cfg.deinit(a);
        if (self.cfg.hy4flash == null) return error.Hy4ConfigMissing;
        self.cfg.stream_mtp_head = false;
        self.job = load_cooler.JobTurn.begin(null, &self.cfg);
        errdefer self.job.end();
        const tier = streaming_budget.ramDefaultTierFor(&self.cfg) orelse return error.Hy4RowsStreamed;
        var settle: @import("../bills_machine.zig").SettleBudget = .{};
        const budget = load_streaming.ramDefaultFor(io, a, &self.cfg, dir, tier, false, 0, &settle);
        if (!budget.resident) return error.Hy4RowsStreamed;
        const plan = try load_streaming.planExpertStreaming(io, a, &self.cfg, dir, budget.bytes, false);
        if (!plan.cache.resident) return error.Hy4RowsStreamed;
        streaming_budget.applyStreamingPlan(&self.cfg, plan, budget.bytes);
        self.cfg.expert_source_dir = try a.dupe(u8, dir);
        self.weights = try model_weights.loadWeightsForConfig(io, a, dir, &self.cfg, false);
        errdefer self.weights.deinit();
        self.xfm = try load_weights.initTrunk(io, a, &self.cfg, &self.weights);
        errdefer self.xfm.deinit();
        self.m = self.xfm.arch_state.hy4flash.model orelse return error.Hy4ModelMissing;
        self.max_rows = @min(@as(usize, @intCast(fwd.joinedRowsMax())), hy4_plan.joinedRows(&self.cfg));
        if (self.max_rows == 0) return error.Hy4RowsStreamed;
    }

    fn deinit(self: *PackCtx) void {
        self.xfm.deinit();
        self.weights.deinit();
        self.job.end();
        self.cfg.deinit(self.a);
    }
};

fn validateContextLimit(max_pos: usize, kv: usize, steps: usize, max_width: usize) !void {
    const step_tokens = std.math.mul(usize, steps, max_width) catch return error.ContextTooLong;
    const with_kv = std.math.add(usize, step_tokens, kv) catch return error.ContextTooLong;
    const total = std.math.add(usize, with_kv, 256) catch return error.ContextTooLong;
    if (total > max_pos) return error.ContextTooLong;
}

const SeededPool = struct {
    m: *hy4_model.Model,
    kv: usize,
    reach: usize,
    count: usize = 0,
    reqs: []hy4_model.Request = &.{},
    pts: []@import("hy4_kv.zig").Point = &.{},

    fn init(m: *hy4_model.Model, n_reqs: usize, kv: usize, reach: usize) !SeededPool {
        const reqs = try m.gpa.alloc(hy4_model.Request, n_reqs);
        errdefer m.gpa.free(reqs);
        const pts = try m.gpa.alloc(@import("hy4_kv.zig").Point, n_reqs);
        errdefer m.gpa.free(pts);
        var pool: SeededPool = .{ .m = m, .kv = kv, .reach = reach, .reqs = reqs, .pts = pts };
        errdefer pool.deinit();
        const vocab: u32 = @intCast(m.config.vocab);
        for (0..n_reqs) |i| {
            pool.reqs[i] = try hy4_model.Request.init(m.gpa, 0);
            pool.count = i + 1;
            const lent = m.lend(&pool.reqs[i]);
            defer lent.end();
            try m.reserveFor(reach);
            try seedRequest(m, vocab, kv, i);
            try mlx.engine.sync();
            pool.pts[i] = try m.point();
        }
        return pool;
    }

    fn deinit(self: *SeededPool) void {
        for (self.reqs[0..self.count]) |*r| r.deinit();
        if (self.reqs.len > 0) self.m.gpa.free(self.reqs);
        if (self.pts.len > 0) self.m.gpa.free(self.pts);
        self.reqs = &.{};
        self.pts = &.{};
        self.count = 0;
    }

    fn restore(self: *SeededPool, n_reqs: usize, for_rows: usize) !void {
        for (0..n_reqs) |i| {
            const lent = self.m.lend(&self.reqs[i]);
            defer lent.end();
            try self.m.rollbackPoint(&self.pts[i], for_rows);
        }
        try mlx.engine.sync();
    }
};

fn seedRequest(m: *hy4_model.Model, vocab: u32, kv: usize, req_idx: usize) !void {
    var prng = std.Random.DefaultPrng.init(0x7541 + req_idx);
    var ids: [2048]u32 = undefined;
    var left = kv;
    while (left > 0) {
        const chunk = ids[0..@min(left, ids.len)];
        for (chunk) |*id| id.* = prng.random().uintLessThan(u32, vocab);
        const scope = try GemmScope.begin();
        defer scope.end();
        if (m.experts) |e| e.beginForward();
        defer if (m.experts) |e| e.finishForward(chunk.len);
        const out = try m.forwardReadout(chunk, .none);
        _ = mlx.mlx_array_free(out);
        left -= chunk.len;
    }
}

fn soloStep(m: *hy4_model.Model, req: *hy4_model.Request, id: u32) !mlx.mlx_array {
    const scope = try GemmScope.begin();
    defer scope.end();
    if (m.experts) |e| e.beginForward();
    defer if (m.experts) |e| e.finishForward(1);
    const lent = m.lend(req);
    defer lent.end();
    return m.forwardReadout(&.{id}, .last);
}

fn forwardShape(m: *hy4_model.Model, reqs: []hy4_model.Request, ids: []const u32, width: usize) !mlx.mlx_array {
    const n_reqs = reqs.len;
    const total = n_reqs * width;
    if (n_reqs == 1) {
        const scope = try GemmScope.begin();
        defer scope.end();
        if (m.experts) |e| e.beginForward();
        defer if (m.experts) |e| e.finishForward(width);
        const lent = m.lend(&reqs[0]);
        defer lent.end();
        return m.forwardReadout(ids[0..width], if (width == 1) .last else .all);
    }
    const scope = try GemmScope.begin();
    defer scope.end();
    if (m.experts) |e| e.beginForward();
    defer if (m.experts) |e| e.finishForward(total);
    const hy4_joined = @import("hy4_joined.zig");
    if (width == 1) {
        var segs: [max_cap]hy4_joined.Seg = undefined;
        for (0..n_reqs) |i| segs[i] = .{ .request = &reqs[i], .id = ids[i] };
        return hy4_joined.extendRows(m, segs[0..n_reqs]);
    }
    var groups: [max_cap]hy4_joined.Group = undefined;
    for (0..n_reqs) |i| groups[i] = .{ .request = &reqs[i], .ids = ids[i * width ..][0..width] };
    return hy4_joined.extendGroups(m, groups[0..n_reqs]);
}

fn fillStepIds(prng: *std.Random.DefaultPrng, vocab: u32, buf: []u32) void {
    for (buf) |*id| id.* = prng.random().uintLessThan(u32, vocab);
}

const Sample = struct {
    pool: *SeededPool,
    vocab: u32,
    n_reqs: usize,
    width: usize,
    steps: usize,
    capture_crc: bool,
    dispatches: f64 = 0,
    logits_crc: u32 = 0,
    has_crc: bool = false,

    fn totalRows(self: *const Sample) usize {
        return self.n_reqs * self.width;
    }
};

fn sampleForward(s: *Sample, _: usize) !f64 {
    const total = s.totalRows();
    try s.pool.restore(s.n_reqs, s.pool.kv + s.steps * s.width);
    var ids: [max_cap]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x4879);
    const start = mlx.engine.stats();
    var clock = @import("../expert_stream/metrics.zig").Clock.init();
    var elapsed: u64 = 0;
    for (0..s.steps) |step| {
        fillStepIds(&prng, s.vocab, ids[0..total]);
        const out = try forwardShape(s.pool.m, s.pool.reqs[0..s.n_reqs], ids[0..total], s.width);
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        elapsed += clock.lap();
        if (step == 0 and s.capture_crc and !s.has_crc) {
            if (mlx.mlx_array_dtype(out) == .float32 and mlx.mlx_array_size(out) == total * s.vocab) {
                if (mlx.mlx_array_data_uint8(out)) |bytes| {
                    s.logits_crc = std.hash.Crc32.hash(bytes[0 .. total * @as(usize, s.vocab) * @sizeOf(f32)]);
                    s.has_crc = true;
                }
            }
            _ = clock.lap();
        }
    }
    const steps_f: f64 = @floatFromInt(s.steps);
    s.dispatches = @as(f64, @floatFromInt(mlx.engine.stats().dispatches - start.dispatches)) / steps_f;
    return @as(f64, @floatFromInt(elapsed)) / steps_f;
}

const VerifyResult = struct {
    bytes: usize = 0,
    rows_differing: usize = 0,
    argmax_differing: usize = 0,
    max_abs_diff: f64 = 0,
    rms_rel_diff: f64 = 0,
    non_finite: bool = false,
    logits_crc: u32 = 0,
};

fn argmaxF32(vals: []const f32) usize {
    var best_idx: usize = 0;
    var best_val: f32 = vals[0];
    for (vals[1..], 1..) |v, idx| {
        if (v > best_val) {
            best_val = v;
            best_idx = idx;
        }
    }
    return best_idx;
}

fn verifyParity(pool: *SeededPool, vocab: u32, n_reqs: usize, width: usize) !VerifyResult {
    const total = n_reqs * width;
    const vocab_usize: usize = @intCast(vocab);
    const stride = vocab_usize * @sizeOf(f32);
    try pool.restore(n_reqs, pool.kv + width);
    var ids: [max_cap]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x4879);
    fillStepIds(&prng, vocab, ids[0..total]);

    const joined = try forwardShape(pool.m, pool.reqs[0..n_reqs], ids[0..total], width);
    defer _ = mlx.mlx_array_free(joined);
    try mlx.check(mlx.mlx_array_eval(joined));
    if (mlx.mlx_array_dtype(joined) != .float32 or mlx.mlx_array_size(joined) != total * vocab_usize) return error.BadLogitShape;
    const got_bytes = mlx.mlx_array_data_uint8(joined) orelse return error.NoLogits;
    const got_copy = try pool.m.gpa.dupe(u8, got_bytes[0 .. total * stride]);
    defer pool.m.gpa.free(got_copy);

    var res: VerifyResult = .{
        .bytes = total * stride,
        .logits_crc = std.hash.Crc32.hash(got_copy),
    };

    try pool.restore(n_reqs, pool.kv + width);
    var sum_sq_diff: f64 = 0;
    var sum_sq_ref: f64 = 0;
    for (0..n_reqs) |i| {
        for (0..width) |k| {
            const row = i * width + k;
            const one = try soloStep(pool.m, &pool.reqs[i], ids[row]);
            defer _ = mlx.mlx_array_free(one);
            try mlx.check(mlx.mlx_array_eval(one));
            if (mlx.mlx_array_dtype(one) != .float32 or mlx.mlx_array_size(one) != vocab_usize) return error.BadLogitShape;
            const want_bytes = mlx.mlx_array_data_uint8(one) orelse return error.NoLogits;
            const got_row_bytes = got_copy[row * stride ..][0..stride];
            if (!std.mem.eql(u8, want_bytes[0..stride], got_row_bytes)) res.rows_differing += 1;

            const want_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, want_bytes[0..stride]));
            const got_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, got_row_bytes));
            if (argmaxF32(want_f32) != argmaxF32(got_f32)) res.argmax_differing += 1;
            for (want_f32, got_f32) |w, g| {
                if (!std.math.isFinite(w) or !std.math.isFinite(g)) {
                    res.non_finite = true;
                    continue;
                }
                const w64: f64 = w;
                const d: f64 = @abs(@as(f64, g) - w64);
                if (d > res.max_abs_diff) res.max_abs_diff = d;
                sum_sq_diff += d * d;
                sum_sq_ref += w64 * w64;
            }
        }
    }
    res.rms_rel_diff = @sqrt(sum_sq_diff) / @max(@sqrt(sum_sq_ref), 1e-6);
    return res;
}

const Stage = enum { attn_kv, moe_routed, trunk_shared, lm_head, other };

const StageTotals = struct {
    attn_kv_ns: u64 = 0,
    moe_routed_ns: u64 = 0,
    trunk_shared_ns: u64 = 0,
    lm_head_ns: u64 = 0,
    other_ns: u64 = 0,

    fn add(self: *StageTotals, st: Stage, ns: u64) void {
        switch (st) {
            .attn_kv => self.attn_kv_ns += ns,
            .moe_routed => self.moe_routed_ns += ns,
            .trunk_shared => self.trunk_shared_ns += ns,
            .lm_head => self.lm_head_ns += ns,
            .other => self.other_ns += ns,
        }
    }
};

fn hasAny(name: []const u8, needles: []const []const u8) bool {
    for (needles) |needle| if (std.mem.indexOf(u8, name, needle) != null) return true;
    return false;
}

fn isLinearKernel(name: []const u8) bool {
    return hasAny(name, &.{
        "sushi_exl3_rows",
        "sushi_hy4_gemv",
        "sushi_hy4_row",
        "sushi_exl3_k4_gemm",
        "gemv",
        "steel_gemm",
        "nax_matmul",
        "matmul",
    });
}

fn classifyStage(k: core.KernelStat, total_rows: usize, vocab: usize) Stage {
    const name = k.name;
    const disp = @max(@as(u64, 1), k.dispatches);
    const read_per_disp = k.read_bytes / disp;
    const write_per_disp = k.write_bytes / disp;
    const rows_per_disp: u64 = @min(total_rows, 8);
    if (isLinearKernel(name) and (write_per_disp >= rows_per_disp * vocab * 2 or read_per_disp >= 85 * 1024 * 1024)) {
        return .lm_head;
    }
    if (hasAny(name, &.{
        "sushi_exl3_down_reduce_shared_trellis",
        "sushi_exl3_down_reduce_gated_shared",
        "sushi_exl3_shared",
        "sushi_hy4_swiglu",
        "hy4_embed_",
        "sushi_hy4_embed",
        "sushi_hy4_engram",
        "sushi_hy4_rms",
        "sushi_hy4_hc",
    })) {
        return .trunk_shared;
    }
    if (hasAny(name, &.{
        "sushi_hy4_route",
        "sushi_moe_router",
        "sushi_hy4_expert_mv",
        "sushi_exl3_rg_",
        "sushi_exl3_fz_",
        "sushi_exl3_pair",
        "sushi_exl3_group",
        "sushi_exl3_down",
        "sushi_exl3_clamped",
        "sushi_exl3_mid",
        "sushi_exl3_indexed",
        "sushi_exl3_k4_",
        "sushi_lane_",
        "sushi_down_lane",
        "sushi_clamped_fold",
        "sushi_gated_fold",
    })) {
        return .moe_routed;
    }
    if (hasAny(name, &.{
        "sushi_hy4_latent",
        "sushi_hy4_steel",
        "sushi_hy4_index",
        "sushi_hy4_ring_keys",
        "sushi_hy4_recalled_rows",
        "sushi_hy4_recall_groups",
        "sushi_hy4_sink_softmax",
        "sushi_hy4_rope",
        "sushi_hy4_attn",
        "sushi_hy4_absorb",
        "sushi_hy4_gated",
        "sushi_hy4_front",
        "rope",
        "sdpa",
    })) {
        return .attn_kv;
    }
    if (isLinearKernel(name)) {
        return .trunk_shared;
    }
    return .other;
}

fn profileStages(pool: *SeededPool, vocab: u32, n_reqs: usize, width: usize) !StageTotals {
    const prof_steps: usize = 1;
    const total = n_reqs * width;
    try pool.restore(n_reqs, pool.kv + prof_steps * width);

    const old_prof = core.kernel_prof_hook;
    core.kernel_prof_hook = true;
    defer core.kernel_prof_hook = old_prof;
    core.resetKernelProfile();
    defer core.resetKernelProfile();

    var ids: [max_cap]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x4879);
    for (0..prof_steps) |_| {
        fillStepIds(&prng, vocab, ids[0..total]);
        const out = try forwardShape(pool.m, pool.reqs[0..n_reqs], ids[0..total], width);
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
    }
    try mlx.engine.sync();

    var totals: StageTotals = .{};
    for (core.kernelProfile()) |k| {
        totals.add(classifyStage(k, total, @intCast(vocab)), k.total_ns);
    }
    return totals;
}

fn runRung(
    run: *report.Run,
    pool: *SeededPool,
    opts: Opts,
    label: []const u8,
    n_reqs: usize,
    width: usize,
    steps: usize,
) !void {
    const vocab: u32 = @intCast(pool.m.config.vocab);
    const total = n_reqs * width;
    var sample: Sample = .{
        .pool = pool,
        .vocab = vocab,
        .n_reqs = n_reqs,
        .width = width,
        .steps = steps,
        .capture_crc = !opts.verify,
    };
    try run.interleave(label, &sample, sampleForward);
    try run.metric("forward", "dispatches", "", sample.dispatches);

    if (opts.verify) {
        const vr = try verifyParity(pool, vocab, n_reqs, width);
        try run.metric("forward", "solo logit bytes", "B", @floatFromInt(vr.bytes));
        try run.metric("forward", "rows differing", "", @floatFromInt(vr.rows_differing));
        try run.metric("forward", "argmax differing", "", @floatFromInt(vr.argmax_differing));
        try run.metric("forward", "max abs diff", "", vr.max_abs_diff);
        try run.metric("forward", "rms rel diff", "", vr.rms_rel_diff);
        try run.metric("forward", "logits CRC32", "", @floatFromInt(vr.logits_crc));
        if (vr.non_finite) {
            run.invalid(try std.fmt.allocPrint(run.a, "{s}: non-finite logits", .{label}));
        } else if (total < 3) {
            if (vr.rows_differing > 0) run.invalid(try std.fmt.allocPrint(run.a, "{s}: joined logits differ from solo", .{label}));
        } else if (vr.max_abs_diff > nax_max_abs_tol or vr.rms_rel_diff > nax_rms_tol) {
            run.invalid(try std.fmt.allocPrint(run.a, "{s}: NAX diff out of bounds (max={d:.4}, rms_rel={d:.4})", .{ label, vr.max_abs_diff, vr.rms_rel_diff }));
        }
    } else if (sample.has_crc) {
        try run.metric("forward", "logits CRC32", "", @floatFromInt(sample.logits_crc));
    }

    if (opts.stage) {
        const st = try profileStages(pool, vocab, n_reqs, width);
        try run.metric("forward", "attn_kv", "ms", @as(f64, @floatFromInt(st.attn_kv_ns)) / 1e6);
        try run.metric("forward", "moe_routed", "ms", @as(f64, @floatFromInt(st.moe_routed_ns)) / 1e6);
        try run.metric("forward", "trunk_shared", "ms", @as(f64, @floatFromInt(st.trunk_shared_ns)) / 1e6);
        try run.metric("forward", "lm_head", "ms", @as(f64, @floatFromInt(st.lm_head_ns)) / 1e6);
        try run.metric("forward", "other", "ms", @as(f64, @floatFromInt(st.other_ns)) / 1e6);
    }

    try run.metric("forward", "aggregate", "tok/s", @as(f64, @floatFromInt(total)) * 1e9 / run.lastMedianNs("forward"));
}

fn runJoinedDecode(run: *report.Run) !void {
    const opts = try parseOpts(run);
    const steps = run.steps(30);
    var ctx: PackCtx = undefined;
    try ctx.open(run.pack.?);
    defer ctx.deinit();

    var max_reqs: usize = 0;
    for (run.axis("rows")) |v| {
        const rows = try std.fmt.parseUnsigned(usize, v, 10);
        if (rows == 0) return error.Hy4RowsWidth;
        if (rows <= ctx.max_rows) max_reqs = @max(max_reqs, rows);
    }
    if (max_reqs == 0) return;

    try validateContextLimit(ctx.m.config.max_pos, opts.kv, steps, 1);
    var pool = try SeededPool.init(ctx.m, max_reqs, opts.kv, opts.kv + steps);
    defer pool.deinit();

    for (run.axis("rows")) |v| {
        const rows = try std.fmt.parseUnsigned(usize, v, 10);
        if (rows > ctx.max_rows) continue;
        const label = try std.fmt.allocPrint(run.a, "{d} requests, {d} keys", .{ rows, opts.kv });
        try runRung(run, &pool, opts, label, rows, 1, steps);
    }
}

fn runJoinedShape(run: *report.Run) !void {
    const opts = try parseOpts(run);
    const steps = run.steps(30);
    var ctx: PackCtx = undefined;
    try ctx.open(run.pack.?);
    defer ctx.deinit();

    var max_reqs: usize = 0;
    var max_width: usize = 0;
    for (run.axis("shape")) |v| {
        const sp = try parseShape(v);
        if (sp.totalRows() > ctx.max_rows) continue;
        max_reqs = @max(max_reqs, sp.n_reqs);
        max_width = @max(max_width, sp.width);
    }
    if (max_reqs == 0) return;

    try validateContextLimit(ctx.m.config.max_pos, opts.kv, steps, max_width);
    var pool = try SeededPool.init(ctx.m, max_reqs, opts.kv, opts.kv + steps * max_width);
    defer pool.deinit();

    for (run.axis("shape")) |v| {
        const sp = try parseShape(v);
        if (sp.totalRows() > ctx.max_rows) continue;
        const label = try std.fmt.allocPrint(run.a, "{s} ({d}x{d}), {d} keys", .{ sp.label, sp.n_reqs, sp.width, opts.kv });
        try runRung(run, &pool, opts, label, sp.n_reqs, sp.width, steps);
    }
}
