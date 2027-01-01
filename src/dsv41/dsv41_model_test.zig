//! DeepSeek-V4.1-Flash model unit and fixture tests (extracted from `dsv41_model.zig`).
const std = @import("std");
const mlx = @import("../tensor.zig");
const arm_trial = @import("../arm_trial.zig");
const cfg_mod = @import("dsv41_config.zig");
const mlx_pages = @import("../tensor_pages.zig");
const sc_mod = @import("dsv41_scope.zig");
const qat_mod = @import("dsv41_qat.zig");
const kernels = @import("dsv41_kernels.zig");
const engram = @import("dsv41_engram.zig");
const source = @import("dsv41_source.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const exl3 = @import("sushi_trellis");
const expert_usage = @import("../expert_usage.zig");
const store_mod = @import("dsv41_store.zig");
const w_mod = @import("dsv41_weights.zig");
const mla = @import("dsv41_mla.zig");
const moe_mod = @import("dsv41_moe.zig");
const dsv41_model = @import("dsv41_model.zig");
const dsv41_forward = @import("dsv41_forward.zig");
const dsv41_snapshot = @import("dsv41_snapshot.zig");
const expectError = @import("../test_expect.zig").expectError;

const A = sc_mod.A;
const S = sc_mod.S;
const Scope = sc_mod.Scope;
const none = sc_mod.none;
const dim = sc_mod.dim;
const ci = sc_mod.ci;

const Rows = store_mod.Rows;
const LState = store_mod.LState;
const State = store_mod.State;
const Slot = store_mod.Slot;
const nil_slot = store_mod.nil_slot;
const arrayBytes = store_mod.arrayBytes;
const stateBytes = store_mod.stateBytes;

const SPAN = w_mod.SPAN;
const NARROW_ROWS = w_mod.NARROW_ROWS;
const pipe_max = w_mod.pipe_max;
const Lin = w_mod.Lin;
const Embed = w_mod.Embed;
const Bank = w_mod.Bank;
const Opts = w_mod.Opts;
const Trace = w_mod.Trace;
const Profile = w_mod.Profile;
const Inflight = w_mod.Inflight;
const InitBatch = w_mod.InitBatch;
const Layer = w_mod.Layer;
const Shared = w_mod.Shared;
const NameBuf = w_mod.NameBuf;
const key = w_mod.key;
const readsAt = w_mod.readsAt;
const submitWith = w_mod.submitWith;
const posArray = w_mod.posArray;
const topkRows = w_mod.topkRows;
const initEngram = w_mod.initEngram;
const initDspark = w_mod.initDspark;
const memoryAudit = w_mod.memoryAudit;

const INDEX_STREAM_TILE = mla.INDEX_STREAM_TILE;
const indexStream = mla.indexStream;
const indexWeights = mla.indexWeights;
const attnCore = mla.attnCore;
const attnQuery = mla.attnQuery;
const attention = mla.attention;
const fusedHeads = mla.fusedHeads;
const packedPicks = mla.packedPicks;
const packedPicksOps = mla.packedPicksOps;
const candidateBlocks = mla.candidateBlocks;
const candidateBlockIds = mla.candidateBlockIds;
const Picks = mla.Picks;
const AttnCase = mla.AttnCase;
const attnCaseData = mla.attnCaseData;
const packedStore = mla.packedStore;
const streamKeys = mla.streamKeys;
const sc_mod_randn = mla.sc_mod_randn;

const router = moe_mod.router;
const gateLogitsWide = moe_mod.gateLogitsWide;
const engramWrite = moe_mod.engramWrite;
const pipeOn = moe_mod.pipeOn;
const streamsExperts = moe_mod.streamsExperts;
const pipeDrain = moe_mod.pipeDrain;

const Model = dsv41_model.Model;
const Request = dsv41_model.Request;
const VisionRows = dsv41_model.VisionRows;
const init = dsv41_model.init;
const newState = dsv41_model.newState;
const ensureState = dsv41_model.ensureState;
const resetState = dsv41_model.resetState;
const setFused = dsv41_model.setFused;
const setAttnNax = dsv41_model.setAttnNax;
const setHcMixNax = dsv41_model.setHcMixNax;
const setIndexNax = dsv41_model.setIndexNax;
const beginPass = dsv41_model.beginPass;
const prefetchEngram = dsv41_model.prefetchEngram;
const imageRows = dsv41_model.imageRows;
const planCed = dsv41_model.planCed;
const cedTail = dsv41_model.cedTail;
const beginPassWith = dsv41_model.beginPassWith;
const passLayer = dsv41_model.passLayer;
const finishPass = dsv41_model.finishPass;
const extendSpan = dsv41_model.extendSpan;
const extendVision = dsv41_model.extendVision;
const extendAhead = dsv41_model.extendAhead;
const extend = dsv41_model.extend;
const extendState = dsv41_forward.extendState;

const Draft = dsv41_forward.Draft;
const draft = dsv41_forward.draft;
const beginVerifyReq = dsv41_forward.beginVerifyReq;
const abortVerifyReq = dsv41_forward.abortVerifyReq;
const finishVerifyJoined = dsv41_forward.finishVerifyJoined;
const verify = dsv41_forward.verify;
const finishVerify = dsv41_forward.finishVerify;

const slotCount = dsv41_snapshot.slotCount;
const captureState = dsv41_snapshot.captureState;
const freeSlot = dsv41_snapshot.freeSlot;
const restoreState = dsv41_snapshot.restoreState;

const testing = std.testing;

const fixture_io = @import("dsv41_fixture_io.zig");
pub const fixtureDir = fixture_io.fixtureDir;
pub const loadFixture = fixture_io.loadFixture;

pub fn tinyModel(dir: []const u8, opts: Opts, s: S) !*Model {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cfg = try cfg_mod.readFile(io, testing.allocator, dir);
    var w = try source.loadResident(io, testing.allocator, dir, .{ .experts = opts.experts, .dspark = opts.dspark });
    defer w.deinit();
    return init(testing.allocator, cfg, &w, dir, s, opts);
}

pub fn hostRows(sc: *Scope, a: A) ![]f32 {
    return testing.allocator.dupe(f32, try sc_mod.hostF32(try sc.astype(a, .float32)));
}

/// Max |a - b| against `tol` times the tensor's peak magnitude (at least 1), and the cosine.
fn compare(label: []const u8, got: []const f32, want: []const f32, tol: f32) !void {
    return compareCos(label, got, want, tol, 0.99999);
}

fn compareCos(label: []const u8, got: []const f32, want: []const f32, tol: f32, min_cos: f64) !void {
    try testing.expectEqual(want.len, got.len);
    var worst: f32 = 0;
    var dot: f64 = 0;
    var ng: f64 = 0;
    var nw: f64 = 0;
    var peak: f32 = 1;
    for (got, want) |a, b| {
        peak = @max(peak, @abs(b));
        worst = @max(worst, @abs(a - b));
        dot += @as(f64, a) * b;
        ng += @as(f64, a) * a;
        nw += @as(f64, b) * b;
    }
    const cos = dot / @sqrt(ng * nw + 1e-30);
    const atol = tol * peak;
    if (worst > atol or cos < min_cos) {
        std.debug.print("{s}: max |diff| {e} (bar {e}), cosine {d:.7} (bar {d:.7})\n", .{ label, worst, atol, cos, min_cos });
        return error.FixtureMismatch;
    }
}

pub const tokens = fixture_io.tokens;

const TINY_S = 40;

fn tinyModelWith(gpa: std.mem.Allocator, dir: []const u8, opts: Opts, s: S) !*Model {
    const io = std.Io.Threaded.global_single_threaded.io();
    const cfg = try cfg_mod.readFile(io, gpa, dir);
    var w = try source.loadResident(io, gpa, dir, .{ .experts = opts.experts, .dspark = opts.dspark });
    defer w.deinit();
    return init(gpa, cfg, &w, dir, s, opts);
}

const HeldModels = struct {
    const SlotState = struct {
        m: *Model,
        qat_on: bool,
        fused: bool,
        attn_f16: bool,
        ced_split: ?usize,
        window: u32,
        attn_nax: bool,
        hc_mix_nax: bool,
        index_nax: bool,
        attn_epilogue: bool,

        fn reset(self: *const SlotState) void {
            const m = self.m;
            m.trace = null;
            m.tap = null;
            m.qat_on = self.qat_on;
            m.fused = self.fused;
            m.attn_f16 = self.attn_f16;
            m.ced_split = self.ced_split;
            m.cfg.window = self.window;
            m.attn_nax = self.attn_nax;
            m.hc_mix_nax = self.hc_mix_nax;
            m.index_nax = self.index_nax;
            m.attn_epilogue = self.attn_epilogue;
            m.index_stream_tile = INDEX_STREAM_TILE;
            m.lazy_head = true;
            resetState(m);
        }
    };

    cpu: ?S = null,
    tiny_cpu_f32: ?SlotState = null,
    tiny_cpu_f32_dspark: ?SlotState = null,
    tiny_gpu_f32: ?SlotState = null,
    tiny_gpu_f32_dspark: ?SlotState = null,
    tiny_gpu_bf16: ?SlotState = null,
    tiny_gpu_bf16_dspark: ?SlotState = null,
    epi_gpu_bf16: ?SlotState = null,
    vision_cpu_f32: ?SlotState = null,
    vision_image_id: u32 = 0,

    var current: HeldModels = .{};

    fn rest(_: *std.Io.Writer) bool {
        inline for (.{ "tiny_cpu_f32", "tiny_cpu_f32_dspark", "tiny_gpu_f32", "tiny_gpu_f32_dspark", "tiny_gpu_bf16", "tiny_gpu_bf16_dspark", "epi_gpu_bf16", "vision_cpu_f32" }) |field| {
            if (@field(current, field)) |*st| st.reset();
        }
        return false;
    }

    fn close(_: *std.Io.Writer) bool {
        inline for (.{ "vision_cpu_f32", "epi_gpu_bf16", "tiny_gpu_bf16_dspark", "tiny_gpu_bf16", "tiny_gpu_f32_dspark", "tiny_gpu_f32", "tiny_cpu_f32_dspark", "tiny_cpu_f32" }) |field| {
            if (@field(current, field)) |st| {
                st.m.deinit();
                @field(current, field) = null;
            }
        }
        if (current.cpu) |cs| {
            _ = mlx.mlx_stream_free(cs);
            current.cpu = null;
        }
        @import("../test_rest.zig").held = .{};
        return false;
    }

    fn anyOpen() bool {
        return current.tiny_cpu_f32 != null or current.tiny_cpu_f32_dspark != null or current.tiny_gpu_f32 != null or current.tiny_gpu_f32_dspark != null or current.tiny_gpu_bf16 != null or current.tiny_gpu_bf16_dspark != null or current.epi_gpu_bf16 != null or current.vision_cpu_f32 != null;
    }

    fn cpuStream() S {
        if (current.cpu) |cs| return cs;
        const cs = mlx.engine.stream();
        current.cpu = cs;
        return cs;
    }

    fn open(slot: *?SlotState, dir: []const u8, opts: Opts, s: S, fused: bool) !*Model {
        if (slot.*) |*st| {
            st.reset();
            return st.m;
        }
        const test_rest = @import("../test_rest.zig");
        if (!anyOpen()) test_rest.releaseHeld();
        const m = try tinyModelWith(std.heap.smp_allocator, dir, opts, s);
        m.fused = fused;
        slot.* = .{
            .m = m,
            .qat_on = m.qat_on,
            .fused = m.fused,
            .attn_f16 = m.attn_f16,
            .ced_split = m.ced_split,
            .window = m.cfg.window,
            .attn_nax = m.attn_nax,
            .hc_mix_nax = m.hc_mix_nax,
            .index_nax = m.index_nax,
            .attn_epilogue = m.attn_epilogue,
        };
        test_rest.held = .{ .holds = 0, .warm_skipped = 0, .rest = rest, .close = close };
        return m;
    }

    fn tinyCpuF32() !*Model {
        return open(&current.tiny_cpu_f32, try fixtureDir(), .{ .act = .float32, .qat = false, .dspark = false }, cpuStream(), false);
    }

    fn tinyCpuF32Dspark() !*Model {
        return open(&current.tiny_cpu_f32_dspark, try fixtureDir(), .{ .act = .float32, .qat = false, .dspark = true }, cpuStream(), false);
    }

    fn tinyGpuF32() !*Model {
        return open(&current.tiny_gpu_f32, try fixtureDir(), .{ .act = .float32, .qat = false, .dspark = false }, mlx.gpuStream(), true);
    }

    fn tinyGpuF32Dspark() !*Model {
        return open(&current.tiny_gpu_f32_dspark, try fixtureDir(), .{ .act = .float32, .qat = false, .dspark = true }, mlx.gpuStream(), true);
    }

    fn tinyGpuBf16() !*Model {
        return open(&current.tiny_gpu_bf16, try fixtureDir(), .{ .act = .bfloat16, .qat = true, .dspark = false }, mlx.gpuStream(), true);
    }

    fn tinyGpuBf16Dspark() !*Model {
        return open(&current.tiny_gpu_bf16_dspark, try fixtureDir(), .{ .act = .bfloat16, .qat = true, .dspark = true }, mlx.gpuStream(), true);
    }

    fn epiGpuBf16() !*Model {
        return open(&current.epi_gpu_bf16, try epiFixtureDir(), .{ .act = .bfloat16, .qat = true, .dspark = false }, mlx.gpuStream(), true);
    }

    fn visionCpuF32() !struct { m: *Model, image_id: u32 } {
        if (current.vision_cpu_f32) |*st| {
            st.reset();
            return .{ .m = st.m, .image_id = current.vision_image_id };
        }
        const test_rest = @import("../test_rest.zig");
        if (!anyOpen()) test_rest.releaseHeld();
        const m = try tinyModelWith(std.heap.smp_allocator, try fixtureDir(), .{ .act = .float32, .qat = false }, cpuStream());
        errdefer m.deinit();
        m.fused = false;
        const image_id: u32 = m.cfg.vocab - 1;
        m.cfg.image_token_id = image_id;
        for (m.layers[0..m.cfg.layers]) |*ly| {
            const bias = try sc_mod.hostF32(ly.gate_bias);
            const shifted = try testing.allocator.alloc(f32, bias.len);
            defer testing.allocator.free(shifted);
            for (bias, shifted, 0..) |b, *o, e| o.* = b + (if (e % 2 == 0) @as(f32, 6) else -6);
            var lc = m.loadCtx();
            ly.gate_bias_vl = try lc.own(mlx.mlx_array_new_data(shifted.ptr, &[_]c_int{ 1, ci(bias.len) }, 2, .float32));
        }
        current.vision_cpu_f32 = .{
            .m = m,
            .qat_on = m.qat_on,
            .fused = m.fused,
            .attn_f16 = m.attn_f16,
            .ced_split = m.ced_split,
            .window = m.cfg.window,
            .attn_nax = m.attn_nax,
            .hc_mix_nax = m.hc_mix_nax,
            .index_nax = m.index_nax,
            .attn_epilogue = m.attn_epilogue,
        };
        current.vision_image_id = image_id;
        test_rest.held = .{ .holds = 0, .warm_skipped = 0, .rest = rest, .close = close };
        return .{ .m = m, .image_id = image_id };
    }
};

fn evalBatch(arrs: []const A) !void {
    if (arrs.len == 0) return;
    const vec = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
}

test "dsv41 rows: a load that joins requests as rows steps one row on the exact arm, drafter or not, and joins rows only as wide as stay exact" {
    var m: Model = undefined;
    m.dspark = null;
    m.lookup_spec = false;
    m.dspark_exact = true;
    m.serves_rows = false;
    m.rows_lm_head_nax = null;
    try testing.expect(!m.rowsOf(.step).exact);
    m.serves_rows = true;
    try testing.expect(m.rowsOf(.step).exact);
    try testing.expect(m.rowsOf(.rows).exact and m.rowsOf(.rows).wide);
    try testing.expect(!m.rowsOf(.rows).lm_head_nax and !m.rowsOf(.verify).lm_head_nax);
    try testing.expect(!m.rowsOf(.step).lm_head_nax_all and !m.rowsOf(.verify).lm_head_nax_all and !m.rowsOf(.rows).lm_head_nax_all);
    {
        const push = m.pushRowsLmHeadNax(true);
        defer push.end();
        try testing.expect(m.rowsOf(.rows).lm_head_nax and !m.rowsOf(.verify).lm_head_nax);
    }
    try testing.expect(!m.rowsOf(.rows).lm_head_nax);
    m.dspark_exact = false;
    try testing.expect(m.rowsOf(.rows).exact and m.rowsOf(.step).exact);
    try testing.expect(m.rowsOf(.rows).lm_head_nax and !m.rowsOf(.verify).lm_head_nax);
    m.dspark_exact = true;
    m.dspark = std.mem.zeroes(w_mod.DsparkW);
    try testing.expect(m.rowsOf(.step).lm_head_nax_all and m.rowsOf(.verify).lm_head_nax_all and m.rowsOf(.rows).lm_head_nax_all);
    const want_joined: usize = if (exl3.kernels.gemmNaxOn())
        w_mod.JOINED_NARROW_ROWS
    else
        @intCast(exl3.project_rows.rowsMax(.{ .exact = true, .wide = true }));
    try testing.expectEqual(want_joined, m.maxJoinedRows());
}

test "dsv41 fixture: prefill matches DeepSeek's reference in f32 with the QAT round trips off, whole and in chunks (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const want = try hostRows(&sc, fx.get("logits_full").?);
    defer testing.allocator.free(want);
    // The GPU's f32 matmul keeps about 11 bits: the tight bar runs on the CPU stream, which is exact.
    w_mod.shared().exact_matmul = true;
    defer w_mod.shared().exact_matmul = false;
    const m = try HeldModels.tinyCpuF32();
    var trace: Trace = .{ .gpa = testing.allocator };
    defer trace.deinit();
    m.trace = &trace;
    defer m.trace = null;
    {
        const logits = try extendSpan(m, ids, .all, 64);
        defer _ = mlx.mlx_array_free(logits);
        // the ladder, in the order the reference computes it: the first name to disagree is the bug
        for (trace.items.items) |it| {
            if (std.mem.startsWith(u8, it.name, "sa_") and !std.mem.endsWith(u8, it.name, "_0")) continue;
            if (std.mem.startsWith(u8, it.name, "hc_") or std.mem.startsWith(u8, it.name, "attn_in")) {
                if (!std.mem.endsWith(u8, it.name, "_0")) continue;
            }
            const ref = fx.get(it.name) orelse continue;
            const got = try hostRows(&sc, it.arr);
            defer testing.allocator.free(got);
            const want_ref = try hostRows(&sc, ref);
            defer testing.allocator.free(want_ref);
            try compare(it.name, got, want_ref, 1e-4);
        }
        const got = try hostRows(&sc, logits);
        defer testing.allocator.free(got);
        try compare("logits_full", got, want, 2e-3);
    }
    m.trace = null;
    resetState(m);
    // 13-row chunks (an odd split, not a multiple of the ratio) and 5-row spans
    var done: usize = 0;
    var all: std.ArrayList(f32) = .empty;
    defer all.deinit(testing.allocator);
    while (done < ids.len) {
        const n = @min(13, ids.len - done);
        const logits = try extendSpan(m, ids[done..][0..n], .all, 5);
        defer _ = mlx.mlx_array_free(logits);
        const got = try hostRows(&sc, logits);
        defer testing.allocator.free(got);
        try all.appendSlice(testing.allocator, got);
        done += n;
    }
    try compare("logits_chunked", all.items, want, 2e-3);
}

test "dsv41 fixture: decode one token at a time after a prefill matches the reference (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const want = try hostRows(&sc, fx.get("logits_decode").?);
    defer testing.allocator.free(want);
    // The GPU's f32 matmul keeps about 11 bits: the tight bar runs on the CPU stream, which is exact.
    w_mod.shared().exact_matmul = true;
    defer w_mod.shared().exact_matmul = false;
    const m = try HeldModels.tinyCpuF32();
    // The reference runs every layer over every row; CED runs the decoder over the last window only.
    m.ced_split = null;
    const pre = try extend(m, ids[0..TINY_S], .last);
    _ = mlx.mlx_array_free(pre);
    const vocab = m.head.outDim();
    for (ids[TINY_S..], 0..) |t, i| {
        const logits = try extend(m, &.{t}, .last);
        defer _ = mlx.mlx_array_free(logits);
        const got = try hostRows(&sc, logits);
        defer testing.allocator.free(got);
        try compare("logits_decode", got, want[i * vocab ..][0..vocab], 2e-3);
    }
}

test "dsv41 fixture: with the QAT round trips on, the layers up to the first rounding flip match the reference (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    w_mod.shared().exact_matmul = true;
    defer w_mod.shared().exact_matmul = false;
    const m = try HeldModels.tinyCpuF32();
    m.qat_on = true;
    var trace: Trace = .{ .gpa = testing.allocator };
    defer trace.deinit();
    m.trace = &trace;
    defer m.trace = null;
    const logits = try extendSpan(m, ids, .all, 64);
    defer _ = mlx.mlx_array_free(logits);
    // A quantizer step is a jump: an input within an ulp of a midpoint lands on the other side, so
    // only the first layers are held tight and the logits to a cosine.
    for (trace.items.items) |it| {
        const layer = std.fmt.parseInt(usize, it.name[std.mem.lastIndexOfScalar(u8, it.name, '_').? + 1 ..], 10) catch continue;
        if (layer > 1 or !(std.mem.startsWith(u8, it.name, "attn_") or std.mem.startsWith(u8, it.name, "ffn_") or std.mem.startsWith(u8, it.name, "stream_"))) continue;
        const ref = fx.get(it.name) orelse continue;
        const got = try hostRows(&sc, it.arr);
        defer testing.allocator.free(got);
        const want_ref = try hostRows(&sc, ref);
        defer testing.allocator.free(want_ref);
        try compare(it.name, got, want_ref, 1e-3);
    }
    const got = try hostRows(&sc, logits);
    defer testing.allocator.free(got);
    const want = try hostRows(&sc, fx.get("logits_full").?);
    defer testing.allocator.free(want);
    var dot: f64 = 0;
    var ng: f64 = 0;
    var nw: f64 = 0;
    for (got, want) |a, b| {
        dot += @as(f64, a) * b;
        ng += @as(f64, a) * a;
        nw += @as(f64, b) * b;
    }
    const cos = dot / @sqrt(ng * nw);
    if (cos < 0.99) {
        std.debug.print("logits_full: cosine {d:.5}\n", .{cos});
        return error.FixtureMismatch;
    }
}

/// The fused arm's traces of layers 0 to 2 against the reference's: before a routing near-tie can flip an expert,
/// the GPU's f32 matmul noise is all that separates them. On TF32 tiles (MLX's first reading holds for the process) a
/// product keeps 10 mantissa bits of each operand, and by layer 2 MLX's own op chain lands 7 units of 2^-10 off.
fn expectTracesMatchFixture(sc: *Scope, got: *const Trace, fx: *model_weights.Weights) !void {
    const tol: f32 = if ((try @import("../tensor/matmul.zig").gpu()).tf32) 16.0 / 1024.0 else 4e-3;
    const Pair = struct { name: []const u8, a: A, b: A };
    var pairs: std.ArrayList(Pair) = .empty;
    defer pairs.deinit(testing.allocator);
    var batch: std.ArrayList(A) = .empty;
    defer batch.deinit(testing.allocator);
    for (got.items.items) |it| {
        const layer = std.fmt.parseInt(usize, it.name[std.mem.lastIndexOfScalar(u8, it.name, '_').? + 1 ..], 10) catch continue;
        if (layer > 2 or !(std.mem.startsWith(u8, it.name, "attn_") or std.mem.startsWith(u8, it.name, "ffn_") or std.mem.startsWith(u8, it.name, "stream_"))) continue;
        if (std.mem.startsWith(u8, it.name, "attn_in") and layer != 0) continue;
        const ref = fx.get(it.name) orelse continue;
        const af = try sc.astype(it.arr, .float32);
        const bf = try sc.astype(ref, .float32);
        try pairs.append(testing.allocator, .{ .name = it.name, .a = af, .b = bf });
        try batch.append(testing.allocator, af);
        try batch.append(testing.allocator, bf);
    }
    try evalBatch(batch.items);
    for (pairs.items) |p| {
        // An error of the bar's size leaves this cosine.
        try compareCos(p.name, try sc_mod.hostF32(p.a), try sc_mod.hostF32(p.b), tol, @min(0.99999, 1 - tol * tol / 2));
    }
    try testing.expect(pairs.items.len > 0);
}

/// Past a routing near-tie the GPU breaks the other way, the logits hold only their direction.
fn expectSameDirection(label: []const u8, got: []const f32, want: []const f32) !void {
    try testing.expectEqual(want.len, got.len);
    var dot: f64 = 0;
    var ng: f64 = 0;
    var nw: f64 = 0;
    for (got, want) |a, b| {
        dot += @as(f64, a) * b;
        ng += @as(f64, a) * a;
        nw += @as(f64, b) * b;
    }
    const cos = dot / @sqrt(ng * nw);
    if (cos < 0.99) {
        std.debug.print("{s}: cosine {d:.5}\n", .{ label, cos });
        return error.FixtureMismatch;
    }
}

test "dsv41 fused: decode with the kernels on the GPU in f32 holds DeepSeek's reference (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const want = try hostRows(&sc, fx.get("logits_decode").?);
    defer testing.allocator.free(want);
    const m = try HeldModels.tinyGpuF32();
    try testing.expect(m.fused);
    // The reference runs every layer over every row; CED runs the decoder over the last window only.
    m.ced_split = null;
    _ = mlx.mlx_array_free(try extend(m, ids[0..TINY_S], .last));
    var got: std.ArrayList(f32) = .empty;
    defer got.deinit(testing.allocator);
    for (ids[TINY_S..]) |t| {
        const logits = try extend(m, &.{t}, .last);
        defer _ = mlx.mlx_array_free(logits);
        try got.appendSlice(testing.allocator, try sc_mod.hostF32(logits));
    }
    try expectSameDirection("logits_decode", got.items, want);
}

test "dsv41 fused: prefill with the kernels on the GPU in f32 holds DeepSeek's reference (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const want = try hostRows(&sc, fx.get("logits_full").?);
    defer testing.allocator.free(want);
    const m = try HeldModels.tinyGpuF32();
    try testing.expect(m.fused);
    var trace: Trace = .{ .gpa = testing.allocator };
    defer trace.deinit();
    m.trace = &trace;
    const lg = try extendSpan(m, ids, .all, 64);
    m.trace = null;
    defer _ = mlx.mlx_array_free(lg);
    const got = try hostRows(&sc, lg);
    defer testing.allocator.free(got);
    try expectTracesMatchFixture(&sc, &trace, &fx);
    try expectSameDirection("logits_full", got, want);
}

test "dsv41 decode: a pass builds each position and group-count array once, not once per layer (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const m = try HeldModels.tinyGpuBf16();
    m.qat_on = false;
    _ = mlx.mlx_array_free(try extend(m, ids[0..TINY_S], .last));
    // One position array, the group counts of each index layer's ratio, and a compressor's group positions.
    const distinct = 4;
    try testing.expect(m.cfg.layers > distinct);
    for (ids[TINY_S..@min(ids.len, TINY_S + 6)]) |t| {
        const before = w_mod.shared().index_arrays_built.load(.monotonic);
        _ = mlx.mlx_array_free(try extend(m, &.{t}, .last));
        try testing.expect(w_mod.shared().index_arrays_built.load(.monotonic) - before <= distinct);
    }
}

test "dsv41 loader: the composed diagnostic turns the fused kernels off and says so (DSV41_TINY)" {
    try mlx.requireGpu();
    const m = try HeldModels.tinyGpuF32();
    try testing.expect(m.fused);
    setFused(m, true);
    try testing.expect(!m.fused);
    setFused(m, false);
    try testing.expect(m.fused);
}

test "dsv41 fused: the f16 attention arm gives the f32 chain's first-layer heads to bf16 ulps (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const m = try HeldModels.tinyGpuBf16();
    m.qat_on = false;
    var tr: [2]Trace = .{ .{ .gpa = testing.allocator }, .{ .gpa = testing.allocator } };
    defer for (&tr) |*t| t.deinit();
    for ([_]bool{ false, true }, 0..) |f16_arm, k| {
        resetState(m);
        m.attn_f16 = f16_arm;
        m.trace = &tr[k];
        const lg = try extendSpan(m, ids[0..TINY_S], .all, 16);
        _ = mlx.mlx_array_free(lg);
    }
    m.trace = null;
    // Later layers drift apart through bf16 routing near-ties; the first layer is the wiring check.
    const a = try hostRows(&sc, tr[0].get("sa_o_0").?);
    defer testing.allocator.free(a);
    const b = try hostRows(&sc, tr[1].get("sa_o_0").?);
    defer testing.allocator.free(b);
    try compare("sa_o_0", b, a, 1.0 / 64.0);
}

// ── DSpark: the drafter's heads against the reference, and a verify round's rollback ──

fn argmaxRow(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |v, i| if (v > row[best]) {
        best = i;
    };
    return @intCast(best);
}

/// A model over the tiny pack prefilled with `ids[0..n]`; the logits of its last row.
fn prefilledTiny(dir: []const u8, ids: []const u32, n: usize, s: S, fused: bool, last: *[]f32) !*Model {
    const m = try tinyModel(dir, .{ .act = .float32, .qat = false, .dspark = true }, s);
    errdefer m.deinit();
    m.fused = fused;
    const lg = try extend(m, ids[0..n], .last);
    defer _ = mlx.mlx_array_free(lg);
    last.* = try testing.allocator.dupe(f32, try sc_mod.hostF32(lg));
    return m;
}

test "dsv41 DSpark: a verify round keeps exactly its accepted prefix, whatever the count, and the next steps follow serial decode (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const cpu = HeldModels.cpuStream();
    var sc = Scope.plain(testing.allocator, cpu);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    w_mod.shared().exact_matmul = true;
    defer w_mod.shared().exact_matmul = false;
    const P = TINY_S - 5; // an odd pooling-group boundary against the ratio-2 layers
    const m = try HeldModels.tinyCpuF32Dspark();
    const B = m.cfg.dspark.block;
    const V = m.cfg.vocab;
    const lg0 = try extend(m, ids[0..P], .last);
    defer _ = mlx.mlx_array_free(lg0);
    const first = try testing.allocator.dupe(f32, try sc_mod.hostF32(lg0));
    defer testing.allocator.free(first);
    // the serial continuation: greedy tokens and the logits that picked them
    const G = 2 * B + 5;
    var chain: [24]u32 = undefined;
    var chain_logits: [24][]f32 = undefined;
    var made: usize = 0;
    defer for (chain_logits[0..made]) |l| testing.allocator.free(l);
    chain[0] = argmaxRow(first);
    for (0..G - 1) |i| {
        const lg = try extend(m, chain[i .. i + 1], .last);
        defer _ = mlx.mlx_array_free(lg);
        chain_logits[i] = try testing.allocator.dupe(f32, try sc_mod.hostF32(lg));
        made = i + 1;
        chain[i + 1] = argmaxRow(chain_logits[i]);
    }

    // Every draft rejected and every draft kept: a count between takes the same rollback.
    for ([_]usize{ 0, B }) |accept| {
        resetState(m);
        _ = mlx.mlx_array_free(try extend(m, ids[0..P], .last));
        // [t1, the next `accept` serial tokens, then a token the trunk will not pick]
        var round: [16]u32 = undefined;
        round[0] = chain[0];
        for (0..B) |k| round[1 + k] = if (k < accept) chain[1 + k] else (chain[1 + k] + 1) % @as(u32, @intCast(V));
        const vl = try verify(m, round[0 .. B + 1]);
        defer _ = mlx.mlx_array_free(vl);
        const rows = try sc_mod.hostF32(vl);
        var accepted: usize = 0;
        while (accepted < B and argmaxRow(rows[accepted * V ..][0..V]) == round[1 + accepted]) accepted += 1;
        try testing.expectEqual(accept, accepted);
        try finishVerify(m, accepted);
        try testing.expectEqual(P + 1 + accepted, (try ensureState(m)).n);
        // the rolled-back model decodes on as serial does
        for (accepted + 1..accepted + 3) |i| {
            const lg = try extend(m, chain[i .. i + 1], .last);
            defer _ = mlx.mlx_array_free(lg);
            try compare("rolled-back decode", try sc_mod.hostF32(lg), chain_logits[i], 2e-3);
        }
        // and a second round over the rolled-back state agrees too
        const at = accepted + 3;
        var round2: [16]u32 = undefined;
        round2[0] = chain[at];
        for (0..B) |k| round2[1 + k] = chain[at + 1 + k];
        const vl2 = try verify(m, round2[0 .. B + 1]);
        defer _ = mlx.mlx_array_free(vl2);
        const rows2 = try sc_mod.hostF32(vl2);
        for (0..B + 1) |k| try compare("second round row", rows2[k * V ..][0..V], chain_logits[at + k], 2e-3);
        try finishVerify(m, B);
    }
}

test "dsv41 DSpark: after a rollback the next draft is the serial model's draft (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const cpu = HeldModels.cpuStream();
    var sc = Scope.plain(testing.allocator, cpu);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    w_mod.shared().exact_matmul = true;
    defer w_mod.shared().exact_matmul = false;
    const P = TINY_S - 3;
    const spec = try HeldModels.tinyCpuF32Dspark();
    const lg0 = try extend(spec, ids[0..P], .last);
    defer _ = mlx.mlx_array_free(lg0);
    const l0 = try testing.allocator.dupe(f32, try sc_mod.hostF32(lg0));
    defer testing.allocator.free(l0);
    var l1: []f32 = undefined;
    const serial = try prefilledTiny(dir, ids, P, cpu, false, &l1);
    defer serial.deinit();
    defer testing.allocator.free(l1);
    const B = spec.cfg.dspark.block;
    const V = spec.cfg.vocab;
    // three rounds with real drafts, the serial model walking the committed tokens one at a time
    var t1 = argmaxRow(l0);
    for (0..3) |_| {
        var d = try draft(spec, t1, false);
        defer d.deinit();
        const vl = try verify(spec, d.ids[0 .. B + 1]);
        defer _ = mlx.mlx_array_free(vl);
        const rows = try sc_mod.hostF32(vl);
        var accepted: usize = 0;
        while (accepted < B and argmaxRow(rows[accepted * V ..][0..V]) == d.ids[1 + accepted]) accepted += 1;
        const next = argmaxRow(rows[accepted * V ..][0..V]);
        try finishVerify(spec, accepted);
        for (d.ids[0 .. accepted + 1]) |tok| {
            const lg = try extend(serial, &.{tok}, .last);
            _ = mlx.mlx_array_free(lg);
        }
        var want = try draft(serial, next, true);
        defer want.deinit();
        var got = try draft(spec, next, true);
        defer got.deinit();
        try testing.expectEqualSlices(u32, want.ids, got.ids);
        try compare("draft after rollback", got.logits, want.logits, 2e-3);
        t1 = next;
    }
}

fn expectDraftsEqual(want: Draft, got: Draft) !void {
    try testing.expectEqualSlices(u32, want.ids, got.ids);
    try testing.expectEqualSlices(f32, want.logits, got.logits);
    try testing.expectEqualSlices(f32, want.conf, got.conf);
}

test "dsv41 DSpark: a one-row verify round opens no verify and leaves the rings for the next pass (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const P = TINY_S - 5;
    const one = try HeldModels.tinyGpuF32Dspark();
    const lg1 = try extend(one, ids[0..P], .last);
    defer _ = mlx.mlx_array_free(lg1);
    const l1 = try testing.allocator.dupe(f32, try sc_mod.hostF32(lg1));
    defer testing.allocator.free(l1);
    var t = argmaxRow(l1);
    for (0..6) |i| {
        const got = try verify(one, &.{t});
        defer _ = mlx.mlx_array_free(got);
        const st = try ensureState(one);
        try testing.expect(st.verify == null);
        try finishVerify(one, 0);
        try testing.expectEqual(P + i + 1, st.n);
        t = argmaxRow(try sc_mod.hostF32(got));
    }
    var d = try draft(one, t, true);
    defer d.deinit();
    try expectError(error.Dsv41NoVerify, finishVerify(one, 1));
}

test "dsv41 DSpark: a verify round waits on neither its head, its main rows nor a rolled-back group, and gives the waited round's rows, drafts and steps (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const P = TINY_S - 5;
    const lazy = try HeldModels.tinyGpuF32Dspark();
    const lg0 = try extend(lazy, ids[0..P], .last);
    defer _ = mlx.mlx_array_free(lg0);
    const l0 = try testing.allocator.dupe(f32, try sc_mod.hostF32(lg0));
    defer testing.allocator.free(l0);
    var l1: []f32 = undefined;
    const waited = try prefilledTiny(dir, ids, P, mlx.gpuStream(), true, &l1);
    defer waited.deinit();
    defer testing.allocator.free(l1);
    waited.lazy_head = false;
    const B = lazy.cfg.dspark.block;
    const V = lazy.cfg.vocab;
    var t1 = argmaxRow(l0);
    var rejected: usize = 0;
    var kept_groups: usize = 0;
    for (0..6) |round| {
        var want = try draft(waited, t1, true);
        defer want.deinit();
        var got = try draft(lazy, t1, true);
        defer got.deinit();
        try expectDraftsEqual(want, got);
        var chunk: [16]u32 = undefined;
        @memcpy(chunk[0 .. B + 1], got.ids[0 .. B + 1]);
        if (round % 2 == 1) chunk[B] = (chunk[B] + 1) % @as(u32, @intCast(V));

        const head0, const state0 = .{ readsAt(.head), readsAt(.state) };
        const vl = try verify(lazy, chunk[0 .. B + 1]);
        defer _ = mlx.mlx_array_free(vl);
        try testing.expectEqual(head0, readsAt(.head));
        try testing.expectEqual(state0, readsAt(.state));
        const ve = try verify(waited, chunk[0 .. B + 1]);
        defer _ = mlx.mlx_array_free(ve);
        try testing.expectEqual(head0 + 1, readsAt(.head));
        const rows = try sc_mod.hostF32(vl);
        try testing.expectEqualSlices(f32, try sc_mod.hostF32(ve), rows);

        var accepted: usize = 0;
        while (accepted < B and argmaxRow(rows[accepted * V ..][0..V]) == chunk[1 + accepted]) accepted += 1;
        const state1 = readsAt(.state);
        try finishVerify(lazy, accepted);
        try testing.expectEqual(state1, readsAt(.state));
        try finishVerify(waited, accepted);
        if (accepted < B) {
            rejected += 1;
            for ((try ensureState(lazy)).layers) |ls| kept_groups += @intFromBool(ls.pend_kv.ctx != null);
        }

        t1 = argmaxRow(rows[accepted * V ..][0..V]);
        for (0..2) |_| {
            const a = try extend(lazy, &.{t1}, .last);
            defer _ = mlx.mlx_array_free(a);
            const b = try extend(waited, &.{t1}, .last);
            defer _ = mlx.mlx_array_free(b);
            const row = try sc_mod.hostF32(a);
            try testing.expectEqualSlices(f32, try sc_mod.hostF32(b), row);
            t1 = argmaxRow(row);
        }
    }
    try testing.expect(rejected > 0);
    try testing.expect(kept_groups > 0);
}

/// Bytes of every array a DSpark load holds beyond the trunk (page-rounded per Cooler owned mapping).
fn dsparkHeldBytes(m: *const Model) u64 {
    const page = @import("../expert_io.zig").pageRoundUp;
    const held = struct {
        fn of(a: A) u64 {
            const b = arrayBytes(a);
            return if (b > 0) page(b) else 0;
        }
    }.of;
    const lin = struct {
        fn of(l: Lin) u64 {
            if (l.stq) |q| return held(q.p.trellis) + held(q.p.suh) + held(q.p.svh);
            return held(l.w) + held(l.s);
        }
    }.of;
    var bytes: u64 = 0;
    for (m.layers[m.cfg.layers..]) |ly| {
        for ([_]A{ ly.attn_norm, ly.ffn_norm, ly.q_norm, ly.kv_norm, ly.sink, ly.gate_w, ly.gate_bias, ly.hc_attn.fn_w, ly.hc_attn.scale, ly.hc_attn.base, ly.hc_ffn.fn_w, ly.hc_ffn.scale, ly.hc_ffn.base }) |a| bytes += held(a);
        for ([_]Lin{ ly.wq_a, ly.wq_b, ly.wkv, ly.wo_a, ly.wo_b, ly.shared[0], ly.shared[1], ly.shared[2] }) |l| bytes += lin(l);
    }
    const ds = m.dspark.?;
    for (ds.banks) |b| for ([_]Bank{ b.gate, b.up, b.down }) |q| {
        bytes += held(q.w) + held(q.s);
    };
    for (ds.stq) |rb| for (rb.storage()[0..9]) |a| {
        bytes += held(a);
    };
    for ([_]A{ ds.main_norm, ds.norm, ds.markov_embed, ds.markov_head, ds.conf }) |a| bytes += held(a);
    return bytes + lin(ds.main_proj);
}

test "dsv41 DSpark bills: the load's resident bytes and the state's windows are what the model holds (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    const io = std.Io.Threaded.global_single_threaded.io();
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    const with = try tinyModel(dir, .{ .act = .bfloat16, .dspark = true }, cpu);
    defer with.deinit();
    const without = try tinyModel(dir, .{ .act = .bfloat16 }, cpu);
    defer without.deinit();
    try testing.expectEqual(try source.dsparkBytes(io, testing.allocator, dir), dsparkHeldBytes(with));
    try testing.expect(source.shipsDspark(io, testing.allocator, dir));

    var st_with = try newState(with);
    defer st_with.deinit();
    var st_without = try newState(without);
    defer st_without.deinit();
    try testing.expectEqual(with.cfg.stateFixedBytes(true) - with.cfg.stateFixedBytes(false), stateBytes(&st_with) - stateBytes(&st_without));
}

test "dsv41 index stream: a prefill whose index top-k streams over key tiles gives the whole scores' logits bit for bit, packed keys, the candidate masks and decode after it (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const m = try HeldModels.tinyGpuF32();
    m.qat_on = true;
    var rows: [2][]f32 = undefined;
    var streamed: [2]usize = undefined;
    for (&rows, &streamed, [_]usize{ INDEX_STREAM_TILE, 32 }) |*r, *n, tile| {
        resetState(m);
        m.index_stream_tile = tile;
        const before = mla.indexStreams();
        var all: std.ArrayList(f32) = .empty;
        errdefer all.deinit(testing.allocator);
        for ([_]usize{ TINY_S, 1, 1, 3 }, [_]usize{ 0, TINY_S, TINY_S + 1, TINY_S + 2 }) |len, at| {
            const lg = try extend(m, ids[at..][0..len], .all);
            defer _ = mlx.mlx_array_free(lg);
            const h = try hostRows(&sc, lg);
            defer testing.allocator.free(h);
            try all.appendSlice(testing.allocator, h);
        }
        r.* = try all.toOwnedSlice(testing.allocator);
        n.* = mla.indexStreams() - before;
    }
    defer for (rows) |r| testing.allocator.free(r);
    try testing.expectEqual(@as(usize, 0), streamed[0]);
    try testing.expect(streamed[1] >= 2);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(rows[0]), std.mem.sliceAsBytes(rows[1]));
}

test "dsv41 packed KV: compressed rows and index keys kept as FP4 stay within the state's bill, through decode, a verify and its rollback (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const m = try HeldModels.tinyGpuBf16Dspark();
    try testing.expect(m.pack_kv);
    const B = m.cfg.dspark.block;
    var at: usize = 0;
    for ([_]usize{ 29, 1, 1, 3 }) |n| {
        _ = mlx.mlx_array_free(try extend(m, ids[at..][0..n], .all));
        at += n;
    }
    // A verify chunk that keeps two of its rows, then decode on.
    var round: [16]u32 = undefined;
    @memcpy(round[0 .. B + 1], ids[at..][0 .. B + 1]);
    _ = mlx.mlx_array_free(try verify(m, round[0 .. B + 1]));
    try finishVerify(m, 1);
    at += 2;
    _ = mlx.mlx_array_free(try extend(m, ids[at..][0..1], .last));
    // The packed state stays within its bill: the rows per token, the fixed rings and groups, and the growth slack.
    const st = try ensureState(m);
    const c = &m.cfg;
    try testing.expect(stateBytes(st) <= c.stateFixedBytes(true) + 64 * c.stateBytesPerToken() * (cfg_mod.rows_grow_div + 1) / cfg_mod.rows_grow_div + 64 * 1024);
}

const Run = struct {
    rows: std.ArrayList(f32) = .empty,
    slots: []Slot = &.{},

    fn deinit(self: *Run) void {
        self.rows.deinit(testing.allocator);
        for (self.slots) |*sl| freeSlot(sl);
        testing.allocator.free(self.slots);
    }

    fn take(self: *Run, sc: *Scope, lg: A) !void {
        defer _ = mlx.mlx_array_free(lg);
        const h = try hostRows(sc, lg);
        defer testing.allocator.free(h);
        try self.rows.appendSlice(testing.allocator, h);
    }
};

/// What a request does from position `p` of `ids`: odd-width prefill chunks, decode, a verify round that keeps two
/// rows, decode on; every logit row and the state it ends in.
fn continueFrom(m: *Model, sc: *Scope, ids: []const u32, p: usize) !Run {
    var run: Run = .{};
    errdefer run.deinit();
    var at = p;
    for ([_]usize{ 7, 4, 1, 1 }) |n| {
        try run.take(sc, try extend(m, ids[at..][0..n], .all));
        at += n;
    }
    const B = m.cfg.dspark.block;
    try run.take(sc, try verify(m, ids[at..][0 .. B + 1]));
    try finishVerify(m, 1);
    at += 2;
    try run.take(sc, try extend(m, ids[at..][0..1], .last));
    run.slots = try testing.allocator.alloc(Slot, slotCount(m));
    @memset(run.slots, nil_slot);
    try captureState(m, run.slots);
    return run;
}

pub fn expectSlotsBits(sc: *Scope, want: []const Slot, got: []const Slot) !void {
    try testing.expectEqual(want.len, got.len);
    var to_eval: std.ArrayList(A) = .empty;
    defer to_eval.deinit(testing.allocator);
    for (want, got) |x, y| for (x, y) |u, v| {
        try testing.expectEqual(u.ctx == null, v.ctx == null);
        if (u.ctx == null) continue;
        try testing.expectEqualSlices(c_int, mlx.getShape(u), mlx.getShape(v));
        try testing.expectEqual(mlx.mlx_array_dtype(u), mlx.mlx_array_dtype(v));
        try to_eval.append(testing.allocator, try sc.astype(u, .float32));
        try to_eval.append(testing.allocator, try sc.astype(v, .float32));
    };
    try evalBatch(to_eval.items);
    var i: usize = 0;
    while (i < to_eval.items.len) : (i += 2) {
        const hu = try sc_mod.hostF32(to_eval.items[i]);
        const hv = try sc_mod.hostF32(to_eval.items[i + 1]);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(hu), std.mem.sliceAsBytes(hv));
    }
}

test "dsv41 restore point: a state restored at a position continues bit for bit like the cold run, through prefill, decode and a verify round (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    {
        const m = try HeldModels.tinyGpuBf16Dspark();
        // odd positions leave an open pooling group on the ratio-2 layers; past 8 the window ring has wrapped
        for ([_]usize{ 5, 16 }) |p| {
            resetState(m);
            _ = mlx.mlx_array_free(try extend(m, ids[0..p], .last));
            const cp = try testing.allocator.alloc(Slot, slotCount(m));
            @memset(cp, nil_slot);
            defer {
                for (cp) |*sl| freeSlot(sl);
                testing.allocator.free(cp);
            }
            try captureState(m, cp);
            var cold = try continueFrom(m, &sc, ids, p);
            defer cold.deinit();

            try restoreState(m, cp, p, ids);
            try testing.expectEqual(p, (try ensureState(m)).n);
            var warm = try continueFrom(m, &sc, ids, p);
            defer warm.deinit();
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(cold.rows.items), std.mem.sliceAsBytes(warm.rows.items));
            try expectSlotsBits(&sc, cold.slots, warm.slots);

            // the checkpoint was shared, never written: a second restore gives the same run again
            try restoreState(m, cp, p, ids);
            var again = try continueFrom(m, &sc, ids, p);
            defer again.deinit();
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(cold.rows.items), std.mem.sliceAsBytes(again.rows.items));
        }
    }
}

test "dsv41 restore point: a checkpoint of another position or shape is refused and leaves the state reset (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const m = try HeldModels.tinyGpuBf16Dspark();
    _ = mlx.mlx_array_free(try extend(m, ids[0..9], .last));
    const cp = try testing.allocator.alloc(Slot, slotCount(m));
    @memset(cp, nil_slot);
    defer {
        for (cp) |*sl| freeSlot(sl);
        testing.allocator.free(cp);
    }
    try captureState(m, cp);
    // the rows say position 9; claiming 12 would read rows that are not there
    try expectError(error.Dsv41CheckpointMismatch, restoreState(m, cp, 12, ids));
    try testing.expectEqual(@as(usize, 0), (try ensureState(m)).n);
    try expectError(error.Dsv41CheckpointMismatch, restoreState(m, cp[1..], 9, ids));
    try expectError(error.Dsv41CheckpointMismatch, restoreState(m, cp, 9, ids[0..4]));
}
/// Cosine and the largest absolute difference over the peak of two rows.
fn rowDiff(a: []const f32, b: []const f32) struct { cos: f64, err: f64, same_max: bool } {
    var dot: f64 = 0;
    var aa: f64 = 0;
    var bb: f64 = 0;
    var worst: f64 = 0;
    var peak: f64 = 0;
    var ia: usize = 0;
    var ib: usize = 0;
    for (a, b, 0..) |x, y, k| {
        if (x > a[ia]) ia = k;
        if (y > b[ib]) ib = k;
        dot += @as(f64, x) * y;
        aa += @as(f64, x) * x;
        bb += @as(f64, y) * y;
        worst = @max(worst, @abs(@as(f64, x) - y));
        peak = @max(peak, @abs(@as(f64, y)));
    }
    return .{ .cos = dot / @sqrt(aa * bb), .err = worst / peak, .same_max = ia == ib };
}

/// One prefill of `ids` in `chunks`, then `steps` one-token decodes: the last prefill row and each decode row, and the
/// state the prefill left.
fn cedArm(m: *Model, sc: *Scope, ids: []const u32, chunks: []const usize, steps: usize, split: ?usize) !Run {
    m.ced_split = split;
    resetState(m);
    var run: Run = .{};
    errdefer run.deinit();
    var at: usize = 0;
    var last = none;
    for (chunks) |n| {
        if (last.ctx != null) _ = mlx.mlx_array_free(last);
        last = try extend(m, ids[at..][0..n], .last);
        at += n;
    }
    try run.take(sc, last);
    run.slots = try testing.allocator.alloc(Slot, slotCount(m));
    @memset(run.slots, nil_slot);
    try captureState(m, run.slots);
    for (0..steps) |i| try run.take(sc, try extend(m, ids[at + i ..][0..1], .last));
    return run;
}

test "dsv41 CED: a prefill's encoder state and the decoder's compressed rows are the full forward's bits, and the same prompt in other chunks gives the same state and logits (DSV41_TINY)" {
    try mlx.requireGpu();

    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    // The CPU stream in f32 with exact matmuls: the GPU forward is not batch-invariant, and on the random tiny model
    // its noise flips index picks under a chunking change with or without CED.
    w_mod.shared().exact_matmul = true;
    defer w_mod.shared().exact_matmul = false;
    const m = try HeldModels.tinyCpuF32Dspark();
    var sc = Scope.plain(testing.allocator, m.s);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const split = m.ced_split orelse return error.TestUnexpectedResult;
    const w: usize = m.cfg.window;
    const st0 = try ensureState(m);
    try testing.expectEqual(@as(?usize, null), cedTail(m, st0, w, .last));
    try testing.expectEqual(@as(?usize, w), cedTail(m, st0, w + 1, .last));
    try testing.expectEqual(@as(?usize, null), cedTail(m, st0, w + 1, .all));
    const report = @import("../trunk.zig").diagEnvOn("SUSHI_DSV41_CED_REPORT");
    const N: usize = 40;
    const steps = @min(ids.len - N, 3);
    const V: usize = m.cfg.vocab;
    var whole = try cedArm(m, &sc, ids, &.{N}, steps, split);
    defer whole.deinit();
    // Every layer before the split and the split's compressor run every row: the full forward's bytes.
    var full = try cedArm(m, &sc, ids, &.{N}, 0, null);
    defer full.deinit();
    try expectSlotsBits(&sc, full.slots[0 .. 2 * split], whole.slots[0 .. 2 * split]);
    try expectSlotsBits(&sc, full.slots[2 * split + 1 ..][0..1], whole.slots[2 * split + 1 ..][0..1]);
    // A short first chunk (fewer rows than the window: the full forward) or a replayed one, then a replayed chunk whose
    // decoder window starts again at its own tail: the prefill's last row and the decode steps after it.
    const plans = [_][]const usize{ &.{ w - 3, N - w + 3 }, &.{ 13, N - 13 }, &.{ 2 * w + 4, N - 2 * w - 4 } };
    for (plans) |plan| {
        var run = try cedArm(m, &sc, ids, plan, steps, split);
        defer run.deinit();
        for (0..steps + 1) |r| {
            const d = rowDiff(run.rows.items[r * V ..][0..V], whole.rows.items[r * V ..][0..V]);
            if (report) std.debug.print("CED plan {any} row {d}: cos {d:.7} max err/peak {e:.2} argmax {} \n", .{ plan, r, d.cos, d.err, d.same_max });
            try testing.expect(d.err < 1e-4 and d.same_max);
        }
    }
}

/// `slots` of two states at position `n` agree bit for bit where a later pass can read them: a decoder layer's window
/// ring keeps `ring_slack` rows no query reaches, which a state-only chunk leaves as an earlier pass wrote them.
fn expectSlotsLive(sc: *Scope, m: *const Model, want: []const Slot, got: []const Slot, n: usize) !void {
    const split = m.ced_split.?;
    for (want, got, 0..) |x, y, i| {
        if (i % 2 != 0 or i >= 2 * m.cfg.layers or i / 2 < split) {
            try expectSlotsBits(sc, want[i..][0..1], got[i..][0..1]);
            continue;
        }
        const cap = dim(x[0], 0);
        const hx = try hostRows(sc, x[0]);
        defer testing.allocator.free(hx);
        const hy = try hostRows(sc, y[0]);
        defer testing.allocator.free(hy);
        const w = dim(x[0], 1);
        for (n - m.cfg.window..n) |p| try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(hx[p % cap * w ..][0..w]), std.mem.sliceAsBytes(hy[p % cap * w ..][0..w]));
        try expectSlotsBits(sc, &.{.{ none, x[1], x[2], x[3] }}, &.{.{ none, y[1], y[2], y[3] }});
    }
}

const StateArm = struct {
    last: []f32 = &.{},
    run: Run = .{},
    mid: []Slot = &.{},
    mid_n: usize = 0,

    fn deinit(self: *StateArm) void {
        testing.allocator.free(self.last);
        self.run.deinit();
        for (self.mid) |*sl| freeSlot(sl);
        testing.allocator.free(self.mid);
    }
};

/// A prefill in `chunks` (a chunk with `skip` set leaves state only), then a one-row pass and `steps` decodes. The last
/// chunk's logits, its state, and the rows after.
fn stateArm(m: *Model, sc: *Scope, ids: []const u32, chunks: []const usize, skip: []const bool, steps: usize, vision: ?A, span: usize) !StateArm {
    resetState(m);
    var arm: StateArm = .{};
    errdefer arm.deinit();
    var at: usize = 0;
    var consumed: usize = 0;
    for (chunks, skip) |n, state_only| {
        const chunk = ids[at..][0..n];
        const vr: ?VisionRows = if (vision) |rows| .{ .rows = rows, .offset = consumed } else null;
        if (state_only) {
            try extendState(m, chunk, span, vr, &.{});
        } else {
            const lg = try extendVision(m, chunk, .last, span, vr);
            defer _ = mlx.mlx_array_free(lg);
            testing.allocator.free(arm.last);
            arm.last = try hostRows(sc, lg);
        }
        consumed += imageRows(m, chunk);
        at += n;
    }
    arm.mid = try testing.allocator.alloc(Slot, slotCount(m));
    @memset(arm.mid, nil_slot);
    try captureState(m, arm.mid);
    arm.mid_n = at;
    for (0..steps + 1) |i| {
        const vr: ?VisionRows = if (vision) |rows| .{ .rows = rows, .offset = consumed } else null;
        try arm.run.take(sc, try extendVision(m, ids[at + i ..][0..1], .last, span, vr));
    }
    arm.run.slots = try testing.allocator.alloc(Slot, slotCount(m));
    @memset(arm.run.slots, nil_slot);
    try captureState(m, arm.run.slots);
    return arm;
}

fn expectArmsEqual(sc: *Scope, m: *const Model, want: *const StateArm, got: *const StateArm) !void {
    try expectSlotsLive(sc, m, want.mid, got.mid, want.mid_n);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want.last), std.mem.sliceAsBytes(got.last));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want.run.rows.items), std.mem.sliceAsBytes(got.run.rows.items));
    try expectSlotsLive(sc, m, want.run.slots, got.run.slots, want.mid_n + got.run.rows.items.len / m.cfg.vocab);
}

/// A tiny model whose window is wider than a decode-width pass, as the release's is: a replay of fewer rows reads the
/// ring below its first row on the GPU (`attnDecode`), which the release never does.
fn wideWindowModel() !*Model {
    const m = try HeldModels.tinyGpuBf16Dspark();
    m.cfg.window = NARROW_ROWS + 4;
    return m;
}

fn syntheticPrompt(ids: []const u32, n: usize) ![]u32 {
    const out = try testing.allocator.alloc(u32, n);
    for (out, 0..) |*t, i| t.* = ids[(i * 5 + 3) % ids.len];
    return out;
}

test "dsv41 state-only chunks: a chunk another chunk wider than the window follows leaves the logits and state of the full pass (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const base = try tokens(&sc, &fx);
    defer testing.allocator.free(base);
    const ids = try syntheticPrompt(base, 120);
    defer testing.allocator.free(ids);
    // The served load: DSpark's stage rings are the plain state and more.
    const m = try wideWindowModel();
    const w = m.cfg.window;
    const plans = [_]struct { chunks: []const usize, skip: []const bool }{
        .{ .chunks = &.{ 33, 29, 25 }, .skip = &.{ true, true, false } },
        .{ .chunks = &.{ 22, 40, 21 }, .skip = &.{ false, true, false } },
        .{ .chunks = &.{ w + 1, w + 1, w + 1, w + 1 }, .skip = &.{ true, true, true, false } },
    };
    const no_skip: [4]bool = @splat(false);
    for (plans) |plan| {
        var full = try stateArm(m, &sc, ids, plan.chunks, no_skip[0..plan.chunks.len], 3, null, SPAN);
        defer full.deinit();
        var lean = try stateArm(m, &sc, ids, plan.chunks, plan.skip, 3, null, SPAN);
        defer lean.deinit();
        try expectArmsEqual(&sc, m, &full, &lean);
    }
}

test "dsv41 state-only chunks: a resident chunk returns with its last layers in flight, and the next chunk gives the drained run's logits (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const base = try tokens(&sc, &fx);
    defer testing.allocator.free(base);
    const ids = try syntheticPrompt(base, 120);
    defer testing.allocator.free(ids);
    const m = try wideWindowModel();
    const w = m.cfg.window;
    try testing.expect(pipeOn(m.moeCtx(), w + 1) and !streamsExperts(&m.experts));
    var lasts: [2][]f32 = undefined;
    for (&lasts, [_]bool{ false, true }) |*last, overlap| {
        resetState(m);
        try extendState(m, ids[0 .. w + 1], SPAN, null, &.{});
        if (overlap) try testing.expect(m.pipe.n > 0) else try pipeDrain(m.pipeCtx());
        const lg = try extendVision(m, ids[w + 1 ..][0 .. w + 1], .last, SPAN, null);
        defer _ = mlx.mlx_array_free(lg);
        try testing.expectEqual(@as(usize, 0), m.pipe.n);
        last.* = try hostRows(&sc, lg);
    }
    defer for (lasts) |l| testing.allocator.free(l);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(lasts[0]), std.mem.sliceAsBytes(lasts[1]));
}

test "dsv41 state-only chunks: skipping before a chunk the window covers leaves stale rows, which the logits show (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const base = try tokens(&sc, &fx);
    defer testing.allocator.free(base);
    const ids = try syntheticPrompt(base, 120);
    defer testing.allocator.free(ids);
    const m = try wideWindowModel();
    const w = m.cfg.window;
    // The second chunk has `window` rows: no replay, so its first rows read the ring the skipped chunk left stale.
    const chunks = [_]usize{ 33, w };
    var full = try stateArm(m, &sc, ids, &chunks, &.{ false, false }, 3, null, SPAN);
    defer full.deinit();
    var lean = try stateArm(m, &sc, ids, &chunks, &.{ true, false }, 3, null, SPAN);
    defer lean.deinit();
    try testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(full.last), std.mem.sliceAsBytes(lean.last)));
}

test "dsv41 state-only chunks: an image prompt cut by skipped chunks gives the logits and state of the full passes (DSV41_TINY)" {
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    w_mod.shared().exact_matmul = true;
    defer w_mod.shared().exact_matmul = false;
    const t = try HeldModels.visionCpuF32();
    const m = t.m;
    var sc = Scope.plain(testing.allocator, m.s);
    defer sc.deinit();
    const base = try tokens(&sc, &fx);
    defer testing.allocator.free(base);
    const ids = try testing.allocator.dupe(u32, base[0..TINY_S]);
    defer testing.allocator.free(ids);
    for (ids[5..15]) |*id| id.* = t.image_id;
    const rows = try routerRows(&sc, m.cfg.dim, 10, 0x1a6e);
    const chunks = [_]usize{ 14, 14, 9 };
    var full = try stateArm(m, &sc, ids, &chunks, &.{ false, false, false }, 2, rows, 5);
    defer full.deinit();
    var lean = try stateArm(m, &sc, ids, &chunks, &.{ true, true, false }, 2, rows, 5);
    defer lean.deinit();
    try expectArmsEqual(&sc, m, &full, &lean);
}

test "dsv41 Engram: each table keeps a row cache of exactly the bytes the load bills (DSV41_TINY)" {
    try mlx.requireGpu();
    // Keep this load on the row-cache path even when the host could map every table.
    const m = try tinyModel(try fixtureDir(), .{ .act = .bfloat16, .qat = true, .dspark = false, .engram_policy = .{ .headroom = 0, .options = .{} } }, mlx.gpuStream());
    defer m.deinit();
    var held: u64 = 0;
    for (m.engrams) |e| {
        const c = e.table.cache orelse return error.TestExpectedRowCache;
        held += @sizeOf(engram.RowCache) + c.keys.len * 4 + c.ages.len * 4 + c.w.len + c.s.len + c.filter.len * 8;
    }
    try testing.expect(held > 0);
    const store = @import("../engram_store_types.zig");
    const status = @import("../status.zig");
    const plan = store.hostPlanWith(m.cfg.engram, 0, .{});
    try testing.expectEqual(store.autoDefaultsForMem(status.getTotalMemBytes()).cache_rows, plan.cache_rows_per_table);
    try testing.expectEqual(@as(u64, 0), plan.scale_bytes);
    try testing.expectEqual(plan.totalBytes(), held);
}

test "dsv41 Engram: a chunk's rows read ahead on a thread give the bytes of the rows read at the layer, wide and decode (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const m = try tinyModel(dir, .{ .act = .bfloat16, .qat = true }, s);
    defer m.deinit();
    try testing.expect(m.engrams.len > 0 and ids.len > NARROW_ROWS + 1);
    const prompt = ids[0 .. ids.len - 1];
    var rows: [2][2][]f32 = .{ .{ &.{}, &.{} }, .{ &.{}, &.{} } };
    defer for (rows) |pair| for (pair) |r| testing.allocator.free(r);
    for (&rows, [_]bool{ true, false }) |*r, ahead| {
        resetState(m);
        const st = try ensureState(m);
        for ([_][]const u32{ prompt, ids[ids.len - 1 ..] }, r) |chunk, *out| {
            var p = try beginPass(m, st, chunk, st.n, SPAN);
            defer p.deinit(m.gpa);
            planCed(m, &p, .last);
            if (ahead) try prefetchEngram(m, &p);
            try testing.expectEqual(ahead, p.engram_pf != null);
            for (0..m.cfg.layers) |li| try passLayer(m, &p, li);
            const lg = try finishPass(m, &p, .last);
            defer _ = mlx.mlx_array_free(lg);
            out.* = try hostRows(&sc, lg);
        }
    }
    for (rows[0], rows[1]) |a, b| try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(b), std.mem.sliceAsBytes(a));
}

const Told = enum { off, next, long, short, wrong };

/// A prefill of `ids[from..]` cut as `chunks`; each chunk is told the tokens that follow it as `told` says (the next
/// chunk's, five more than it, half of it, or others). Every chunk's last-row logits and the state it ends in.
fn aheadArm(m: *Model, sc: *Scope, ids: []const u32, from: usize, chunks: []const usize, told: Told, rows: ?A) !Run {
    var run: Run = .{};
    errdefer run.deinit();
    var other: [64]u32 = undefined;
    var at = from;
    var consumed: usize = 0;
    for (chunks, 0..) |n, c| {
        var ahead: []const u32 = &.{};
        if (told != .off and c + 1 < chunks.len) {
            const next = chunks[c + 1];
            ahead = ids[at + n ..][0..switch (told) {
                .long => @min(next + 5, ids.len - at - n),
                .short => next / 2,
                else => next,
            }];
            if (told == .wrong) {
                for (other[0..ahead.len], ahead) |*o, t| o.* = (t + 1) % m.cfg.vocab;
                ahead = other[0..ahead.len];
            }
        }
        const vision: ?VisionRows = if (rows) |r| .{ .rows = r, .offset = consumed } else null;
        try run.take(sc, try extendAhead(m, ids[at..][0..n], .last, 5, vision, ahead));
        consumed += imageRows(m, ids[at..][0..n]);
        at += n;
    }
    run.slots = try testing.allocator.alloc(Slot, slotCount(m));
    @memset(run.slots, nil_slot);
    try captureState(m, run.slots);
    return run;
}

fn beginAheadArm(m: *Model, restore: ?[]const Slot, ids: []const u32, from: usize) !void {
    if (restore) |slots| try restoreState(m, slots, from, ids) else resetState(m);
}

fn expectAheadArms(m: *Model, sc: *Scope, ids: []const u32, from: usize, chunks: []const usize, rows: ?A, restore: ?[]const Slot) !void {
    try beginAheadArm(m, restore, ids, from);
    const used0 = m.engram_ahead_used;
    var plain = try aheadArm(m, sc, ids, from, chunks, .off, rows);
    defer plain.deinit();
    try testing.expectEqual(used0, m.engram_ahead_used);
    const hist = try testing.allocator.dupe(u32, (try ensureState(m)).hist.items);
    defer testing.allocator.free(hist);
    for ([_]Told{ .next, .long, .short, .wrong }) |told| {
        try beginAheadArm(m, restore, ids, from);
        const used = m.engram_ahead_used;
        var run = try aheadArm(m, sc, ids, from, chunks, told, rows);
        defer run.deinit();
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(plain.rows.items), std.mem.sliceAsBytes(run.rows.items));
        try expectSlotsBits(sc, plain.slots, run.slots);
        try testing.expectEqualSlices(u32, hist, (try ensureState(m)).hist.items);
        // The rows told are taken when they are the next chunk's ids, or more: the cut falls inside n-grams, after a
        // restored prefix and inside an image span.
        const taken: u64 = switch (told) {
            .next, .long => chunks.len - 1,
            else => 0,
        };
        try testing.expectEqual(taken, m.engram_ahead_used - used);
    }
}

test "dsv41 Engram: a prefill that reads each chunk's successor ahead gives the logits and state of one that does not (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const m = try HeldModels.tinyGpuBf16();
    try testing.expect(m.engrams.len > 0 and ids.len >= TINY_S);
    try expectAheadArms(m, &sc, ids[0..TINY_S], 0, &.{ 13, 9, 10, 8 }, null, null);

    // From a restored prefix, whose history the first look-ahead continues.
    resetState(m);
    _ = mlx.mlx_array_free(try extend(m, ids[0..9], .last));
    const cp = try testing.allocator.alloc(Slot, slotCount(m));
    @memset(cp, nil_slot);
    defer {
        for (cp) |*sl| freeSlot(sl);
        testing.allocator.free(cp);
    }
    try captureState(m, cp);
    try expectAheadArms(m, &sc, ids[0..TINY_S], 9, &.{ 12, 11, 8 }, null, cp);
}

test "dsv41 Engram: the look-ahead holds across an image span cut by a chunk (DSV41_TINY)" {
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const t = try HeldModels.visionCpuF32();
    var sc = Scope.plain(testing.allocator, t.m.s);
    defer sc.deinit();
    const base = try tokens(&sc, &fx);
    defer testing.allocator.free(base);
    const ids = try testing.allocator.dupe(u32, base[0..TINY_S]);
    defer testing.allocator.free(ids);
    for (ids[5..15]) |*id| id.* = t.image_id;
    const rows = try routerRows(&sc, t.m.cfg.dim, 10, 0x1a6e);
    try expectAheadArms(t.m, &sc, ids, 0, &.{ 8, 8, 12, 12 }, rows, null);
    try testing.expectEqual(@as(usize, 10), std.mem.count(u32, (try ensureState(t.m)).hist.items, &.{engram.Hash.DEAD}));
}

test "dsv41 Engram: the carried look-ahead is freed by a reset, by a failed pass and by the model's unload (DSV41_TINY)" {
    const dir = try fixtureDir();
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    var sc = Scope.plain(testing.allocator, cpu);
    defer sc.deinit();
    const base = try tokens(&sc, &fx);
    defer testing.allocator.free(base);
    const t = try visionTinyModel(dir, cpu);
    defer t.m.deinit();
    const m = t.m;
    const ids = try testing.allocator.dupe(u32, base[0..TINY_S]);
    defer testing.allocator.free(ids);
    try testing.expectEqual(@as(usize, 0), imageRows(m, ids));
    _ = mlx.mlx_array_free(try extendAhead(m, ids[0..20], .last, 5, null, ids[20..]));
    try testing.expect(m.engram_ahead != null);
    resetState(m);
    try testing.expect(m.engram_ahead == null);

    // The next chunk holds an image span longer than the rows given for it: the pass fails, and the rows read for it go.
    for (ids[22..26]) |*id| id.* = t.image_id;
    _ = mlx.mlx_array_free(try extendAhead(m, ids[0..20], .last, 5, null, ids[20..]));
    try testing.expect(m.engram_ahead != null);
    const short: VisionRows = .{ .rows = try routerRows(&sc, m.cfg.dim, 2, 7), .offset = 0 };
    try expectError(error.Dsv41VisionRowsShort, extendAhead(m, ids[20..], .last, 5, short, &.{}));
    try testing.expect(m.engram_ahead == null);

    // A request that ends here leaves its look-ahead to the unload.
    resetState(m);
    _ = mlx.mlx_array_free(try extendAhead(m, ids[0..20], .last, 5, null, ids[20..]));
    try testing.expect(m.engram_ahead != null);
}

fn maxRelErr(got: []const f32, want: []const f32) f64 {
    var peak: f64 = 1e-30;
    for (want) |v| peak = @max(peak, @abs(v));
    var worst: f64 = 0;
    for (got, want) |g, w| {
        const e = @abs(@as(f64, g) - @as(f64, w));
        if (std.math.isNan(e)) return std.math.inf(f64);
        worst = @max(worst, e);
    }
    return worst / peak;
}

/// Exact 1-ULP step of a finite BF16 value widened to f32.
fn bf16Ulp(v: f32) f32 {
    const a = @abs(v);
    const bits: u32 = @bitCast(a);
    return @as(f32, @bitCast(bits + 0x10000)) - a;
}

/// Only P rounds to half in NVFP4 `unpack_f16` NAX (`MODE == 2`): normalized error is bounded by
/// half a half-ULP times `peak(|V|)` plus `attn_nax_bar`, plus 1 BF16 ULP when outputs round to BF16.
fn expectNvfp4Pv(got: []const f32, ref: []const f32, window: []const f32, comp: []const f32, bf16_out: bool) !void {
    var peak: f32 = 0;
    for (window) |v| peak = @max(peak, @abs(v));
    for (comp) |v| peak = @max(peak, @abs(v));
    const pv_bound = peak * @as(f32, @floatCast(1.0 / 2048.0 + kernels.attn_nax_bar));
    try testing.expectEqual(ref.len, got.len);
    for (got, ref) |g, r| {
        try testing.expect(!std.math.isNan(g) and !std.math.isInf(g));
        const tol = if (bf16_out) pv_bound + bf16Ulp(@max(@abs(g), @abs(r))) else pv_bound;
        try testing.expectApproxEqAbs(r, g, tol);
    }
}

/// How far the fused kernel's error, relative to the peak, may sit above the composed core's, in f32 ulps: the
/// two accumulate the same sums in another order.
const NO_WORSE_F32_ULPS = 128;

test "dsv41 fused attention: the one-pass kernel is no further from the f32 truth than the composed core (release span shapes)" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    if (!mlx.streamIsGpu(gpu)) return error.SkipZigTest;
    var sc = Scope.plain(testing.allocator, gpu);
    defer sc.deinit();
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    var cs = Scope.plain(testing.allocator, cpu);
    defer cs.deinit();
    const cases = [_]AttnCase{
        .{ .L = 256, .wp = 127, .K = 512, .nc = 700 },
        .{ .L = 256, .wp = 127, .K = 0, .nc = 0 },
        .{ .L = 100, .wp = 63, .K = 512, .nc = 40 },
        .{ .L = 40, .wp = 0, .K = 48, .nc = 700, .holes = false },
        .{ .L = 17, .wp = 5, .K = 512, .nc = 9 },
        .{ .L = 40, .wp = 3, .K = 24, .nc = 30, .H = 16, .hd = 64, .window = 8 },
    };
    for (cases, 0..) |c, ci_| {
        const d = try attnCaseData(&sc, c, 0xa77 + ci_);
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.hd)));
        const truth_a = blk: {
            const exact = mlx.engine.exactF32();
            defer exact.end();
            break :blk try attnCore(&cs, d.sink, d.q, d.keys, d.band, d.comp, d.topk, scale, .float32);
        };
        const core_a = try attnCore(&sc, d.sink, d.q, d.keys, d.band, d.comp, d.topk, scale, .float32);
        var fused_a: [2]?A = .{ null, null };
        var batch: [4]A = undefined;
        var nb: usize = 0;
        batch[nb] = truth_a;
        nb += 1;
        batch[nb] = core_a;
        nb += 1;
        for ([_]bool{ false, true }, 0..) |nax, ni| {
            if (nax and !kernels.attnNaxFits(c.H, c.hd)) continue;
            const fa = try kernels.attnFused(&sc, d.sink, d.q, d.keys, c.wp, c.window, d.comp, d.topk, scale, .float32, null, nax);
            fused_a[ni] = fa;
            batch[nb] = fa;
            nb += 1;
        }
        try evalBatch(batch[0..nb]);
        const truth = try sc_mod.hostF32(truth_a);
        const core = try sc_mod.hostF32(core_a);
        const err_core = maxRelErr(core, truth);
        for ([_]bool{ false, true }, 0..) |nax, ni| {
            const fa = fused_a[ni] orelse continue;
            const fused = try sc_mod.hostF32(fa);
            const err_fused = maxRelErr(fused, truth);
            errdefer std.debug.print("case {d} nax {}: core {e}, fused {e}\n", .{ ci_, nax, err_core, err_fused });
            // Without NAX the composed core's GEMMs are true f32 and sit near the kernel's own accumulation noise.
            try testing.expect(err_fused <= err_core + NO_WORSE_F32_ULPS * 0x1p-23);
            try testing.expect(err_fused < 3e-5);
        }
    }
}

test "dsv41 packed picks: the fused kernel reading the picked rows packed gives the heads of the unpacked and gathered rows, byte for byte (release span shapes)" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    if (!mlx.streamIsGpu(gpu)) return error.SkipZigTest;
    const cases = [_]AttnCase{
        .{ .L = 256, .wp = 127, .K = 512, .nc = 700 },
        .{ .L = 256, .wp = 127, .K = 512, .nc = 4096, .holes = false },
        .{ .L = 100, .wp = 63, .K = 512, .nc = 40 },
        .{ .L = 17, .wp = 5, .K = 512, .nc = 9 },
        .{ .L = 40, .wp = 3, .K = 24, .nc = 30, .H = 16, .hd = 64, .window = 8 },
    };
    for (cases, 0..) |c, ci_| {
        var sc = Scope.plain(testing.allocator, gpu);
        defer sc.deinit();
        const d = try attnCaseData(&sc, c, 0xb11 + ci_);
        var rows = try packedStore(&sc, d.comp);
        defer rows.deinit();
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.hd)));
        var heads_a: [2][2]?A = .{ .{ null, null }, .{ null, null } };
        var gathered_nax_a: ?A = null;
        var batch: [7]A = undefined;
        var nb: usize = 0;
        for ([_]bool{ false, true }, 0..) |nax, ni| {
            if (nax and !kernels.attnNaxFits(c.H, c.hd)) continue;
            for ([_]bool{ false, true }, 0..) |raw, ri| {
                const picks = try packedPicks(&sc, &rows, d.topk, raw);
                try testing.expectEqual(raw, picks.store != null);
                const h = try sc.astype(try fusedHeads(&sc, d.sink, d.q, d.keys, c.wp, c.window, picks, scale, .bfloat16, null, nax), .float32);
                heads_a[ni][ri] = h;
                batch[nb] = h;
                nb += 1;
            }
            if (nax) {
                const n_ids = c.L * c.K;
                const flat_idx = try sc.reshape(try sc.maximum(d.topk, try sc.i(0)), &.{ci(n_ids)});
                const g_codes = try sc.take(rows.buf.array, flat_idx, 0);
                const g_scales = try sc.take(rows.sbuf.array, flat_idx, 0);
                const seq = try sc.reshape(try sc.arange(0, n_ids), &.{ ci(c.L), ci(c.K) });
                const g_ids = try sc.where(try sc.ge(d.topk, try sc.i(0)), seq, d.topk);
                const gh = try sc.astype(try kernels.attnFusedPacked(&sc, d.sink, d.q, d.keys, c.wp, c.window, g_codes, g_scales, .fp4_e4m3, 16, g_ids, scale, .bfloat16, null, true), .float32);
                gathered_nax_a = gh;
                batch[nb] = gh;
                nb += 1;
            }
        }
        const keys_f32_a = try sc.astype(d.keys, .float32);
        const vals_f32_a = try sc.astype(try rows.rows(&sc, c.nc), .float32);
        batch[nb] = keys_f32_a;
        nb += 1;
        batch[nb] = vals_f32_a;
        nb += 1;
        try evalBatch(batch[0..nb]);
        const keys_f32 = try sc_mod.hostF32(keys_f32_a);
        const vals_f32 = try sc_mod.hostF32(vals_f32_a);
        for ([_]bool{ false, true }, 0..) |nax, ni| {
            const h0 = heads_a[ni][0] orelse continue;
            const h1 = heads_a[ni][1].?;
            errdefer std.debug.print("case {d} nax {}\n", .{ ci_, nax });
            if (!nax) {
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try sc_mod.hostF32(h0)), std.mem.sliceAsBytes(try sc_mod.hostF32(h1)));
            } else {
                // Packed NAX (`unpack_f16`) runs 1-pass half P vs unpacked 2-pass bfloat NAX:
                // indexed vs gathered packed NVFP4 stays byte-identical, and packed vs unpacked stays within half-P + 1 BF16 ULP.
                const packed_f = try sc_mod.hostF32(h1);
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(packed_f), std.mem.sliceAsBytes(try sc_mod.hostF32(gathered_nax_a.?)));
                try expectNvfp4Pv(packed_f, try sc_mod.hostF32(h0), keys_f32, vals_f32, true);
            }
        }
    }
}

test "dsv41 fused attention: a row's heads are the same bits in one span and in any two the span is cut into, on both arms and with the picks packed (release span shapes)" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    if (!mlx.streamIsGpu(gpu)) return error.SkipZigTest;
    const cases = [_]AttnCase{
        .{ .L = 256, .wp = 127, .K = 512, .nc = 700 },
        .{ .L = 200, .wp = 0, .K = 512, .nc = 4096, .holes = false },
        .{ .L = 100, .wp = 63, .K = 0, .nc = 0 },
        .{ .L = 80, .wp = 7, .K = 24, .nc = 30, .H = 16, .hd = 64, .window = 20 },
    };
    for (cases, 0..) |c, ci_| {
        var sc = Scope.plain(testing.allocator, gpu);
        defer sc.deinit();
        const d = try attnCaseData(&sc, c, 0xc17 + ci_);
        var store: ?Rows = if (c.K > 0) try packedStore(&sc, d.comp) else null;
        defer if (store) |*r| r.deinit();
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.hd)));
        const Part = struct { a: usize, b: usize, arr: A };
        const ArmRec = struct {
            nax: bool,
            raw: bool,
            whole_a: A,
            parts: [6]Part,
            np: usize,
        };
        var batch: [28]A = undefined;
        var n_batch: usize = 0;
        var arms: [4]ArmRec = undefined;
        var n_arms: usize = 0;
        for ([_]bool{ false, true }) |nax| {
            if (nax and !kernels.attnNaxFits(c.H, c.hd)) continue;
            for ([_]bool{ false, true }) |raw| {
                if (raw and store == null) continue;
                const whole_picks: Picks = if (store) |*r| try packedPicks(&sc, r, d.topk, raw) else .{};
                const whole_a = try sc.astype(try fusedHeads(&sc, d.sink, d.q, d.keys, c.wp, c.window, whole_picks, scale, .bfloat16, null, nax), .float32);
                var parts: [6]Part = undefined;
                var np: usize = 0;
                batch[n_batch] = whole_a;
                n_batch += 1;
                // Cuts at a row of a threadgroup's own, inside the window of the span's first row, and past it.
                for ([_]usize{ 1, c.window + 5, c.L - 1 }) |cut| {
                    if (cut == 0 or cut >= c.L) continue;
                    for ([_][2]usize{ .{ 0, cut }, .{ cut, c.L } }) |span| {
                        const a = span[0];
                        const b = span[1];
                        // The window rows a span keeps before its first row, as `attention` reads them off the ring.
                        const first_key = (c.wp + a) -| (c.window - 1);
                        const keys = try sc.slice(d.keys, 0, first_key, c.wp + b);
                        const topk = if (store != null) try sc.slice(d.topk, 0, a, b) else none;
                        const picks: Picks = if (store) |*r| try packedPicks(&sc, r, topk, raw) else .{};
                        const part_a = try sc.astype(try fusedHeads(&sc, d.sink, try sc.slice(d.q, 0, a, b), keys, c.wp + a - first_key, c.window, picks, scale, .bfloat16, null, nax), .float32);
                        parts[np] = .{ .a = a, .b = b, .arr = part_a };
                        batch[n_batch] = part_a;
                        n_batch += 1;
                        np += 1;
                    }
                }
                arms[n_arms] = .{ .nax = nax, .raw = raw, .whole_a = whole_a, .parts = parts, .np = np };
                n_arms += 1;
            }
        }
        try evalBatch(batch[0..n_batch]);
        const per_row = c.H * c.hd;
        for (arms[0..n_arms]) |arm| {
            const whole = try sc_mod.hostF32(arm.whole_a);
            for (arm.parts[0..arm.np]) |p| {
                const part = try sc_mod.hostF32(p.arr);
                errdefer std.debug.print("case {d} nax {} raw {} rows {d}..{d}\n", .{ ci_, arm.nax, arm.raw, p.a, p.b });
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(whole[p.a * per_row .. p.b * per_row]), std.mem.sliceAsBytes(part));
            }
        }
    }
}

fn hostBytes(sc: *Scope, a: A) ![]const u8 {
    const b = try sc.contiguous(try sc.view(a, .uint8));
    try mlx.check(mlx.mlx_array_eval(b));
    return mlx.mlx_array_data_uint8(b).?[0..mlx.mlx_array_size(b)];
}

test "dsv41 packed picks: one kernel gives the rows and ids of the op chain byte for byte (clamped and masked ids, both FP4 stores, release magnitudes)" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    if (!mlx.streamIsGpu(gpu)) return error.SkipZigTest;
    const cases = [_]struct { L: usize, K: usize, nc: usize, w: usize, mode: qat_mod.Qat, group: usize, dt: mlx.mlx_dtype, holes: bool }{
        .{ .L = 1, .K = 512, .nc = 700, .w = 512, .mode = .fp4_e4m3, .group = 16, .dt = .bfloat16, .holes = true },
        .{ .L = 1, .K = 512, .nc = 1024, .w = 512, .mode = .fp4_e4m3, .group = 16, .dt = .bfloat16, .holes = false },
        .{ .L = 1, .K = 512, .nc = 9, .w = 512, .mode = .fp4_e4m3, .group = 16, .dt = .bfloat16, .holes = true },
        .{ .L = 3, .K = 512, .nc = 300, .w = 512, .mode = .fp4_e4m3, .group = 16, .dt = .bfloat16, .holes = true },
        .{ .L = 16, .K = 512, .nc = 1000, .w = 512, .mode = .fp4_e4m3, .group = 16, .dt = .bfloat16, .holes = true },
        .{ .L = 2, .K = 24, .nc = 30, .w = 128, .mode = .fp4_ue8m0, .group = 32, .dt = .bfloat16, .holes = true },
        .{ .L = 1, .K = 64, .nc = 40, .w = 128, .mode = .fp4_ue8m0, .group = 32, .dt = .float32, .holes = true },
        .{ .L = 5, .K = 7, .nc = 3, .w = 64, .mode = .fp4_e4m3, .group = 16, .dt = .float32, .holes = true },
    };
    for (cases, 0..) |c, ci_| {
        var sc = Scope.plain(testing.allocator, gpu);
        defer sc.deinit();
        var prng = std.Random.DefaultPrng.init(0x9a1 + ci_);
        const rnd = prng.random();
        const host = try testing.allocator.alloc(f32, c.nc * c.w);
        defer testing.allocator.free(host);
        for (host, 0..) |*v, i| {
            // Row magnitudes over many decades, so every scale byte is met; a zero row, and the grid's exact values.
            const row = i / c.w;
            const mag = std.math.pow(f32, 2, @as(f32, @floatFromInt(@as(i32, @intCast(row % 28)) - 18)));
            v.* = if (row % 11 == 4) 0 else rnd.floatNorm(f32) * mag;
        }
        const comp = try sc.astype(try sc.floats(host, &.{ ci(c.nc), ci(c.w) }), c.dt);
        var rows = Rows{ .width = @intCast(c.w), .dtype = c.dt, .pack = .{ .mode = c.mode, .group = c.group } };
        defer rows.deinit();
        const x = try qat_mod.qat(&sc, comp, c.mode, c.group);
        try rows.append(&sc, try sc.slice(x, 0, 0, c.nc / 2));
        try rows.append(&sc, try sc.slice(x, 0, c.nc / 2, c.nc));
        const ids = try testing.allocator.alloc(i32, c.L * c.K);
        defer testing.allocator.free(ids);
        for (ids, 0..) |*v, i| {
            const hole = c.holes and (i / c.K % 4 == 1 or rnd.uintLessThan(u32, 7) == 0);
            v.* = if (hole) -1 else @intCast(rnd.uintLessThan(u32, @intCast(c.nc)));
        }
        if (c.holes) ids[0] = -1;
        ids[ids.len - 1] = @intCast(c.nc - 1);
        const topk = try sc.ints(ids, &.{ ci(c.L), ci(c.K) });
        const want = try packedPicksOps(&sc, &rows, topk);
        const got = try qat_mod.unpackPicks(&sc, rows.buf.array, rows.sbuf.array, topk, c.mode, c.group, c.dt);
        const wr = try hostBytes(&sc, want.comp_rows);
        const gr = try hostBytes(&sc, got.rows);
        const wi = try hostBytes(&sc, want.topk);
        const gi = try hostBytes(&sc, got.ids);
        errdefer std.debug.print("case {d}\n", .{ci_});
        try testing.expectEqualSlices(u8, wr, gr);
        try testing.expectEqualSlices(u8, wi, gi);
    }
}

test "dsv41 attention epilogue: the kernel's store gives attnOut's rotated, fp8-rounded, grouped heads of the op chain, byte for byte (release span shapes, both row sources)" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    if (!mlx.streamIsGpu(gpu)) return error.SkipZigTest;
    const cases = [_]struct { c: AttnCase, pos0: usize, qat: bool }{
        .{ .c = .{ .L = 256, .wp = 127, .K = 512, .nc = 700 }, .pos0 = 30720, .qat = true },
        .{ .c = .{ .L = 256, .wp = 127, .K = 512, .nc = 4096, .holes = false }, .pos0 = 0, .qat = true },
        .{ .c = .{ .L = 128, .wp = 127, .K = 0, .nc = 0 }, .pos0 = 1048000, .qat = true },
        .{ .c = .{ .L = 100, .wp = 63, .K = 512, .nc = 40 }, .pos0 = 777, .qat = false },
        .{ .c = .{ .L = 17, .wp = 5, .K = 512, .nc = 9 }, .pos0 = 5, .qat = true },
    };
    const og = 8;
    var f: [32]f32 = undefined;
    qat_mod.invFreqs(&f, 64, 65536, 160000, 16, 32, 1);
    for (cases, 0..) |t, ci_| {
        const c = t.c;
        var sc = Scope.plain(testing.allocator, gpu);
        defer sc.deinit();
        const d = try attnCaseData(&sc, c, 0xe91 + ci_);
        var rows = try packedStore(&sc, if (c.K > 0) d.comp else try sc.zeros(&.{ 2, 512 }, .bfloat16));
        defer rows.deinit();
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.hd)));
        const freqs = try sc.floats(&f, &.{32});
        const pos = try posArray(&sc, t.pos0, c.L, 1);
        const epi: kernels.Epilogue = .{ .freqs = freqs, .rd = 64, .pos0 = t.pos0, .qat = t.qat, .og = og };
        const Pair = struct { nax: bool, raw: bool, want: A, got: A, bad: ?A };
        var pairs: [4]Pair = undefined;
        var np: usize = 0;
        var batch: [9]A = undefined;
        var nb: usize = 0;
        for ([_]bool{ false, true }) |nax| {
            if (nax and !kernels.attnNaxFits(c.H, c.hd)) continue;
            for ([_]bool{ false, true }) |raw| {
                if (raw and c.K == 0) continue;
                const picks: Picks = if (c.K > 0) try packedPicks(&sc, &rows, d.topk, raw) else .{};
                const heads = try fusedHeads(&sc, d.sink, d.q, d.keys, c.wp, c.window, picks, scale, .bfloat16, null, nax);
                const rot = try kernels.ropeTail(&sc, heads, freqs, pos, 64, true, .none, null);
                const gin = c.H * c.hd / og;
                const grouped = try sc.reshape(rot, &.{ ci(c.L), og, ci(gin) });
                const rounded = if (t.qat) try qat_mod.qat(&sc, grouped, .fp8_ue8m0, 32) else grouped;
                const want_a = try sc.astype(try sc.contiguous(try sc.transpose(rounded, &.{ 1, 0, 2 })), .float32);
                const got_a = try sc.astype(try fusedHeads(&sc, d.sink, d.q, d.keys, c.wp, c.window, picks, scale, .bfloat16, epi, nax), .float32);
                batch[nb] = want_a;
                nb += 1;
                batch[nb] = got_a;
                nb += 1;
                var bad_a: ?A = null;
                if (ci_ == 0 and !nax and !raw) {
                    var off = epi;
                    off.pos0 += 1;
                    const ba = try sc.astype(try fusedHeads(&sc, d.sink, d.q, d.keys, c.wp, c.window, picks, scale, .bfloat16, off, nax), .float32);
                    bad_a = ba;
                    batch[nb] = ba;
                    nb += 1;
                }
                pairs[np] = .{ .nax = nax, .raw = raw, .want = want_a, .got = got_a, .bad = bad_a };
                np += 1;
            }
        }
        try evalBatch(batch[0..nb]);
        for (pairs[0..np]) |p| {
            const want = try sc_mod.hostF32(p.want);
            const got = try sc_mod.hostF32(p.got);
            errdefer std.debug.print("case {d} raw {} nax {}\n", .{ ci_, p.raw, p.nax });
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
            // The comparison sees a rotation by the wrong position.
            if (p.bad) |ba| {
                const bad = try sc_mod.hostF32(ba);
                try testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(bad)));
            }
        }
    }
}

test "dsv41 attention NAX trial: the release head shape passes it, and a trial outside its bar declines the arm so the SIMD kernel serves" {
    try mlx.requireGpu();
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.attnNaxFits(64, 512)) return error.SkipZigTest;
    try testing.expect(try arm_trial.run(mlx.gpuStream(), kernels.attnNaxTrial, .{ testing.allocator, mlx.gpuStream(), 64, 512, 64, 8, kernels.attn_nax_bar }));
    try testing.expect(!try arm_trial.run(mlx.gpuStream(), kernels.attnNaxTrial, .{ testing.allocator, mlx.gpuStream(), 64, 512, 64, 8, 0 }));
    // a head shape the kernel does not serve is declined without a launch
    try testing.expect(!try arm_trial.run(mlx.gpuStream(), kernels.attnNaxTrial, .{ testing.allocator, mlx.gpuStream(), 8, 512, 64, 8, kernels.attn_nax_bar }));

    const m = try HeldModels.epiGpuBf16();
    try testing.expect(m.attn_nax);
    try setAttnNax(m, 0);
    try testing.expect(!m.attn_nax);
    // a declined arm stays declined
    try setAttnNax(m, kernels.attn_nax_bar);
    try testing.expect(!m.attn_nax);
}

test "dsv41 hc mix NAX arm: a load keeps it where the stream fits and its trial passes, and a trial outside its bar leaves the ALU kernel serving" {
    try mlx.requireGpu();
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.hcMixNaxFits(4, 5120, 24)) return error.SkipZigTest;
    const m = try HeldModels.epiGpuBf16();
    const c = &m.cfg;
    try setHcMixNax(m, kernels.hc_mix_nax_bar);
    try testing.expectEqual(kernels.hcMixNaxFits(c.hc_mult, c.dim, (2 + c.hc_mult) * c.hc_mult), m.hc_mix_nax);
    m.hc_mix_nax = true;
    try setHcMixNax(m, 0);
    try testing.expect(!m.hc_mix_nax);
    // a declined arm stays declined
    try setHcMixNax(m, kernels.hc_mix_nax_bar);
    try testing.expect(!m.hc_mix_nax);
}

test "dsv41 NAX trials on the engine's stream: the release shapes pass with nothing asked of MLX, and a trial that cannot run is an error, never a declined arm" {
    try mlx.requireGpu();
    if (!mlx.engine.matrixUnits() or !kernels.attnNaxFits(64, 512) or !kernels.indexNaxFits(.fp4_ue8m0, 32, 32, 128)) return error.SkipZigTest;
    const s = mlx.engine.stream();
    // As a load that is the engine's runs them.
    mlx.engine.hold();
    defer @import("../arch/handle.zig").engineHoldEnd();
    try testing.expect(try kernels.attnNaxTrial(testing.allocator, s, 64, 512, 64, 8, kernels.attn_nax_bar));
    try testing.expect(!try kernels.attnNaxTrial(testing.allocator, s, 64, 512, 64, 8, 0));
    try testing.expect(try kernels.indexNaxTrials(testing.allocator, s));
    try testing.expect(try kernels.hcMixNaxTrial(testing.allocator, s, 4, 5120, kernels.hc_mix_nax_bar));
    try testing.expect(!try kernels.hcMixNaxTrial(testing.allocator, s, 4, 5120, 0));
}

test "dsv41 index NAX trial: the release shape passes it, and a model whose index heads the kernel does not serve keeps the scalar kernel" {
    try mlx.requireGpu();
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !kernels.indexNaxFits(.fp4_ue8m0, 32, 32, 128)) return error.SkipZigTest;
    try testing.expect(try arm_trial.run(mlx.gpuStream(), kernels.indexNaxTrials, .{ testing.allocator, mlx.gpuStream() }));
    const m = try HeldModels.epiGpuBf16();
    try testing.expect(m.index_nax);
    try setIndexNax(m);
    try testing.expect(!m.index_nax);
}

fn epiFixtureDir() ![]const u8 {
    return std.mem.span(std.c.getenv("DSV41_EPI_TINY") orelse return error.SkipZigTest);
}

test "dsv41 attention epilogue: a prefill on the kernel's store gives the op chain's logits and state, byte for byte (DSV41_EPI_TINY)" {
    try mlx.requireGpu();
    const dir = try epiFixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const m = try HeldModels.epiGpuBf16();
    try testing.expect(kernels.attnEpilogueFits(m.cfg.heads, m.cfg.head_dim, m.cfg.o_groups));
    for ([_]bool{ true, false }) |qat| {
        m.qat_on = qat;
        for ([_]bool{ false, true }) |nax| {
            if (nax and !kernels.attnNaxFits(m.cfg.heads, m.cfg.head_dim)) continue;
            m.attn_nax = nax;
            var runs: [2]Run = .{ .{}, .{} };
            defer for (&runs) |*r| r.deinit();
            for ([_]bool{ false, true }, &runs) |epi, *r| {
                m.attn_epilogue = epi;
                resetState(m);
                // wider than a verify block, so every chunk is a wide span; the second starts past the first's window
                try r.take(&sc, try extendSpan(m, ids[0..17], .all, 16));
                try r.take(&sc, try extendSpan(m, ids[17..34], .all, 16));
                r.slots = try testing.allocator.alloc(Slot, slotCount(m));
                @memset(r.slots, nil_slot);
                try captureState(m, r.slots);
            }
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(runs[0].rows.items), std.mem.sliceAsBytes(runs[1].rows.items));
            try expectSlotsBits(&sc, runs[0].slots, runs[1].slots);
        }
    }
}

test "dsv41 draftBatch: NAX dsparkAttention and batched Markov match solo NAX draftMeasured across ragged windows and Heads (DSV41_EPI_TINY)" {
    try mlx.requireGpu();
    if (!@import("../nax_gate.zig").verifyQmmNaxAvailable()) return error.SkipZigTest;
    const dir = try epiFixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try tokens(&sc, &fx);
    defer testing.allocator.free(ids);

    w_mod.shared().exact_matmul = true;
    defer w_mod.shared().exact_matmul = false;
    const m = try tinyModel(dir, .{ .act = .bfloat16, .qat = true, .dspark = true }, s);
    defer m.deinit();
    if (m.dspark == null) return error.SkipZigTest;
    m.attn_nax = true;
    m.serves_rows = true;
    try testing.expect(kernels.attnDecodeNaxFits(m.cfg.heads, m.cfg.head_dim, m.act, m.act, false, 0));
    try testing.expect(kernels.attnEpilogueFits(m.cfg.heads, m.cfg.head_dim, m.cfg.o_groups));
    try testing.expect(kernels.kvRowFits(m.cfg.head_dim));

    const n = 4;
    const lens = [n]usize{ 4, 9, 13, 18 }; // lens[0] < window (8), rest >= window
    var reqs: [n]Request = @splat(.{});
    defer for (&reqs) |*r| r.deinit();
    var t1s: [n]u32 = undefined;
    for (0..n) |i| {
        const ef = try dsv41_model.enterForward(m, &reqs[i]);
        defer ef.endForward();
        const lg = try extend(m, ids[0..lens[i]], .last);
        defer _ = mlx.mlx_array_free(lg);
        const row = try sc_mod.hostF32(lg);
        var best: usize = 0;
        for (row, 0..) |v, j| if (v > row[best]) {
            best = j;
        };
        t1s[i] = @intCast(best);
    }

    // 1. Direct dsparkAttention NAX batch (including W=0 and W>0, qat on and off) vs non-NAX batch & solo NAX.
    for ([_]bool{ true, false }) |qat_on| {
        m.qat_on = qat_on;
        const li = m.cfg.layers;
        const rows_b = [n]usize{ 1, 2, 1, 3 };
        const p0s_b = [n]usize{ 0, 4, 9, 13 };
        const total_b: usize = 7;
        var pos_h: [total_b]i32 = undefined;
        var off: usize = 0;
        for (rows_b, p0s_b) |br, p0_i| {
            for (0..br) |k| {
                pos_h[off] = @intCast(p0_i + k);
                off += 1;
            }
        }
        const pos_all = try sc.ints(&pos_h, &.{ci(total_b)});
        var prng = std.Random.DefaultPrng.init(0x286a);
        const rnd = prng.random();
        const h_host = try testing.allocator.alloc(f32, total_b * m.cfg.dim);
        defer testing.allocator.free(h_host);
        for (h_host) |*v| v.* = rnd.floatNorm(f32) * 0.5;
        const h_all = try sc.astype(try sc.floats(h_host, &.{ ci(total_b), ci(m.cfg.dim) }), .bfloat16);
        var win_keys: [n]A = undefined;
        win_keys[0] = try sc.zeros(&.{ 0, ci(m.cfg.head_dim) }, .bfloat16); // W=0
        for (1..n) |i| {
            const st_i = &reqs[i].state.?;
            const win = @min(m.cfg.window, st_i.n);
            win_keys[i] = try st_i.ds[0].read(&sc, st_i.n - win, st_i.n);
        }
        const ds_b: mla.DsKeys = .{ .batch = .{ .keys = &win_keys, .rows = &rows_b, .p0s = &p0s_b, .pos = pos_all } };
        m.attn_nax = true;
        const out_nax = try mla.dsparkAttention(&sc, m.attnCtx(), li, h_all, ds_b, 0, null);
        m.attn_nax = false;
        const out_ref = try mla.dsparkAttention(&sc, m.attnCtx(), li, h_all, ds_b, 0, null);
        m.attn_nax = true;
        const gn = try hostRows(&sc, out_nax);
        defer testing.allocator.free(gn);
        const gr = try hostRows(&sc, out_ref);
        defer testing.allocator.free(gr);
        try compareCos("dsparkAttention NAX batch vs non-NAX batch", gn, gr, 1.0 / 32.0, 0.9999);
        // Also compare each request slice against solo NAX dsparkAttention.
        var r0: usize = 0;
        for (rows_b, win_keys, p0s_b) |br, wk, p0_i| {
            const r1 = r0 + br;
            const out_solo = try mla.dsparkAttention(&sc, m.attnCtx(), li, try sc.slice(h_all, 0, r0, r1), .{ .keys = wk }, p0_i, null);
            const gs = try hostRows(&sc, out_solo);
            defer testing.allocator.free(gs);
            try compare("dsparkAttention NAX batch vs solo NAX", gn[r0 * m.cfg.dim .. r1 * m.cfg.dim], gs, 1.0 / 64.0);
            r0 = r1;
        }
    }

    // 2. Full draftBatch NAX vs solo NAX draftMeasured (same NAX path + exact_matmul, qat off to avoid random
    // FP8 midpoint cliffs across 3 tiny MoE layers) and vs non-NAX at step 0 (shared prev = t1) across .conf and .full.
    m.qat_on = false;
    const blk = m.cfg.dspark.block;
    const widths = [n]u32{ 1, @min(blk, 2), 1, @min(blk, 3) };
    var rptrs: [n]*Request = undefined;
    for (0..n) |i| rptrs[i] = &reqs[i];

    for ([_]dsv41_forward.Heads{ .conf, .full }) |heads_mode| {
        m.attn_nax = true;
        var batched_nax: [n]Draft = undefined;
        var made_nax: usize = 0;
        defer for (batched_nax[0..made_nax]) |*d| d.deinit();
        try dsv41_forward.draftBatch(m, &rptrs, &t1s, &widths, heads_mode, &batched_nax);
        made_nax = n;

        m.attn_nax = false;
        var batched_ref: [n]Draft = undefined;
        var made_ref: usize = 0;
        defer for (batched_ref[0..made_ref]) |*d| d.deinit();
        try dsv41_forward.draftBatch(m, &rptrs, &t1s, &widths, heads_mode, &batched_ref);
        made_ref = n;

        m.attn_nax = true;
        for (0..n) |i| {
            const ef = try dsv41_model.enterForward(m, &reqs[i]);
            defer ef.endForward();
            var solo = try dsv41_forward.draftMeasured(m, t1s[i], heads_mode, widths[i], null);
            defer solo.deinit();
            try testing.expectEqualSlices(u32, solo.ids, batched_nax[i].ids);
            try testing.expectEqual(solo.conf.len, batched_nax[i].conf.len);
            try testing.expectEqual(solo.logits.len, batched_nax[i].logits.len);
            // On M5 NAX (`matmul.zig` #765), solo widths `<= 3` take SIMD `gemvWide` while batched width `7` routes
            // to NAX `fused_nax`, crossing the same SIMD-vs-NAX boundary as `batched_ref` vs `batched_nax` below.
            for (solo.conf, batched_nax[i].conf) |w, g| {
                try testing.expectApproxEqAbs(w, g, 5e-2 * @max(@as(f32, 1.0), @abs(w)));
            }
            // Step 0 shares identical prev = t1s[i] across NAX and non-NAX arms.
            try testing.expectApproxEqAbs(batched_ref[i].conf[0], batched_nax[i].conf[0], 5e-2 * @max(@as(f32, 1.0), @abs(batched_ref[i].conf[0])));
            if (heads_mode == .full) {
                try compareCos("draftBatch NAX vs solo NAX logits", batched_nax[i].logits, solo.logits, 2e-2, 0.9999);
                try compareCos("draftBatch NAX vs non-NAX step-0 logits", batched_nax[i].logits[0..m.cfg.vocab], batched_ref[i].logits[0..m.cfg.vocab], 5e-2, 0.999);
            }
        }
    }
}

const StreamCase = struct { L: usize, nb: usize, r: usize, tile: usize, distinct: usize, masked: bool = false };

fn expectSameInts(want: A, got: A) !void {
    const w = try sc_mod.hostI32(want);
    const g = try sc_mod.hostI32(got);
    try testing.expectEqualSlices(i32, w, g);
}

test "dsv41 index stream: the streamed top-k is the whole scores' top-k, order and ties included, and its block maxima the candidate mask's (release shapes)" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    if (!mlx.streamIsGpu(gpu)) return error.SkipZigTest;
    var sc = Scope.plain(testing.allocator, gpu);
    defer sc.deinit();
    var fake: Model = undefined;
    fake.fused = true;
    fake.trace = null;
    const IH = 32;
    const IHD = 128;
    const cases = [_]StreamCase{
        .{ .L = 128, .nb = 24576, .r = 2, .tile = 4096, .distinct = 700, .masked = true },
        .{ .L = 64, .nb = 24576, .r = 1, .tile = 4096, .distinct = 997, .masked = true },
        .{ .L = 40, .nb = 300, .r = 1, .tile = 64, .distinct = 37 },
        .{ .L = 17, .nb = 8200, .r = 2, .tile = 4096, .distinct = 8200 },
    };
    for (cases, 0..) |c, ci_| {
        var rows = try streamKeys(&sc, c.nb, c.distinct, 0x1d0 + ci_);
        defer rows.deinit();
        const p0 = c.nb * c.r - c.L;
        const q = try sc.astype(try sc_mod_randn(&sc, &.{ ci(c.L), IH, IHD }, 0x2d0 + ci_), .float32);
        const w = try sc.astype(try sc_mod_randn(&sc, &.{ ci(c.L), IH }, 0x3d0 + ci_), .bfloat16);
        const wscale: f32 = 1.0 / @sqrt(@as(f32, IHD)) / @sqrt(@as(f32, IH));
        const k = @min(512, c.nb);
        var lens_h: [256]i32 = undefined;
        for (lens_h[0..c.L], 0..) |*v, i| v.* = @intCast((p0 + i + 1) / c.r);
        const lens = try sc.ints(lens_h[0..c.L], &.{ ci(c.L), 1 });
        const keys = try rows.rows(&sc, c.nb);
        const scores = try kernels.indexScoresTile(&sc, try sc.astype(q, .bfloat16), keys, w, wscale, p0, c.r, 0);

        const got = try indexStream(&sc, &rows, c.nb, q, w, wscale, p0, c.r, k, c.tile, none, 8, if (c.masked) 2048 else 0, lens);
        try expectSameInts(try kernels.topkIndices(&sc, scores, k), got.idx);
        if (!c.masked) continue;

        const want_mask = try candidateBlocks(&sc, fake.fused, fake.trace, 0, scores, lens, 8, 2048);
        try testing.expect(want_mask.ctx != null);
        try expectSameInts(try sc.astype(want_mask, .int32), try sc.astype(got.cand, .int32));

        var o = mlx.mlx_array_new();
        const rep = try sc.res(mlx.mlx_repeat_axis(&o, want_mask, 8, -1, sc.s), &o);
        const held = try sc.where(try sc.slice(rep, -1, 0, c.nb), scores, try sc.f(-std.math.inf(f32)));
        const masked = try indexStream(&sc, &rows, c.nb, q, w, wscale, p0, c.r, k, c.tile, want_mask, 8, 0, lens);
        try expectSameInts(try kernels.topkIndices(&sc, held, k), masked.idx);
    }
}

// A later index source's picks over the candidate blocks' keys alone are the masked whole scan's, ties included (the
// keys repeat every 4096, so scores tie across blocks).
test "dsv41 indexer: a row's head weights are the same bytes alone and beside other rows at decode width" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const K = 5120;
    const H = 32;
    var differing: usize = 0;
    for (0..3) |trial| {
        var ts = sc.child();
        defer ts.deinit();
        const lin: Lin = .{ .w = try ts.astype(try kernels.randn(&ts, &.{ H, K }, .float32, 300 + trial, 0.04), .bfloat16) };
        const x = try ts.astype(try kernels.randn(&ts, &.{ ci(NARROW_ROWS), K }, .float32, 400 + trial, 2.0), .bfloat16);
        const together = try sc_mod.hostF32(try ts.astype(try indexWeights(&ts, true, &lin, x), .float32));
        for (0..NARROW_ROWS) |r| {
            const alone = try sc_mod.hostF32(try ts.astype(try indexWeights(&ts, true, &lin, try ts.slice(x, 0, r, r + 1)), .float32));
            for (alone, together[r * H ..][0..H]) |a, b| differing += @intFromBool(a != b);
        }
    }
    try testing.expectEqual(@as(usize, 0), differing);
}

test "dsv41 index decode: scoring the candidate blocks' keys picks what the masked whole scan picks" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    if (!mlx.streamIsGpu(gpu)) return error.SkipZigTest;
    var sc = Scope.plain(testing.allocator, gpu);
    defer sc.deinit();
    var fake: Model = undefined;
    fake.fused = true;
    fake.trace = null;
    const nb: usize = 24576;
    var rows = try streamKeys(&sc, nb, 4096, 0x4d0);
    defer rows.deinit();
    const pk = rows.pack.?;
    const codes = try sc.slice(rows.buf.array, 0, 0, nb);
    const scl = try sc.slice(rows.sbuf.array, 0, 0, nb);
    for ([_]usize{ 1, 4, 16 }) |L| {
        const q = try sc.astype(try sc_mod_randn(&sc, &.{ ci(L), 32, 128 }, 0x5d0 + L), .float32);
        const w = try sc.astype(try sc_mod_randn(&sc, &.{ ci(L), 32 }, 0x6d0), .bfloat16);
        const lens_h = try testing.allocator.alloc(i32, L);
        defer testing.allocator.free(lens_h);
        for (lens_h, 0..) |*v, i| v.* = @intCast(nb - L + i + 1);
        const lens = try sc.ints(lens_h, &.{ ci(L), 1 });
        const scores = try kernels.indexScoresPacked(&sc, q, codes, scl, w, 0.01, nb - L, 1, pk.mode, pk.group);
        const mask = try candidateBlocks(&sc, fake.fused, fake.trace, 0, scores, lens, 8, 2048);
        const ids = try candidateBlockIds(&sc, fake.fused, fake.trace, 0, scores, lens, 8, 2048);
        var o = mlx.mlx_array_new();
        const rep = try sc.res(mlx.mlx_repeat_axis(&o, mask, 8, -1, sc.s), &o);
        const masked = try sc.where(try sc.slice(rep, -1, 0, nb), scores, try sc.f(-std.math.inf(f32)));
        const want = try sc.where(try sc.lt(try topkRows(&sc, fake.fused, masked, 512), lens), try topkRows(&sc, fake.fused, masked, 512), try sc.i(-1));
        const gathered = try kernels.indexScoresGather(&sc, q, codes, scl, w, 0.01, nb - L, 1, pk.mode, pk.group, ids, 8);
        const keys = try kernels.candidateKeys(&sc, try topkRows(&sc, fake.fused, gathered, 512), ids, 8);
        const got = try sc.where(try sc.lt(keys, lens), keys, try sc.i(-1));
        try expectSameInts(want, got);
    }
}

/// The ids `--drop-expert` leaves out of layer `li` in the router tests: three per layer, one from each of the tiny
/// fixture's rate groups (ids 0..2, 3..5, 6..7), so no group empties.
pub fn testDropIds(li: usize) [3]u16 {
    return .{ @intCast(li % 3), @intCast(3 + (li + 1) % 3), @intCast(6 + li % 2) };
}

pub fn testDrop(layers: usize) !expert_usage.Drop {
    var ids: [64][3]u16 = undefined;
    var rows: [64][]const u16 = undefined;
    for (0..layers) |li| {
        ids[li] = testDropIds(li);
        rows[li] = &ids[li];
    }
    return expert_usage.fixedDrop(testing.allocator, 0, rows[0..layers]);
}

/// Every row of `h` through layer `li`'s router on `cut` (experts dropped) against `full`'s normal path: the picks are
/// the top-k of the kept experts, none dropped, and the weights are the normal path's on those picks.
fn expectMaskedRoute(sc: *Scope, full: *Model, cut: *Model, d: *const expert_usage.Drop, li: usize, h: A, exact: bool) !void {
    const c = &full.cfg;
    const k = c.top_k;
    const rows: usize = @intCast(dim(h, 0));
    const r = try router(sc, cut.moeCtx(), li, h, none, .{}, null, false);
    const idx = try sc_mod.hostI32(try sc.astype(r.idx, .int32));
    const wts = try sc_mod.hostF32(r.wts);

    // Bit for bit against the router's own tiled product; the fused kernel against a plain product, within its rounding.
    const logits = if (exact)
        try gateLogitsWide(sc, h, full.layers[li].gate_w)
    else
        try sc.matmul(try sc.astype(h, .float32), try sc.t2(try sc.astype(full.layers[li].gate_w, .float32)));
    const scores = try sc.op1(mlx.mlx_sqrt, try sc.op2(mlx.mlx_logaddexp, logits, try sc.f(0)));
    const sel = try sc_mod.hostF32(try sc.add(scores, full.layers[li].gate_bias));
    for (0..rows) |row| {
        var want: [8]bool = @splat(false);
        const best = sel[row * c.experts ..][0..8];
        for (0..k) |_| {
            var at: ?usize = null;
            for (0..c.experts) |e| {
                if (d.isDropped(li, e) or want[e]) continue;
                if (at == null or best[e] > best[at.?]) at = e;
            }
            want[at.?] = true;
        }
        var got: [8]bool = @splat(false);
        for (idx[row * k ..][0..k]) |e| {
            try testing.expect(!d.isDropped(li, @intCast(e)));
            got[@intCast(e)] = true;
        }
        try testing.expectEqualSlices(bool, &want, &got);
    }
    // The normal path's weights for these picks: sqrt-softplus score, normalized over the picks, times the scale.
    var w = try sc.takeAlong(scores, r.idx, -1);
    if (c.norm_topk and k > 1) w = try sc.div(w, try sc.add(try sc.sum(w, -1, true), try sc.f(1e-20)));
    const ref = try sc_mod.hostF32(try sc.mul(w, try sc.f(c.route_scale)));
    for (ref, wts) |a, b| {
        if (exact) try testing.expectEqual(a, b) else try testing.expectApproxEqRel(a, b, 1e-5);
    }
}

fn routerRows(sc: *Scope, dim_: usize, rows: usize, seed: u64) !A {
    const data = try testing.allocator.alloc(f32, rows * dim_);
    defer testing.allocator.free(data);
    var prng = std.Random.DefaultPrng.init(seed);
    for (data) |*v| v.* = prng.random().floatNorm(f32);
    return sc.floats(data, &.{ ci(rows), ci(dim_) });
}

test "dsv41 router: a bf16 router stays bf16 once loaded (DSV41_TINY)" {
    try mlx.requireGpu();
    const m = try HeldModels.tinyGpuF32Dspark();
    for (m.layers) |ly| try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(ly.gate_w));
}

test "dsv41 drop: the router with experts masked picks the top-k of the kept experts and weights them as the normal path, bit for bit on the CPU stream (DSV41_TINY)" {
    const dir = try fixtureDir();
    const full = try HeldModels.tinyCpuF32();
    const s = full.s;
    var d = try testDrop(full.cfg.layers);
    defer d.deinit();
    const cut = try tinyModel(dir, .{ .act = .float32, .experts = false, .drop = &d }, s);
    defer cut.deinit();
    cut.fused = false;
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const h = try routerRows(&sc, full.cfg.dim, 24, 0xd20b);
    for (0..full.cfg.layers) |li| try expectMaskedRoute(&sc, full, cut, &d, li, h, true);
}

test "dsv41 drop: the fused router kernel masks the same experts and weights the picks within the kernel's rounding (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try fixtureDir();
    const s = mlx.gpuStream();
    const full = try HeldModels.tinyGpuF32();
    var d = try testDrop(full.cfg.layers);
    defer d.deinit();
    const cut = try tinyModel(dir, .{ .act = .float32, .experts = false, .drop = &d }, s);
    defer cut.deinit();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    // One row is the GEMV width, more is the matmul one.
    for ([_]usize{ 1, 24 }) |rows| {
        const h = try routerRows(&sc, full.cfg.dim, rows, 0xd20c + rows);
        for (0..full.cfg.layers) |li| try expectMaskedRoute(&sc, full, cut, &d, li, h, false);
    }
}

test "dsv41 drop: the backbone routers mask their dropped experts and a DSpark stage's router masks none (DSV41_TINY)" {
    const dir = try fixtureDir();
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    var d = try testDrop(8);
    defer d.deinit();
    const m = try tinyModel(dir, .{ .act = .float32, .experts = false, .dspark = true, .drop = &d }, s);
    defer m.deinit();
    try testing.expectEqual(@as(usize, 8), m.cfg.layers);
    for (m.layers, 0..) |*ly, li| {
        const bias = try sc_mod.hostF32(ly.gate_bias);
        for (bias, 0..) |v, e| {
            const masked = li < m.cfg.layers and d.isDropped(li, e);
            try testing.expectEqual(masked, v == -std.math.inf(f32));
            try testing.expect(masked or std.math.isFinite(v));
        }
    }
    try testing.expect(m.layers.len > m.cfg.layers);
}

// ── image input ──

/// A tiny model on the CPU stream whose layers all carry an image routing bias far from the text one, and the
/// token id its image spans use.
fn visionTinyModel(dir: []const u8, s: S) !struct { m: *Model, image_id: u32 } {
    const m = try tinyModel(dir, .{ .act = .float32, .qat = false }, s);
    errdefer m.deinit();
    const image_id: u32 = m.cfg.vocab - 1;
    m.cfg.image_token_id = image_id;
    for (m.layers[0..m.cfg.layers]) |*ly| {
        const bias = try sc_mod.hostF32(ly.gate_bias);
        const shifted = try testing.allocator.alloc(f32, bias.len);
        defer testing.allocator.free(shifted);
        for (bias, shifted, 0..) |b, *o, e| o.* = b + (if (e % 2 == 0) @as(f32, 6) else -6);
        var lc = m.loadCtx();
        ly.gate_bias_vl = try lc.own(mlx.mlx_array_new_data(shifted.ptr, &[_]c_int{ 1, ci(bias.len) }, 2, .float32));
    }
    return .{ .m = m, .image_id = image_id };
}

test "dsv41 vision: the span rows replace the embeddings, and the logits are the same however the prompt is chunked (DSV41_TINY)" {
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    w_mod.shared().exact_matmul = true;
    defer w_mod.shared().exact_matmul = false;
    const t = try HeldModels.visionCpuF32();
    const m = t.m;
    var sc = Scope.plain(testing.allocator, m.s);
    defer sc.deinit();
    const base = try tokens(&sc, &fx);
    defer testing.allocator.free(base);
    const ids = try testing.allocator.dupe(u32, base[0..TINY_S]);
    defer testing.allocator.free(ids);
    for (ids[5..15]) |*id| id.* = t.image_id; // ten image rows, split by every chunk cut below
    const rows = try routerRows(&sc, m.cfg.dim, 10, 0x1a6e);

    const whole = try extendVision(m, ids, .last, 64, .{ .rows = rows, .offset = 0 });
    defer _ = mlx.mlx_array_free(whole);
    const want = try hostRows(&sc, whole);
    defer testing.allocator.free(want);

    resetState(m);
    var got: []f32 = &.{};
    defer testing.allocator.free(got);
    var at: usize = 0;
    var consumed: usize = 0;
    for ([_]usize{ 8, 16, 40 }) |end| {
        const chunk = ids[at..end];
        const logits = try extendVision(m, chunk, .last, 5, .{ .rows = rows, .offset = consumed });
        defer _ = mlx.mlx_array_free(logits);
        consumed += imageRows(m, chunk);
        testing.allocator.free(got);
        got = try hostRows(&sc, logits);
        at = end;
    }
    try testing.expectEqual(@as(usize, 10), consumed);
    try compare("image prompt in chunks", got, want, 2e-3);

    // The rows are what the trunk reads: other rows, other logits.
    resetState(m);
    const other = try extendVision(m, ids, .last, 64, .{ .rows = try routerRows(&sc, m.cfg.dim, 10, 0x2b7f), .offset = 0 });
    defer _ = mlx.mlx_array_free(other);
    const moved = try hostRows(&sc, other);
    defer testing.allocator.free(moved);
    var worst: f32 = 0;
    for (moved, want) |a, b| worst = @max(worst, @abs(a - b));
    try testing.expect(worst > 1e-3);
}

test "dsv41 vision: an image id with no row behind it is a plain token, in a request without images as after the last row of one with them (DSV41_TINY)" {
    w_mod.shared().exact_matmul = true;
    defer w_mod.shared().exact_matmul = false;
    const t = try HeldModels.visionCpuF32();
    var sc = Scope.plain(testing.allocator, t.m.s);
    defer sc.deinit();
    const ids = [_]u32{ 3, t.image_id, t.image_id, 4, 5 };
    const spent: VisionRows = .{ .rows = try routerRows(&sc, t.m.cfg.dim, 2, 7), .offset = 2 };
    var logits: [3][]f32 = undefined;
    var made: usize = 0;
    defer for (logits[0..made]) |l| testing.allocator.free(l);
    // The whole prompt without images, the same with a request's rows already taken, and the id fed alone as a
    // token the model emitted.
    for ([_]?VisionRows{ null, spent, null }, 0..) |vision, which| {
        resetState(t.m);
        var last: A = none;
        defer _ = mlx.mlx_array_free(last);
        if (which == 2) {
            for (ids) |id| {
                _ = mlx.mlx_array_free(last);
                last = try extendVision(t.m, &.{id}, .last, 64, vision);
            }
        } else last = try extendVision(t.m, &ids, .last, 64, vision);
        logits[which] = try hostRows(&sc, last);
        made += 1;
    }
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(logits[0]), std.mem.sliceAsBytes(logits[1]));
    try compare("an image id fed alone", logits[2], logits[0], 2e-3);
    // Its Engram id stays the dead one, as a restored prefix rebuilds it from the ids alone.
    try testing.expectEqual(@as(usize, 2), std.mem.count(u32, (try ensureState(t.m)).hist.items, &.{engram.Hash.DEAD}));
}

test "dsv41 vision: a pack without the image bias, or a span longer than its rows, is refused by name (DSV41_TINY)" {
    const t = try HeldModels.visionCpuF32();
    var sc = Scope.plain(testing.allocator, t.m.s);
    defer sc.deinit();
    const ids = [_]u32{ 3, t.image_id, t.image_id, 4 };
    const bias = t.m.layers[2].gate_bias_vl;
    defer t.m.layers[2].gate_bias_vl = bias;
    t.m.layers[2].gate_bias_vl = none;
    const rows = try routerRows(&sc, t.m.cfg.dim, 2, 7);
    try expectError(error.Dsv41VisionBiasMissing, extendVision(t.m, &ids, .last, 64, .{ .rows = rows, .offset = 0 }));
    t.m.layers[2].gate_bias_vl = bias;
    resetState(t.m);
    try expectError(error.Dsv41VisionRowsShort, extendVision(t.m, &ids, .last, 64, .{ .rows = rows, .offset = 1 }));
}

test "dsv41 vision: an image row picks its experts by the image bias, a text row by the text one (DSV41_TINY)" {
    const t = try HeldModels.visionCpuF32();
    const m = t.m;
    var sc = Scope.plain(testing.allocator, m.s);
    defer sc.deinit();
    const n = 6;
    const h = try routerRows(&sc, m.cfg.dim, n, 0x51de);
    const flags = [n]bool{ true, false, true, false, false, true };
    const img = try sc.keep(mlx.mlx_array_new_data(&flags, &[_]c_int{n}, 1, .bool_));
    var moved = false;
    for (0..m.cfg.layers) |li| {
        const ly = &m.layers[li];
        const k = ly.top_k;
        const text = try router(&sc, m.moeCtx(), li, h, none, .{}, null, false);
        const mixed = try router(&sc, m.moeCtx(), li, h, img, .{}, null, false);
        const saved = ly.gate_bias;
        defer ly.gate_bias = saved;
        ly.gate_bias = ly.gate_bias_vl;
        const vl = try router(&sc, m.moeCtx(), li, h, none, .{}, null, false);
        ly.gate_bias = saved;
        const mixed_idx = try sc_mod.hostI32(try sc.astype(mixed.idx, .int32));
        const text_idx = try sc_mod.hostI32(try sc.astype(text.idx, .int32));
        const vl_idx = try sc_mod.hostI32(try sc.astype(vl.idx, .int32));
        const mixed_wts = try sc_mod.hostF32(mixed.wts);
        const text_wts = try sc_mod.hostF32(text.wts);
        for (flags, 0..) |is_img, row| {
            const want = if (is_img) vl_idx else text_idx;
            try testing.expectEqualSlices(i32, want[row * k ..][0..k], mixed_idx[row * k ..][0..k]);
            if (!is_img) try testing.expectEqualSlices(f32, text_wts[row * k ..][0..k], mixed_wts[row * k ..][0..k]);
            if (is_img and !std.mem.eql(i32, vl_idx[row * k ..][0..k], text_idx[row * k ..][0..k])) moved = true;
        }
    }
    try testing.expect(moved);
}

test "dsv41 vision: the Engram write leaves an image row's stream untouched (DSV41_TINY)" {
    const t = try HeldModels.visionCpuF32();
    const m = t.m;
    var sc = Scope.plain(testing.allocator, m.s);
    defer sc.deinit();
    const e = &m.engrams[0];
    const n = 5;
    const cols = m.cfg.engram.cols() * m.cfg.engram.head_dim;
    const x = try sc.reshape(try routerRows(&sc, m.cfg.hc_mult * m.cfg.dim, n, 0xe9), &.{ n, ci(m.cfg.hc_mult), ci(m.cfg.dim) });
    const rows = try routerRows(&sc, cols, n, 0xe10);
    const flags = [n]bool{ false, true, true, false, true };
    const img = try sc.keep(mlx.mlx_array_new_data(&flags, &[_]c_int{n}, 1, .bool_));
    const text = try sc_mod.hostF32(try engramWrite(&sc, m.moeCtx(), e, x, rows, none));
    const mixed = try sc_mod.hostF32(try engramWrite(&sc, m.moeCtx(), e, x, rows, img));
    const plain = try sc_mod.hostF32(x);
    const per = m.cfg.hc_mult * m.cfg.dim;
    for (flags, 0..) |is_img, row| {
        const want = if (is_img) plain else text;
        try testing.expectEqualSlices(f32, want[row * per ..][0..per], mixed[row * per ..][0..per]);
    }
    try testing.expect(!std.mem.eql(f32, text[0..per], plain[0..per]));
}

test "dsv41 vision: an image token takes no part in an n-gram, in the pass and in a restored history (DSV41_TINY)" {
    const t = try HeldModels.visionCpuF32();
    try testing.expectEqual(engram.Hash.DEAD, t.m.compressedId(t.image_id));
    try testing.expect(t.m.compressedId(t.image_id - 1) != engram.Hash.DEAD);
    try testing.expectEqual(@as(usize, 2), imageRows(t.m, &.{ 1, t.image_id, 2, t.image_id }));
}

test "dsv41 vision: the CED replay keeps the image mask of the rows it replays (DSV41_TINY)" {
    const dir = try fixtureDir();
    var fx = try loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const t = try HeldModels.visionCpuF32();
    const m = t.m;
    var sc = Scope.plain(testing.allocator, m.s);
    defer sc.deinit();
    const base = try tokens(&sc, &fx);
    defer testing.allocator.free(base);
    const split = m.ced_split orelse return error.TestUnexpectedResult;
    const w: usize = m.cfg.window;
    const ids = try testing.allocator.dupe(u32, base[0..TINY_S]);
    defer testing.allocator.free(ids);
    try testing.expect(ids.len > w);
    // The span straddles the replay's first row: encoder rows and replayed rows both hold image positions.
    const first = ids.len - w - 3;
    for (ids[first .. first + 8]) |*id| id.* = t.image_id;
    const rows = try routerRows(&sc, m.cfg.dim, 8, 0xced1);
    const st = try ensureState(m);
    var pass = try beginPassWith(m, st, ids, st.n, 5, .{ .rows = rows, .offset = 0 });
    defer pass.deinit(m.gpa);
    try testing.expectEqual(ids.len, dim(pass.img, 0));
    planCed(m, &pass, .last);
    try testing.expectEqual(@as(?usize, w), pass.tail);
    for (0..split + 1) |li| try passLayer(m, &pass, li);
    try testing.expectEqual(w, dim(pass.img, 0));
    const got = try sc_mod.hostI32(try sc.astype(pass.img, .int32));
    for (got, ids[ids.len - w ..]) |g, id| try testing.expectEqual(@as(i32, @intFromBool(id == t.image_id)), g);
    try testing.expect(std.mem.indexOfScalar(i32, got, 1) != null and std.mem.indexOfScalar(i32, got, 0) != null);
}

fn stqFixtureDir() ![]const u8 {
    return std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
}

test "dsv41 owned: every weight array of an STQ load with DSpark lies in a sushi-owned region (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqFixtureDir();
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    const min = model_mod.shared().import_min_bytes;
    model_mod.shared().import_min_bytes = 1;
    defer model_mod.shared().import_min_bytes = min;
    const m = try tinyModel(dir, .{ .act = .bfloat16, .experts = false, .dspark = true }, cpu);
    defer m.deinit();
    // The rope tables and Engram's q.k product are built by MLX ops from a few KiB.
    var mlx_made: std.ArrayList(?*anyopaque) = .empty;
    defer mlx_made.deinit(testing.allocator);
    try mlx_made.appendSlice(testing.allocator, &.{ m.rope_plain.freqs.ctx, m.rope_yarn.freqs.ctx });
    for (m.engrams) |e| try mlx_made.append(testing.allocator, e.qk.ctx);
    var outside: usize = 0;
    for (m.owned.items) |a| {
        try mlx.check(mlx.mlx_array_eval(a));
        const ptr = if (mlx.engine.isOurs(a)) mlx.engine.storePointer(a) else mlx.mlx_array_data_uint8(a);
        if (ptr != null and model_weights.ownsPointer(ptr)) continue;
        outside += 1;
        try testing.expect(std.mem.indexOfScalar(?*anyopaque, mlx_made.items, a.ctx) != null);
    }
    try testing.expectEqual(mlx_made.items.len, outside);
    for (m.dspark.?.stq) |rb| for (rb.storage()[0..9]) |a| {
        const ptr = if (mlx.engine.isOurs(a)) mlx.engine.storePointer(a) else mlx.mlx_array_data_uint8(a);
        try testing.expect(ptr != null and model_weights.ownsPointer(ptr));
    };
    try testing.expect(m.built.ragged > 0 and m.built.widened > 0 and m.built.stacks > 0);
    const audit = try memoryAudit(m.gpa, m.owned.items, if (m.dspark) |*ds| ds else null);
    try testing.expectEqual(outside, audit.pool_arrays);
    try testing.expectEqual(@as(usize, 0), audit.mlx_arrays);
}

test "dsv41 embed: a row gathered on the GPU is the dequantized stored row, for host and lazy ids" {
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    const rows: usize = 40;
    const words: usize = 8;
    const groups: usize = 2;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |sdtype| {
        const esize: usize = if (sdtype == .float32) 4 else 2;
        var w: [rows * words]u32 = undefined;
        for (&w, 0..) |*x, i| x.* = @truncate((i *% 2654435761) >> 3);
        var sb: [2][rows * groups * 4]u8 = undefined;
        for (&sb, 0..) |*b, k| for (b[0 .. rows * groups * esize], 0..) |*byte, i| {
            byte.* = @truncate((i + k * 7) *% 2654435761 >> 7);
            // A scale or bias is a finite number of about 1 (the top byte of a little-endian float).
            if (i % esize == esize - 1) byte.* = 0x30 | (byte.* & 0x0f);
        };
        var sc = Scope.plain(testing.allocator, cpu);
        defer sc.deinit();
        const shape = [_]c_int{ rows, groups };
        const sa = try sc.keep(mlx.mlx_array_new_data(&sb[0], &shape, 2, sdtype));
        const ba = try sc.keep(mlx.mlx_array_new_data(&sb[1], &shape, 2, sdtype));
        const wa = try sc.keep(mlx.mlx_array_new_data(&w, &[_]c_int{ rows, words }, 2, .uint32));
        const resident: Embed = .{ .w = wa, .scales = try sc.astype(sa, .bfloat16), .biases = try sc.astype(ba, .bfloat16), .bits = 4, .group = 32 };
        try testing.expectEqual(rows, resident.vocab());
        var ids: [70]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast((i * 13 + i / 7) % rows);
        ids[0] = 0;
        ids[1] = rows - 1;
        ids[2] = 0;
        for ([_]usize{ 1, 3, ids.len }) |n| {
            var as_i32: [70]i32 = undefined;
            for (ids[0..n], as_i32[0..n]) |id, *o| o.* = @intCast(id);
            const id_arr = try sc.ints(as_i32[0..n], &.{@intCast(n)});
            // What a row read from the shard went through: its stored bytes as arrays of their own, cast, dequantized.
            var rw: [70 * words]u32 = undefined;
            var rs: [2][70 * groups * 4]u8 = undefined;
            for (ids[0..n], 0..) |id, i| {
                @memcpy(rw[i * words ..][0..words], w[id * words ..][0..words]);
                for (0..2) |k| @memcpy(rs[k][i * groups * esize ..][0 .. groups * esize], sb[k][id * groups * esize ..][0 .. groups * esize]);
            }
            const rshape = [_]c_int{ @intCast(n), groups };
            const rwa = try sc.keep(mlx.mlx_array_new_data(&rw, &[_]c_int{ @intCast(n), words }, 2, .uint32));
            const rsa = try sc.keep(mlx.mlx_array_new_data(&rs[0], &rshape, 2, sdtype));
            const rba = try sc.keep(mlx.mlx_array_new_data(&rs[1], &rshape, 2, sdtype));
            const want = try hostRows(&sc, try resident.dequantRows(&sc, rwa, try sc.astype(rsa, .bfloat16), try sc.astype(rba, .bfloat16), .bfloat16));
            defer testing.allocator.free(want);
            const got = try hostRows(&sc, try resident.rows(&sc, id_arr, .bfloat16));
            defer testing.allocator.free(got);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
            const lazy = try hostRows(&sc, try resident.rows(&sc, try sc.add(id_arr, try sc.i(0)), .bfloat16));
            defer testing.allocator.free(lazy);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(lazy));
            try testing.expect(std.mem.indexOfNone(u8, std.mem.sliceAsBytes(want), &.{0}) != null);
        }
    }
}

test "dsv41 submit: arrays riding the picks' submit are computed with it, and the hc split's bytes are the split evaluated alone" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const eps = try kernels.hcEps(&sc, 1e-6, 1e-6);
    var prng = std.Random.DefaultPrng.init(0x64a1);
    const rnd = prng.random();
    for ([_]f32{ 0.05, 1.0, 40.0 }) |mag| {
        var z: [24]f32 = undefined;
        for (&z) |*v| v.* = (rnd.float(f32) * 2 - 1) * mag;
        const alone = try kernels.hcSplitZ(&sc, try sc.floats(&z, &.{ 1, 24 }), 4, 20, eps);
        const want = [_][]const f32{ try sc_mod.hostF32(alone.pre), try sc_mod.hostF32(alone.post), try sc_mod.hostF32(alone.comb) };
        const rode = try kernels.hcSplitZ(&sc, try sc.floats(&z, &.{ 1, 24 }), 4, 20, eps);
        const idx = try sc.add(try sc.floats(&z, &.{ 1, 24 }), try sc.f(1));
        try submitWith(idx, &.{ rode.pre, rode.post, rode.comb });
        try mlx.check(mlx.mlx_array_eval(idx));
        for ([_]A{ rode.pre, rode.post, rode.comb }) |a| {
            var ready = false;
            try mlx.check(mlx._mlx_array_is_available(&ready, a));
            try testing.expect(ready);
        }
        const got = [_][]const f32{ try sc_mod.hostF32(rode.pre), try sc_mod.hostF32(rode.post), try sc_mod.hostF32(rode.comb) };
        for (got, want) |g, w| try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(w), std.mem.sliceAsBytes(g));
    }
}

test "dsv41 profile: a stage mark evaluates every live array it is given and skips the empty ones" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const a = try sc.add(try sc.floats(&.{ 1, 2 }, &.{2}), try sc.f(1));
    const b = try sc.mul(try sc.floats(&.{ 3, 4 }, &.{2}), try sc.f(2));
    var pf = Profile.init(false);
    try pf.mark(.indexer, &.{ a, none, b });
    for ([_]A{ a, b }) |x| {
        var avail = false;
        _ = mlx._mlx_array_is_available(&avail, x);
        try testing.expect(avail);
    }
}

test "dsv41 pipeline: the ring hands back the oldest layer once more than the depth are in flight" {
    const h = struct {
        fn at(i: usize) A {
            return .{ .ctx = @ptrFromInt(i) };
        }
    };
    var ring: Inflight = .{};
    try testing.expectEqual(@as(?A, null), ring.push(2, h.at(1)));
    try testing.expectEqual(@as(?A, null), ring.push(2, h.at(2)));
    try testing.expectEqual(h.at(1).ctx, ring.push(2, h.at(3)).?.ctx);
    try testing.expectEqual(@as(usize, 2), ring.n);
    for (4..4 + 2 * pipe_max) |i| try testing.expectEqual(h.at(i - 2).ctx, ring.push(2, h.at(i)).?.ctx);
    try testing.expectEqual(h.at(2 + 2 * pipe_max).ctx, ring.pop().?.ctx);
    try testing.expectEqual(h.at(3 + 2 * pipe_max).ctx, ring.pop().?.ctx);
    try testing.expectEqual(@as(?A, null), ring.pop());
    try testing.expectEqual(@as(usize, 0), ring.n);
}

test "dsv41 rows a restore reserves at served geometry on MLX fit the bill of the request they serve" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var sc = Scope.plain(std.testing.allocator, s);
    defer sc.deinit();
    const prompt_len: usize = 4096;
    const ratio: usize = 4;
    const billed = dsv41_snapshot.billedRows(ratio, prompt_len);
    // The compressed KV (head_dim 512, FP4 E4M3 group 16) and the index keys (128, UE8M0 group 32) of a ratio-4 layer.
    for ([_][2]usize{ .{ 512, 16 }, .{ 128, 32 } }) |g| {
        var rows = Rows{ .width = g[0], .dtype = .bfloat16, .pack = .{ .mode = if (g[1] == 16) .fp4_e4m3 else .fp4_ue8m0, .group = g[1] } };
        defer rows.deinit();
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_ones(&x, &[_]c_int{ @intCast(prompt_len / ratio), @intCast(g[0]) }, 2, .bfloat16, s));
        try rows.append(&sc, x);
        try rows.reserve(s);
        try std.testing.expectEqual(true, rows.fitsBill(billed, s));
        // A store on the grid one step past the bill's rows is not the bill's.
        try std.testing.expectEqual(false, rows.fitsBill(rows.used - 1, s));
    }
}

test "dsv41 rows on MLX append in place when MLX's pool holds buffers a page past them, and the grid adds under one step" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var sc = Scope.plain(std.testing.allocator, s);
    defer sc.deinit();
    // A 512-wide BF16 compressed-KV layer (1 KiB a row): 3,000 rows, then single rows until the store grows by its
    // sixteenth: 3,187 rows are 199.2 pages, a free 201-page buffer is theirs and MLX never donates it; on the grid
    // the grow takes 3,200 rows, 200 pages, and the same buffer is donated.
    var rows: Rows = .{ .width = 512, .dtype = .bfloat16 };
    defer rows.deinit();
    var big = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(big);
    try mlx.check(mlx.mlx_ones(&big, &[_]c_int{ 3000, 512 }, 2, .bfloat16, s));
    var one = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(one);
    try mlx.check(mlx.mlx_ones(&one, &[_]c_int{ 1, 512 }, 2, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(big));
    try mlx.check(mlx.mlx_array_eval(one));
    try rows.append(&sc, big);
    try mlx.check(mlx.mlx_array_eval(rows.buf.array));
    try mlx.check(mlx.mlx_synchronize(s));
    try @import("../test_support.zig").seedMlxPool(s, 201 * 16384, 16);
    const before = rows.cap;
    var grown_at: ?[*]const u8 = null;
    var after: usize = 0;
    var moved: usize = 0;
    while (after < 5) {
        try rows.append(&sc, one);
        try mlx.check(mlx.mlx_array_eval(rows.buf.array));
        try mlx.check(mlx.mlx_synchronize(s));
        if (rows.cap == before) continue;
        const p = mlx.mlx_array_data_uint8(rows.buf.array);
        if (grown_at) |g| {
            if (p != g) moved += 1;
            after += 1;
        } else grown_at = p;
    }
    try std.testing.expectEqual(@as(usize, 0), moved);
    const asked = before + before / cfg_mod.rows_grow_div;
    try std.testing.expect((rows.cap - asked) * 1024 < mlx_pages.gridStepBytes(&.{1024}));
}

/// A packed store of two parts (codes `[cap, 16]`, scales `[cap, 2]`) holding `used` rows of `codes`/`scales`, on `s`.
fn twoPartStore(cap: usize, used: usize, codes: []const u8, scales: []const u8, s: S) !Rows {
    var rows = Rows{ .width = 32, .dtype = .bfloat16, .pack = .{ .mode = .fp4_e4m3, .group = 16 } };
    errdefer rows.deinit();
    try rows.regrow(cap, s);
    const c = try mlx.newData(codes.ptr, &[_]c_int{ ci(used), 16 }, .uint8);
    defer _ = mlx.mlx_array_free(c);
    const sc_ = try mlx.newData(scales.ptr, &[_]c_int{ ci(used), 2 }, .uint8);
    defer _ = mlx.mlx_array_free(sc_);
    try Rows.put(&rows.buf, c, 0, s);
    try Rows.put(&rows.sbuf, sc_, 0, s);
    rows.used = used;
    return rows;
}

/// Every part of `rows` is `rows.cap` rows long, and its first `rows.used` rows are `codes` and `scales`.
fn expectPartsAgree(rows: *const Rows, codes: []const u8, scales: []const u8, s: S) !void {
    for ([_]mlx_pages.InPlace{ rows.buf, rows.sbuf }, [_][]const u8{ codes, scales }, [_]c_int{ 16, 2 }) |part, want, cols| {
        try std.testing.expectEqual(ci(rows.cap), mlx.getShape(part.array)[0]);
        var head = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(head);
        try mlx.check(mlx.mlx_slice(&head, part.array, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ ci(rows.used), cols }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_contiguous(&flat, head, false, s));
        try mlx.check(mlx.mlx_array_eval(flat));
        const got = mlx.mlx_array_data_uint8(flat) orelse return error.HostRead;
        try std.testing.expectEqualSlices(u8, want[0 .. rows.used * @as(usize, @intCast(cols))], got[0 .. rows.used * @as(usize, @intCast(cols))]);
    }
}

test "dsv41 rows: a grow that fails at any MLX call leaves both parts, the rows and the cap as they were, upward and down, and frees what it built" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    var codes: [128 * 16]u8 = undefined;
    for (&codes, 0..) |*v, i| v.* = @intCast((i % 251) + 1);
    var scales: [128 * 2]u8 = undefined;
    for (&scales, 0..) |*v, i| v.* = @intCast((i % 241) + 1);
    const settled = @import("../test_support.zig").mlxSettledActiveBytes;

    // Upward: 64 rows in a store of 64, regrown to 128 as a reserve or bind does (written now) and as an append does
    // (left pending). Down: 10 rows in a store of 2048, two pool pages of codes, trimmed to `reserve`'s 64 in one.
    const Case = struct { cap: usize, used: usize, to: usize, trim: bool, written: bool = true, min_calls: usize };
    const cases = [_]Case{
        .{ .cap = 64, .used = 64, .to = 128, .trim = false, .min_calls = 6 },
        .{ .cap = 64, .used = 64, .to = 128, .trim = false, .written = false, .min_calls = 4 },
        .{ .cap = 2048, .used = 10, .to = 64, .trim = true, .min_calls = 6 },
    };
    for (cases) |c| {
        const base = settled(s);
        var calls: usize = 0;
        var k: u64 = 1;
        while (true) : (k += 1) {
            var rows = try twoPartStore(c.cap, c.used, &codes, &scales, s);
            defer rows.deinit();
            mlx.fault.arm(k);
            const res = if (c.trim) rows.trim(s) else rows.growTo(c.to, s, c.written);
            const fired = mlx.fault.didFire();
            mlx.fault.disarm();
            if (!fired) {
                try res;
                try std.testing.expectEqual(c.to, rows.cap);
                try expectPartsAgree(&rows, &codes, &scales, s);
                break;
            }
            calls += 1;
            try expectError(error.TensorError, res);
            try std.testing.expectEqual(c.cap, rows.cap);
            try std.testing.expectEqual(c.used, rows.used);
            try expectPartsAgree(&rows, &codes, &scales, s);
            // The store is still one a grow takes: the same grow, unarmed, lands every part at once.
            try if (c.trim) rows.trim(s) else rows.growTo(c.to, s, c.written);
            try std.testing.expectEqual(c.to, rows.cap);
            try expectPartsAgree(&rows, &codes, &scales, s);
        }
        // Each part makes a buffer, slices its rows and writes them, and a written grow evaluates each part.
        try std.testing.expect(calls >= c.min_calls);
        try std.testing.expectEqual(base, settled(s));
    }
}

test "dsv41 rows: nine through sixteen joined queries and KV inputs keep their solo stacked K5 projections at release shape" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    sc.rows = .{ .exact = true, .wide = true };
    var rnd = std.Random.DefaultPrng.init(0x451a);
    var q = try exl3.synth.makeBank(rnd.random(), 5120, 1280, .{ 80, 80, 80 }, 1, 0.02, 1);
    defer exl3.synth.freeBank(&q);
    var kv = try exl3.synth.makeBank(rnd.random(), 5120, 512, .{ 80, 80, 80 }, 1, 0.02, 1);
    defer exl3.synth.freeBank(&kv);
    const dec = exl3.format.Decode.tabled(.spec1, .w15);
    var ly: Layer = undefined;
    ly.lora = null;
    ly.wq_a = .{ .w = none, .stq = .{ .p = q.gate, .dec = dec } };
    ly.wkv = .{ .w = none, .stq = .{ .p = kv.gate, .dec = dec } };
    ly.in_shared = .{ .count = 2, .cols = .{ 0, 1280, 1792, 1792, 1792 }, .p = .{
        .trellis = try sc.contiguous(try sc.concat(&.{ q.gate.trellis, kv.gate.trellis }, 2)),
        .suh = try sc.concat(&.{ q.gate.suh, kv.gate.suh }, 0),
        .svh = try sc.concat(&.{ q.gate.svh, kv.gate.svh }, 1),
    } };
    ly.q_norm = try sc.astype(try kernels.randn(&sc, &.{1280}, .float32, 7142, 1), .bfloat16);
    var m: Model = .{
        .gpa = testing.allocator,
        .s = sc.s,
        .cfg = .{ .eps = 1e-6 },
        .act = .bfloat16,
        .qat_on = true,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
    };
    const x = try sc.astype(try kernels.randn(&sc, &.{ 16, 5120 }, .float32, 7141, 2), .bfloat16);
    const norm: exl3.project_rows.Norm = .{ .w = ly.q_norm, .eps = try kernels.hcEps(&sc, m.cfg.eps, m.cfg.hc_eps), .cols = 1280 };
    var joined: [8][3]A = undefined;
    for (&joined, 9..) |*result, width| {
        result.* = try attnQuery(&sc, m.attnCtx(), &ly, try sc.slice(x, 0, 0, width), m.maxJoinedRows());
    }
    const Capture = struct {
        fn query(ctx: *anyopaque, _: usize, kind: dsv41_model.TapKind, value: A) !void {
            if (kind != .q_lora) return error.UnexpectedTap;
            const dst: *A = @ptrCast(@alignCast(ctx));
            dst.* = w_mod.handle(value);
            return error.Captured;
        }
        fn unexpected(_: *anyopaque, _: usize, _: A, _: A) !void {
            return error.UnexpectedTap;
        }
    };
    var layer_states: [1]LState = undefined;
    var state: State = .{ .gpa = testing.allocator, .layers = &layer_states };
    var shared = try Shared.init(testing.allocator, 1);
    defer shared.deinit(testing.allocator);
    var layers = [_]Layer{ly};
    m.layers = &layers;
    m.profile = null;
    m.rope_plain = .{ .freqs = none };
    m.fused = true;
    m.dspark_exact = true;
    sc.rows = m.rowsOf(.verify);
    var verified: [8]A = undefined;
    for (&verified, 9..) |*result, width| {
        var capture = none;
        m.tap = dsv41_model.Tap.init(&capture, Capture.query, Capture.unexpected, Capture.unexpected);
        try expectError(error.Captured, attention(&sc, m.attnCtx(), &state, 0, try sc.slice(x, 0, 0, width), 0, &shared, width, null));
        result.* = try sc.keep(capture);
    }
    m.tap = null;
    var solos: [16][2]A = undefined;
    var solo_made: usize = 0;
    defer for (solos[0..solo_made]) |pair| for (pair) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (&solos, 0..) |*pair, row| {
        pair.* = .{ none, none };
        const input = try sc.slice(x, 0, row, row + 1);
        try testing.expect(try exl3.linear.linearSharedNormed(sc.s, input, ly.in_shared.?, dec, pair, .{ .rows = .{ .exact = true } }, norm));
        solo_made += 1;
    }
    var joined_f: [8][2]A = undefined;
    var verified_f: [8]A = undefined;
    var solo_f: [16][2]A = undefined;
    var batch: [8 * 2 + 8 + 16 * 2]A = undefined;
    var nb: usize = 0;
    for (joined, 0..) |result, wi| {
        for (0..2) |p| {
            joined_f[wi][p] = try sc.astype(result[p], .float32);
            batch[nb] = joined_f[wi][p];
            nb += 1;
        }
        verified_f[wi] = try sc.astype(verified[wi], .float32);
        batch[nb] = verified_f[wi];
        nb += 1;
    }
    for (solos, 0..) |pair, row| {
        for (0..2) |p| {
            solo_f[row][p] = try sc.astype(pair[p], .float32);
            batch[nb] = solo_f[row][p];
            nb += 1;
        }
    }
    try evalBatch(batch[0..nb]);
    var joined_h: [8][2][]const f32 = undefined;
    var verified_h: [8][]const f32 = undefined;
    for (0..8) |wi| {
        for (0..2) |p| joined_h[wi][p] = try sc_mod.hostF32(joined_f[wi][p]);
        verified_h[wi] = try sc_mod.hostF32(verified_f[wi]);
    }
    const cols = [2]usize{ 1280, 512 };
    for (0..16) |row| {
        for (0..2) |projection| {
            const expected = try sc_mod.hostF32(solo_f[row][projection]);
            const col = cols[projection];
            for (9..17, 0..) |width, wi| {
                if (row >= width) continue;
                const actual = joined_h[wi][projection][row * col ..][0..col];
                errdefer std.debug.print("joined width {d}, row {d}, projection {d}\n", .{ width, row, projection });
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(actual));
                if (projection == 0) {
                    const query = verified_h[wi][row * col ..][0..col];
                    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(query));
                }
            }
        }
    }
}

test "dsv41 fused prefill attention spans issue no standalone causal band" {
    try mlx.requireGpu();
    const dir = try epiFixtureDir();
    const core = @import("../tensor/core.zig");
    const s = mlx.engine.stream();
    const m = try tinyModel(dir, .{ .experts = false }, s);
    defer m.deinit();
    var st = try newState(m);
    defer st.deinit();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    var sh = try Shared.init(testing.allocator, 2);
    defer sh.deinit(testing.allocator);
    const h = try sc.zeros(&.{ 32, ci(m.cfg.dim) }, m.act);

    const saved_full_span = mla.shared().attn_full_span_override;
    mla.shared().attn_full_span_override = false;
    defer mla.shared().attn_full_span_override = saved_full_span;
    try core.sync();
    const old_prof = core.testPtrs().kernel_prof_hook.*;
    core.testPtrs().kernel_prof_hook.* = true;
    defer core.testPtrs().kernel_prof_hook.* = old_prof;
    core.resetKernelProfile();
    defer core.resetKernelProfile();
    _ = try attention(&sc, m.attnCtx(), &st, 0, h, 0, &sh, 16, null);
    try core.sync();
    var spans: u64 = 0;
    var masks: u64 = 0;
    for (core.kernelProfile()) |k| {
        if (std.mem.indexOf(u8, k.name, "dsv41_attn_fused") != null or std.mem.indexOf(u8, k.name, "dsv41_attn_nax") != null) spans += k.dispatches;
        if (std.mem.indexOf(u8, k.name, "bin_logical_and") != null) masks += k.dispatches;
    }
    try testing.expectEqual(@as(u64, 2), spans);
    try testing.expectEqual(@as(u64, 0), masks);
}

test "dsv41 grouped prefill heads reach the projection without a span join" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const s = mlx.engine.stream();
    const m = try tinyModel(try epiFixtureDir(), .{ .experts = false }, s);
    defer m.deinit();
    m.attn_epilogue = true;
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const vals = try testing.allocator.alloc(f32, 43 * m.cfg.dim);
    defer testing.allocator.free(vals);
    var rng = std.Random.DefaultPrng.init(317);
    for (vals) |*v| v.* = rng.random().float(f32) - 0.5;
    const h = try sc.astype(try sc.floats(vals, &.{ 43, ci(m.cfg.dim) }), m.act);
    const saved_full_span = mla.shared().attn_full_span_override;
    mla.shared().attn_full_span_override = false;
    defer mla.shared().attn_full_span_override = saved_full_span;
    var outputs: [2]A = undefined;
    for ([_]usize{ 43, 16 }, &outputs) |span, *out| {
        var st = try newState(m);
        defer st.deinit();
        var sh = try Shared.init(testing.allocator, 3);
        defer sh.deinit(testing.allocator);
        try core.sync();
        const old_prof = core.testPtrs().kernel_prof_hook.*;
        core.testPtrs().kernel_prof_hook.* = true;
        defer core.testPtrs().kernel_prof_hook.* = old_prof;
        core.resetKernelProfile();
        defer core.resetKernelProfile();
        out.* = try attention(&sc, m.attnCtx(), &st, 0, h, 0, &sh, span, null);
        try core.sync();
        if (span == 16) {
            var spans: u64 = 0;
            var joins: u64 = 0;
            for (core.kernelProfile()) |k| {
                if (std.mem.indexOf(u8, k.name, "dsv41_attn_fused") != null or std.mem.indexOf(u8, k.name, "dsv41_attn_nax") != null) spans += k.dispatches;
                if (std.mem.indexOf(u8, k.name, "sushi_ops_concat3") != null) joins += k.dispatches;
            }
            try testing.expectEqual(@as(u64, 3), spans);
            try testing.expectEqual(@as(u64, 0), joins);
        }
    }
    try testing.expectEqualSlices(u8, try hostBytes(&sc, outputs[0]), try hostBytes(&sc, outputs[1]));
}

test "dsv41 packed prefill attention resumes after a fully masked key tile" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    if (!kernels.attnNaxFits(64, 512)) return error.SkipZigTest;
    var sc = Scope.plain(testing.allocator, gpu);
    defer sc.deinit();
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);
    var cs = Scope.plain(testing.allocator, cpu);
    defer cs.deinit();
    const cases = [_]struct { K: usize, mask_lo: usize, mask_hi: usize, seed: u64 }{
        .{ .K = 65, .mask_lo = 9, .mask_hi = 46, .seed = 0xa540 },
        .{ .K = 97, .mask_lo = 32, .mask_hi = 64, .seed = 0xa541 },
    };
    for (cases) |tc| {
        const c = AttnCase{ .L = 17, .wp = 5, .K = tc.K, .nc = 53 };
        const d = try attnCaseData(&sc, c, tc.seed);
        const ids = try sc.a.alloc(i32, c.L * c.K);
        defer sc.a.free(ids);
        for (ids, 0..) |*id, i| {
            const k = i % c.K;
            id.* = if ((k >= tc.mask_lo and k < tc.mask_hi) or k % 7 == 0) -1 else @intCast((11 * i + 5) % c.nc);
        }
        const topk = try sc.ints(ids, &.{ ci(c.L), ci(c.K) });
        var rows = try packedStore(&sc, d.comp);
        defer rows.deinit();
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.hd)));
        const values = try rows.rows(&sc, c.nc);
        const truth = blk: {
            const exact = mlx.engine.exactF32();
            defer exact.end();
            break :blk try sc_mod.hostF32(try attnCore(&cs, d.sink, d.q, d.keys, d.band, values, topk, scale, .float32));
        };
        const actual = try fusedHeads(&sc, d.sink, d.q, d.keys, c.wp, c.window, try packedPicks(&sc, &rows, topk, true), scale, .float32, null, true);
        const actual_f32 = try sc_mod.hostF32(actual);
        const keys_f32 = try sc_mod.hostF32(try sc.astype(d.keys, .float32));
        const vals_f32 = try sc_mod.hostF32(try sc.astype(values, .float32));
        const err = maxRelErr(actual_f32, truth);
        errdefer std.debug.print("K={d} relative error {e}\n", .{ tc.K, err });
        // Packed NAX (`unpack_f16`, MODE == 2) rounds P to half (<= peak(|V|)/2048 + attn_nax_bar).
        try expectNvfp4Pv(actual_f32, truth, keys_f32, vals_f32, false);
        try testing.expect(err < 1e-3);
    }
}

test "dsv41 Shared caches unpacked compressed picks per span and invalidates cleanly" {
    try mlx.requireGpu();
    var sc = Scope.plain(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    var sh = try Shared.init(testing.allocator, 2);
    defer sh.deinit(testing.allocator);

    const d = try attnCaseData(&sc, .{ .L = 3, .wp = 4, .K = 8, .nc = 16 }, 0xcafe);
    var rows = try packedStore(&sc, d.comp);
    defer rows.deinit();
    var ids: [3 * 8]i32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 5 + 1) % 16);
    const topk = try sc.ints(&ids, &.{ 3, 8 });

    const fresh = try packedPicks(&sc, &rows, topk, false);
    const ref_rows = try hostBytes(&sc, fresh.comp_rows);
    const ref_ids = try hostBytes(&sc, fresh.topk);
    // `unpackPicksDedup` unpacks only the `U <= nc` unique rows referenced by `topk`, leaving rows `U..L*K-1` unread.
    const ref_id_vals = try sc_mod.hostI32(fresh.topk);
    var max_u: usize = 0;
    for (ref_id_vals) |id| if (id >= 0) {
        max_u = @max(max_u, @as(usize, @intCast(id)) + 1);
    };
    const active_bytes = max_u * @as(usize, @intCast(mlx.getShape(fresh.comp_rows)[1])) * mlx.mlx_array_itemsize(fresh.comp_rows);

    const p0 = try packedPicks(&sc, &rows, topk, false);
    sh.setUnpacked(0, 4, 16, sc.out(p0.comp_rows), sc.out(p0.topk));
    try testing.expectEqual(@as(usize, 4), sh.usrc[0]);
    try testing.expectEqual(@as(usize, 16), sh.uclen[0]);
    try testing.expectEqualSlices(u8, ref_rows[0..active_bytes], (try hostBytes(&sc, sh.urows[0]))[0..active_bytes]);
    try testing.expectEqualSlices(u8, ref_ids, try hostBytes(&sc, sh.uids[0]));

    sh.clearUnpacked(0);
    try testing.expectEqual(std.math.maxInt(usize), sh.usrc[0]);
    try testing.expect(sh.urows[0].ctx == null and sh.uids[0].ctx == null);

    const p1 = try packedPicks(&sc, &rows, topk, false);
    sh.setUnpacked(1, 7, 16, sc.out(p1.comp_rows), sc.out(p1.topk));
    sh.clearUnpackedAll();
    try testing.expectEqual(std.math.maxInt(usize), sh.usrc[1]);
    try testing.expect(sh.urows[1].ctx == null and sh.uids[1].ctx == null);
}

test "dsv41 fused normedRing and linearRope match ropeKvRing bit-for-bit at r=1 and r=6" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const alloc = testing.allocator;
    const dec = exl3.kernels.SPEC1_W15;
    try dec.requireTable();
    defer exl3.kernels.setDecodeParams(.mul1);

    var sc = Scope.plain(alloc, s);
    defer sc.deinit();

    const in_dim: c_int = 5120;
    const q_dim: c_int = 1280;
    const kv_dim: c_int = 512;
    const tot_dim: c_int = q_dim + kv_dim;
    const n_heads: c_int = 16;
    const q_out: c_int = n_heads * kv_dim;
    const rd: usize = 64;
    const cap: usize = 32;
    const eps_f: f32 = 1e-6;
    const eps = try kernels.hcEps(&sc, eps_f, eps_f);

    const mkU16 = struct {
        fn make(a: std.mem.Allocator, shape: []const c_int, seed: u64) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try a.alloc(u16, n);
            defer a.free(buf);
            var prng = std.Random.DefaultPrng.init(seed);
            prng.random().bytes(std.mem.sliceAsBytes(buf));
            return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .uint16);
        }
        fn signs(a: std.mem.Allocator, shape: []const c_int, seed: u64) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try a.alloc(u16, n);
            defer a.free(buf);
            var prng = std.Random.DefaultPrng.init(seed);
            const rnd = prng.random();
            for (buf) |*v| v.* = if (rnd.boolean()) 0x3C00 else 0xBC00;
            return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float16);
        }
        fn gauss(scope: *Scope, shape: []const c_int, seed: u64, dt: mlx.mlx_dtype) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try scope.a.alloc(f32, n);
            defer scope.a.free(buf);
            var prng = std.Random.DefaultPrng.init(seed);
            const rnd = prng.random();
            for (buf) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 0.5);
            const f = try scope.floats(buf, shape);
            return if (dt == .float32) f else scope.astype(f, dt);
        }
    };

    const sh_in: exl3.linear.Shared = .{
        .p = .{
            .trellis = try sc.keep(try mkU16.make(alloc, &.{ 1, @divExact(in_dim, 16), @divExact(tot_dim, 16), 80 }, 0x9101)),
            .suh = try sc.keep(try mkU16.signs(alloc, &.{ 2, in_dim }, 0x9102)),
            .svh = try sc.keep(try mkU16.signs(alloc, &.{ 1, tot_dim }, 0x9103)),
        },
        .cols = .{ 0, q_dim, tot_dim, tot_dim, tot_dim },
        .count = 2,
    };
    const qb_p: exl3.Proj = .{
        .trellis = try sc.keep(try mkU16.make(alloc, &.{ 1, @divExact(q_dim, 16), @divExact(q_out, 16), 80 }, 0x9201)),
        .suh = try sc.keep(try mkU16.signs(alloc, &.{ 1, q_dim }, 0x9202)),
        .svh = try sc.keep(try mkU16.signs(alloc, &.{ 1, q_out }, 0x9203)),
    };

    const q_norm = try mkU16.gauss(&sc, &.{q_dim}, 0x9301, .bfloat16);
    const kv_norm = try mkU16.gauss(&sc, &.{kv_dim}, 0x9302, .bfloat16);
    const freqs = try mkU16.gauss(&sc, &.{@divExact(rd, 2)}, 0x9303, .float32);
    const ring0 = try mkU16.gauss(&sc, &.{ @intCast(cap), kv_dim }, 0x9304, .bfloat16);

    for ([_]c_int{ 1, 6 }) |L| {
        const h = try mkU16.gauss(&sc, &.{ L, in_dim }, 0x9400 + @as(u64, @intCast(L)), .bfloat16);
        var pos_d: [6]i32 = undefined;
        for (0..@as(usize, @intCast(L))) |i| pos_d[i] = @intCast(29 + i);
        const pos = try sc.ints(pos_d[0..@intCast(L)], &.{L});

        for ([_]bool{ false, true }) |qat| {
            var ref_outs: [2]mlx.mlx_array = .{ .{}, .{} };
            const norm: exl3.project_rows.Norm = .{ .w = q_norm, .eps = eps, .cols = q_dim };
            try testing.expect(try exl3.linear.linearSharedNormed(s, h, sh_in, dec, &ref_outs, .{ .rows = .{ .exact = false } }, norm));
            const ref_qr = try sc.keep(ref_outs[0]);
            const ref_kv = try sc.keep(ref_outs[1]);
            const ref_qp = try sc.reshape(try sc.keep(try exl3.linear.linearWith(s, ref_qr, qb_p, dec, .{ .rows = .{ .exact = false } })), &.{ L, n_heads, kv_dim });
            const ref_rk = try kernels.ropeKvRing(&sc, ref_qp, ref_kv, kv_norm, freqs, pos, rd, eps_f, qat, ring0, cap, @intCast(kv_dim));

            const kr: exl3.project_rows.KvRing = .{
                .kw = kv_norm,
                .freqs = freqs,
                .pos = pos,
                .ring = ring0,
                .cap = @intCast(cap),
                .kv_dim = kv_dim,
                .rd = @intCast(rd),
                .qat = qat,
            };
            const got_qr_ring = (try exl3.linear.linearSharedNormedRing(s, h, sh_in, dec, .{ .rows = .{ .exact = false } }, norm, kr)).?;
            const got_qr = try sc.keep(got_qr_ring.q);
            const got_ring = try sc.keep(got_qr_ring.ring);
            const got_q = try sc.reshape(try sc.keep((try exl3.linear.linearRope(s, got_qr, qb_p, dec, .{ .rows = .{ .exact = false } }, .{ .freqs = freqs, .pos = pos, .hd = kv_dim, .rd = @intCast(rd) })).?), &.{ L, n_heads, kv_dim });

            const views = [_]A{
                try sc.contiguous(try sc.view(ref_qr, .uint8)),
                try sc.contiguous(try sc.view(got_qr, .uint8)),
                try sc.contiguous(try sc.view(ref_rk.ring, .uint8)),
                try sc.contiguous(try sc.view(got_ring, .uint8)),
                try sc.contiguous(try sc.view(ref_rk.q, .uint8)),
                try sc.contiguous(try sc.view(got_q, .uint8)),
            };
            try evalBatch(&views);
            try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(views[0]).?[0..mlx.mlx_array_size(views[0])], mlx.mlx_array_data_uint8(views[1]).?[0..mlx.mlx_array_size(views[1])]);
            try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(views[2]).?[0..mlx.mlx_array_size(views[2])], mlx.mlx_array_data_uint8(views[3]).?[0..mlx.mlx_array_size(views[3])]);
            try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(views[4]).?[0..mlx.mlx_array_size(views[4])], mlx.mlx_array_data_uint8(views[5]).?[0..mlx.mlx_array_size(views[5])]);
        }

        // Column-sliced `p.columns != null` (Adaptive TP4 wq_b view): `linearRope` must match `linearWith + ropeTail` bit-for-bit.
        const col_heads: c_int = @divExact(n_heads, 4);
        const col_out: c_int = col_heads * kv_dim;
        const col_ot: c_int = @divExact(col_out, 16);
        const col_svh = try sc.slice(qb_p.svh, 1, @intCast(col_out), @intCast(2 * col_out));
        const qb_col: exl3.Proj = .{
            .trellis = qb_p.trellis,
            .suh = qb_p.suh,
            .svh = col_svh,
            .columns = .{ .it = @divExact(q_dim, 16), .ot = col_ot, .ot_lo = col_ot },
        };
        const qr_in = try mkU16.gauss(&sc, &.{ L, q_dim }, 0x9500 + @as(u64, @intCast(L)), .bfloat16);
        const col_got = try sc.reshape(try sc.keep((try exl3.linear.linearRope(s, qr_in, qb_col, dec, .{ .rows = .{ .exact = false } }, .{ .freqs = freqs, .pos = pos, .hd = kv_dim, .rd = @intCast(rd) })).?), &.{ L, col_heads, kv_dim });
        const col_ref_p = try sc.reshape(try sc.keep(try exl3.linear.linearWith(s, qr_in, qb_col, dec, .{ .rows = .{ .exact = false } })), &.{ L, col_heads, kv_dim });
        const col_ref = try kernels.ropeTail(&sc, col_ref_p, freqs, pos, rd, false, .none, null);
        const col_views = [_]A{
            try sc.contiguous(try sc.view(col_ref, .uint8)),
            try sc.contiguous(try sc.view(col_got, .uint8)),
        };
        try evalBatch(&col_views);
        try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(col_views[0]).?[0..mlx.mlx_array_size(col_views[0])], mlx.mlx_array_data_uint8(col_views[1]).?[0..mlx.mlx_array_size(col_views[1])]);
    }

    // Folded (`nsplit == 1`) column-sliced `linearRope` (Adaptive TP4 `wq_b`: 1280 -> 8192 sliced from 32768).
    const tp4_in: c_int = 1280;
    const tp4_out: c_int = 8192;
    const tp4_full_out: c_int = tp4_out * 4;
    const tp4_it: c_int = @divExact(tp4_in, 16);
    const tp4_ot_full: c_int = @divExact(tp4_full_out, 16);
    const tp4_ot: c_int = @divExact(tp4_out, 16);
    const tp4_tr = try sc.keep(try mkU16.make(alloc, &.{ 1, tp4_it, tp4_ot_full, 80 }, 0xA100));
    const tp4_suh = try sc.keep(try mkU16.signs(alloc, &.{ 1, tp4_in }, 0xA200));
    const tp4_svh = try sc.keep(try mkU16.signs(alloc, &.{ 1, tp4_out }, 0xA300));
    const tp4_p: exl3.Proj = .{
        .trellis = tp4_tr,
        .suh = tp4_suh,
        .svh = tp4_svh,
        .columns = .{ .it = tp4_it, .ot = tp4_ot, .ot_lo = tp4_ot },
    };
    const tp4_freqs = try mkU16.gauss(&sc, &.{@as(c_int, @intCast(rd / 2))}, 0xA400, .float32);
    for ([_]c_int{ 1, 3, 6 }) |L| {
        var pos_vals: [6]i32 = undefined;
        for (0..@intCast(L)) |i| pos_vals[i] = @intCast(120 + i);
        const pos = try sc.ints(pos_vals[0..@intCast(L)], &.{L});
        const qr_in = try mkU16.gauss(&sc, &.{ L, tp4_in }, 0xA500 + @as(u64, @intCast(L)), .bfloat16);
        const got_flat = (try exl3.linear.linearRope(s, qr_in, tp4_p, dec, .{ .rows = .{ .exact = false } }, .{ .freqs = tp4_freqs, .pos = pos, .hd = kv_dim, .rd = @intCast(rd) })) orelse return error.TestUnexpectedResult;
        const got = try sc.reshape(try sc.keep(got_flat), &.{ L, @divExact(tp4_out, kv_dim), kv_dim });
        const ref_p = try sc.reshape(try sc.keep(try exl3.linear.linearWith(s, qr_in, tp4_p, dec, .{ .rows = .{ .exact = false } })), &.{ L, @divExact(tp4_out, kv_dim), kv_dim });
        const ref = try kernels.ropeTail(&sc, ref_p, tp4_freqs, pos, rd, false, .none, null);
        const views = [_]A{
            try sc.contiguous(try sc.view(ref, .uint8)),
            try sc.contiguous(try sc.view(got, .uint8)),
        };
        try evalBatch(&views);
        try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(views[0]).?[0..mlx.mlx_array_size(views[0])], mlx.mlx_array_data_uint8(views[1]).?[0..mlx.mlx_array_size(views[1])]);
    }
    // Column-sliced linearRope must reject short svh and non-uint16 trellis (parity with projectColumns).
    const pos1 = try sc.ints(&.{120}, &.{1});
    const qr1 = try mkU16.gauss(&sc, &.{ 1, tp4_in }, 0xA600, .bfloat16);
    var bad_svh = tp4_p;
    bad_svh.svh = try sc.slice(tp4_svh, 1, 0, tp4_out - 16);
    try expectError(error.BadTrellisShape, exl3.linear.linearRope(s, qr1, bad_svh, dec, .{ .rows = .{ .exact = false } }, .{ .freqs = tp4_freqs, .pos = pos1, .hd = kv_dim, .rd = @intCast(rd) }));
    var bad_tr = tp4_p;
    bad_tr.trellis = try sc.astype(tp4_tr, .float16);
    try expectError(error.BadTrellisShape, exl3.linear.linearRope(s, qr1, bad_tr, dec, .{ .rows = .{ .exact = false } }, .{ .freqs = tp4_freqs, .pos = pos1, .hd = kv_dim, .rd = @intCast(rd) }));
}

test "dsv41 column-sliced linearRope matches linearWith+ropeTail bit-for-bit on Cooler (folded and split-K)" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    const alloc = testing.allocator;
    const dec = exl3.kernels.SPEC1_W15;
    try dec.requireTable();
    defer exl3.kernels.setDecodeParams(.mul1);
    defer {
        exl3.project_rows.naxForcePtr().* = null;
        exl3.project_rows.naxGeomForcePtr().* = null;
    }

    var sc = Scope.plain(alloc, s);
    defer sc.deinit();

    const tp4_in: c_int = 1280;
    const tp4_out: c_int = 8192;
    const tp4_full_out: c_int = tp4_out * 4;
    const kv_dim: c_int = 512;
    const rd: usize = 64;
    const tp4_it: c_int = @divExact(tp4_in, 16);
    const tp4_ot_full: c_int = @divExact(tp4_full_out, 16);
    const tp4_ot: c_int = @divExact(tp4_out, 16);
    const tp4_heads: c_int = @divExact(tp4_out, kv_dim);

    const mk = struct {
        fn u16s(a: std.mem.Allocator, shape: []const c_int, seed: u64) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try a.alloc(u16, n);
            defer a.free(buf);
            var prng = std.Random.DefaultPrng.init(seed);
            prng.random().bytes(std.mem.sliceAsBytes(buf));
            return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .uint16);
        }
        fn signs(a: std.mem.Allocator, shape: []const c_int, seed: u64) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try a.alloc(u16, n);
            defer a.free(buf);
            var prng = std.Random.DefaultPrng.init(seed);
            const rnd = prng.random();
            for (buf) |*v| v.* = if (rnd.boolean()) 0x3C00 else 0xBC00;
            return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float16);
        }
        fn gauss(scope: *Scope, shape: []const c_int, seed: u64, dt: mlx.mlx_dtype) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try scope.a.alloc(f32, n);
            defer scope.a.free(buf);
            var prng = std.Random.DefaultPrng.init(seed);
            const rnd = prng.random();
            for (buf) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 0.5);
            const f = try scope.floats(buf, shape);
            return if (dt == .float32) f else scope.astype(f, dt);
        }
    };

    const tp4_tr = try sc.keep(try mk.u16s(alloc, &.{ 1, tp4_it, tp4_ot_full, 80 }, 0xB100));
    const tp4_suh = try sc.keep(try mk.signs(alloc, &.{ 1, tp4_in }, 0xB200));
    const tp4_svh_full = try sc.keep(try mk.signs(alloc, &.{ 1, tp4_full_out }, 0xB300));
    const tp4_freqs = try mk.gauss(&sc, &.{@as(c_int, @intCast(rd / 2))}, 0xB400, .float32);

    const rows_mode: exl3.project_rows.Mode = .{ .exact = true, .wide = true };
    const Arm = struct {
        nax_only: bool,
        nax_force: ?bool,
        geom_force: ?exl3.policy.NaxSplit,
        expect_nax: bool,
        expect_fold: bool,
        rows_list: []const c_int,
    };
    const arms = [_]Arm{
        .{ .nax_only = true, .nax_force = null, .geom_force = .{ .kph = 4, .nsplit = 1 }, .expect_nax = true, .expect_fold = true, .rows_list = &.{ 1, 6, 9 } },
        .{ .nax_only = true, .nax_force = null, .geom_force = .{ .kph = 1, .nsplit = 5 }, .expect_nax = true, .expect_fold = false, .rows_list = &.{ 1, 6, 9 } },
        .{ .nax_only = false, .nax_force = false, .geom_force = null, .expect_nax = false, .expect_fold = false, .rows_list = &.{ 1, 6 } },
    };

    for (arms, 0..) |arm, arm_idx| {
        if (arm.nax_only and !mlx.engine.matrixUnits()) continue;
        exl3.project_rows.naxForcePtr().* = arm.nax_force;
        exl3.project_rows.naxGeomForcePtr().* = arm.geom_force;
        for (arm.rows_list) |L| {
            const g = exl3.project_rows.columnRowsGeometry(tp4_in, tp4_out, L, 80, rows_mode);
            try testing.expectEqual(arm.expect_nax, g.nax);
            try testing.expectEqual(arm.expect_fold, exl3.policy.rowsFolds(g));

            var pos_vals: [9]i32 = undefined;
            for (0..@intCast(L)) |i| pos_vals[i] = @intCast(200 + i);
            const pos = try sc.ints(pos_vals[0..@intCast(L)], &.{L});
            const qr_in = try mk.gauss(&sc, &.{ L, tp4_in }, 0xB500 + @as(u64, @intCast(arm_idx * 32)) + @as(u64, @intCast(L)), .bfloat16);

            for ([_]c_int{ 0, tp4_ot }) |ot_lo| {
                const col_lo: usize = @intCast(ot_lo * 16);
                const col_svh = try sc.slice(tp4_svh_full, 1, col_lo, col_lo + @as(usize, @intCast(tp4_out)));
                const tp4_p: exl3.Proj = .{
                    .trellis = tp4_tr,
                    .suh = tp4_suh,
                    .svh = col_svh,
                    .columns = .{ .it = tp4_it, .ot = tp4_ot, .ot_lo = ot_lo },
                };
                const got_flat = (try exl3.linear.linearRope(s, qr_in, tp4_p, dec, .{ .rows = rows_mode }, .{ .freqs = tp4_freqs, .pos = pos, .hd = kv_dim, .rd = @intCast(rd) })) orelse return error.TestUnexpectedResult;
                const got_kept = try sc.keep(got_flat);
                try mlx.check(mlx.mlx_array_eval(got_kept));

                const got = try sc.reshape(got_kept, &.{ L, tp4_heads, kv_dim });
                const ref_p = try sc.reshape(try sc.keep(try exl3.linear.linearWith(s, qr_in, tp4_p, dec, .{ .rows = rows_mode })), &.{ L, tp4_heads, kv_dim });
                const ref = try kernels.ropeTail(&sc, ref_p, tp4_freqs, pos, rd, false, .none, null);
                const views = [_]A{
                    try sc.contiguous(try sc.view(ref, .uint8)),
                    try sc.contiguous(try sc.view(got, .uint8)),
                };
                try evalBatch(&views);
                try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(views[0]).?[0..mlx.mlx_array_size(views[0])], mlx.mlx_array_data_uint8(views[1]).?[0..mlx.mlx_array_size(views[1])]);
            }
        }
    }

    // L=17 exceeds ROWS_NAX_BF16_MAX (16); column-sliced linearRope must return null (falls back cleanly to linearWith + ropeTail).
    exl3.project_rows.naxForcePtr().* = null;
    exl3.project_rows.naxGeomForcePtr().* = null;
    var pos17_vals: [17]i32 = undefined;
    for (0..17) |i| pos17_vals[i] = @intCast(300 + i);
    const pos17 = try sc.ints(&pos17_vals, &.{17});
    const qr17 = try mk.gauss(&sc, &.{ 17, tp4_in }, 0xB900, .bfloat16);
    const col0_svh = try sc.slice(tp4_svh_full, 1, 0, @intCast(tp4_out));
    const tp4_p0: exl3.Proj = .{
        .trellis = tp4_tr,
        .suh = tp4_suh,
        .svh = col0_svh,
        .columns = .{ .it = tp4_it, .ot = tp4_ot, .ot_lo = 0 },
    };
    try testing.expect((try exl3.linear.linearRope(s, qr17, tp4_p0, dec, .{ .rows = rows_mode }, .{ .freqs = tp4_freqs, .pos = pos17, .hd = kv_dim, .rd = @intCast(rd) })) == null);
}

test "dsv41 fused normedRing in-place matches out-of-place bit-for-bit and CoWs shared rings on Cooler" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();
    const alloc = testing.allocator;
    const core = @import("../tensor/core.zig");
    const dec = exl3.kernels.SPEC1_W15;
    try dec.requireTable();
    defer exl3.kernels.setDecodeParams(.mul1);

    var sc = Scope.plain(alloc, s);
    defer sc.deinit();

    const in_dim: c_int = 5120;
    const q_dim: c_int = 1280;
    const kv_dim: c_int = 512;
    const tot_dim: c_int = q_dim + kv_dim;
    const rd: usize = 64;
    const cap: usize = 32;
    const eps_f: f32 = 1e-6;
    const eps = try kernels.hcEps(&sc, eps_f, eps_f);

    const mk = struct {
        fn u16s(a: std.mem.Allocator, shape: []const c_int, seed: u64) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try a.alloc(u16, n);
            defer a.free(buf);
            var prng = std.Random.DefaultPrng.init(seed);
            prng.random().bytes(std.mem.sliceAsBytes(buf));
            return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .uint16);
        }
        fn signs(a: std.mem.Allocator, shape: []const c_int, seed: u64) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try a.alloc(u16, n);
            defer a.free(buf);
            var prng = std.Random.DefaultPrng.init(seed);
            const rnd = prng.random();
            for (buf) |*v| v.* = if (rnd.boolean()) 0x3C00 else 0xBC00;
            return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float16);
        }
        fn gauss(scope: *Scope, shape: []const c_int, seed: u64, dt: mlx.mlx_dtype) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try scope.a.alloc(f32, n);
            defer scope.a.free(buf);
            var prng = std.Random.DefaultPrng.init(seed);
            const rnd = prng.random();
            for (buf) |*v| v.* = @floatCast(rnd.floatNorm(f64) * 0.5);
            const f = try scope.floats(buf, shape);
            return if (dt == .float32) f else scope.astype(f, dt);
        }
    };

    const sh_in: exl3.linear.Shared = .{
        .p = .{
            .trellis = try sc.keep(try mk.u16s(alloc, &.{ 1, @divExact(in_dim, 16), @divExact(tot_dim, 16), 80 }, 0xa101)),
            .suh = try sc.keep(try mk.signs(alloc, &.{ 2, in_dim }, 0xa102)),
            .svh = try sc.keep(try mk.signs(alloc, &.{ 1, tot_dim }, 0xa103)),
        },
        .cols = .{ 0, q_dim, tot_dim, tot_dim, tot_dim },
        .count = 2,
    };
    const q_norm = try mk.gauss(&sc, &.{q_dim}, 0xa301, .bfloat16);
    const kv_norm = try mk.gauss(&sc, &.{kv_dim}, 0xa302, .bfloat16);
    const freqs = try mk.gauss(&sc, &.{@divExact(rd, 2)}, 0xa303, .float32);
    const ring_base = try mk.gauss(&sc, &.{ @intCast(cap), kv_dim }, 0xa304, .bfloat16);
    const ring_base_bytes = try hostBytes(&sc, ring_base);

    for ([_]c_int{ 1, 6 }) |L| {
        const h = try mk.gauss(&sc, &.{ L, in_dim }, 0xa400 + @as(u64, @intCast(L)), .bfloat16);
        var pos_d: [6]i32 = undefined;
        for (0..@as(usize, @intCast(L))) |i| pos_d[i] = @intCast(29 + i);
        const pos = try sc.ints(pos_d[0..@intCast(L)], &.{L});
        const norm: exl3.project_rows.Norm = .{ .w = q_norm, .eps = eps, .cols = q_dim };

        for ([_]bool{ false, true }) |qat| {
            // Out-of-place reference on Cooler.
            const ref = (try exl3.linear.linearSharedNormedRing(s, h, sh_in, dec, .{ .rows = .{ .exact = false } }, norm, .{
                .kw = kv_norm,
                .freqs = freqs,
                .pos = pos,
                .ring = ring_base,
                .cap = @intCast(cap),
                .kv_dim = kv_dim,
                .rd = @intCast(rd),
                .qat = qat,
            })).?;
            const ref_q = try sc.keep(ref.q);
            const ref_ring = try sc.keep(ref.ring);
            try testing.expect(!ref.in_place);
            const want_q = try hostBytes(&sc, ref_q);
            const want_ring = try hostBytes(&sc, ref_ring);

            // 1. Sole-owned ring: in-place update modifies ring directly without copying.
            const sole_ring = try mk.gauss(&sc, &.{ @intCast(cap), kv_dim }, 0xa304, .bfloat16);
            const qt1 = try core.freshOut(.bfloat16, &.{ L, q_dim });
            const qout1 = try sc.keep(core.handle(qt1));
            const ip1 = (try exl3.linear.linearSharedNormedRing(s, h, sh_in, dec, .{ .rows = .{ .exact = false } }, norm, .{
                .kw = kv_norm,
                .freqs = freqs,
                .pos = pos,
                .ring = sole_ring,
                .cap = @intCast(cap),
                .kv_dim = kv_dim,
                .rd = @intCast(rd),
                .qat = qat,
                .qout_in_place = qout1,
            })).?;
            try testing.expect(ip1.in_place);
            try testing.expectEqualSlices(u8, want_q, try hostBytes(&sc, qout1));
            try testing.expectEqualSlices(u8, want_ring, try hostBytes(&sc, sole_ring));

            // 2. Shared ring (refcount > 1): CoW preserves snapshot while updated ring matches reference.
            const shared_ring = try mk.gauss(&sc, &.{ @intCast(cap), kv_dim }, 0xa304, .bfloat16);
            const snap_alias = try sc.reshape(shared_ring, &.{ @intCast(cap), kv_dim });
            const qt2 = try core.freshOut(.bfloat16, &.{ L, q_dim });
            const qout2 = try sc.keep(core.handle(qt2));
            const ip2 = (try exl3.linear.linearSharedNormedRing(s, h, sh_in, dec, .{ .rows = .{ .exact = false } }, norm, .{
                .kw = kv_norm,
                .freqs = freqs,
                .pos = pos,
                .ring = shared_ring,
                .cap = @intCast(cap),
                .kv_dim = kv_dim,
                .rd = @intCast(rd),
                .qat = qat,
                .qout_in_place = qout2,
            })).?;
            try testing.expect(ip2.in_place);
            try testing.expectEqualSlices(u8, want_q, try hostBytes(&sc, qout2));
            try testing.expectEqualSlices(u8, want_ring, try hostBytes(&sc, shared_ring));
            try testing.expectEqualSlices(u8, ring_base_bytes, try hostBytes(&sc, snap_alias));
        }
    }
}

test "dsv41 initEngram: mid-loop failure unwinds without double-free or uninitialized engram cleanup" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try td.dir.writeFile(io, .{ .sub_path = "engram_token_map.json", .data = "[0, 1, 2, 3]" });

    // Minimal safetensors file holding only layer 0's Engram table ([5, 32] F8_E4M3 + [5, 1] F8_E8M0).
    // Layer 0 opens cleanly (advancing `opened = 1`); layer 1's missing weights trigger mid-loop unwind.
    const hdr = "{\"layers.0.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[5,32],\"data_offsets\":[0,160]},\"layers.0.engram.embed.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[5,1],\"data_offsets\":[160,165]}}";
    var file_bytes: [8 + hdr.len + 165]u8 = @splat(0);
    std.mem.writeInt(u64, file_bytes[0..8], hdr.len, .little);
    @memcpy(file_bytes[8..][0..hdr.len], hdr);
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &file_bytes });

    var dir_buf: [512]u8 = undefined;
    const dir = dir_buf[0..try td.dir.realPath(io, &dir_buf)];

    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    var w = model_weights.Weights.init(testing.allocator);
    defer w.deinit();
    const putZeros = struct {
        fn run(map: *model_weights.Weights, name: []const u8, shape: []const c_int, dt: mlx.mlx_dtype, st: S) !void {
            var arr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(arr);
            try mlx.check(mlx.mlx_zeros(&arr, shape.ptr, @intCast(shape.len), dt, st));
            try map.map.put(try map.allocator.dupe(u8, name), arr);
        }
    }.run;
    try putZeros(&w, "layers.0.engram.wkv.weight", &.{ 32, 32 }, .bfloat16, s);
    try putZeros(&w, "layers.0.engram.q_weight", &.{ 1, 32 }, .float32, s);
    try putZeros(&w, "layers.0.engram.k_weight", &.{ 1, 32 }, .float32, s);

    const m = try testing.allocator.create(Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{
            .vocab = 4,
            .dim = 32,
            .engram = .{
                .n = 2,
                .layers = .{ 0, 1, 0, 0 },
                .hash_ids = .{ 0, 1, 0, 0 },
                .rows = .{ 5, 7, 0, 0 },
                .max_ngram = 2,
                .vocab_size = 5,
                .heads = 1,
                .head_dim = 32,
                .pad_id = 0,
                .compressed_vocab = 4,
            },
        },
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
    };
    defer m.deinit();

    var lc = m.loadCtx();
    try expectError(error.MissingWeight, initEngram(&lc, &w, dir));
    try testing.expectEqual(@as(usize, 0), m.engrams.len);
    try testing.expect(m.engram_pool == null);
    try testing.expectEqual(@as(usize, 0), m.token_map.len);
}

test "dsv41 initDspark: head layout mismatch unwinds without double-freeing banks" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    var w = model_weights.Weights.init(testing.allocator);
    defer w.deinit();
    const putZeros = struct {
        fn run(map: *model_weights.Weights, name: []const u8, shape: []const c_int, dt: mlx.mlx_dtype, st: S) !void {
            var arr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(arr);
            try mlx.check(mlx.mlx_zeros(&arr, shape.ptr, @intCast(shape.len), dt, st));
            try map.map.put(try map.allocator.dupe(u8, name), arr);
        }
    }.run;

    for ([_][]const u8{
        "mtp.0.attn.wo_a.weight",             "mtp.0.attn.wq_a.weight",
        "mtp.0.attn.wq_b.weight",             "mtp.0.attn.wkv.weight",
        "mtp.0.attn.wo_b.weight",             "mtp.0.ffn.gate.weight",
        "mtp.0.ffn.shared_experts.w1.weight", "mtp.0.ffn.shared_experts.w3.weight",
        "mtp.0.ffn.shared_experts.w2.weight", "mtp.0.main_proj.weight",
    }) |n| try putZeros(&w, n, &.{ 32, 32 }, .bfloat16, s);
    for ([_][]const u8{
        "mtp.0.attn_norm.weight",   "mtp.0.ffn_norm.weight",
        "mtp.0.attn.q_norm.weight", "mtp.0.attn.kv_norm.weight",
        "mtp.0.main_norm.weight",   "mtp.0.norm.weight",
    }) |n| try putZeros(&w, n, &.{32}, .bfloat16, s);
    for ([_][]const u8{ "mtp.0.hc_attn_fn", "mtp.0.hc_ffn_fn" }) |n| try putZeros(&w, n, &.{ 1, 1 }, .float32, s);
    for ([_][]const u8{
        "mtp.0.hc_attn_scale", "mtp.0.hc_attn_base",
        "mtp.0.hc_ffn_scale",  "mtp.0.hc_ffn_base",
    }) |n| try putZeros(&w, n, &.{1}, .float32, s);
    try putZeros(&w, "mtp.0.attn.attn_sink", &.{1}, .float32, s);
    try putZeros(&w, "mtp.0.ffn.gate.bias", &.{2}, .float32, s);
    for (0..2) |e| {
        for ([_][]const u8{ "w1", "w3", "w2" }) |p| {
            var wb: NameBuf = undefined;
            var sb: NameBuf = undefined;
            try putZeros(&w, try key(&wb, "mtp.0.ffn.experts.{d}.{s}.weight", .{ e, p }), &.{ 32, 16 }, .int8, s);
            try putZeros(&w, try key(&sb, "mtp.0.ffn.experts.{d}.{s}.scale", .{ e, p }), &.{ 32, 1 }, .uint8, s);
        }
    }
    try putZeros(&w, "mtp.0.confidence_head.proj.weight", &.{ 1, 48 }, .float32, s);
    // Deliberate rank mismatch (8 != 16) to trigger Dsv41WeightLayout after banks allocation.
    try putZeros(&w, "mtp.0.markov_head.embed.weight", &.{ 4, 8 }, .bfloat16, s);
    try putZeros(&w, "mtp.0.markov_head.head.weight", &.{ 4, 16 }, .bfloat16, s);

    const m = try testing.allocator.create(Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{
            .vocab = 4,
            .dim = 32,
            .layers = 0,
            .heads = 1,
            .head_dim = 32,
            .o_groups = 1,
            .o_lora = 32,
            .moe_inter = 32,
            .n_mtp = 1,
            .dspark = .{ .block = 2, .experts = 2, .top_k = 1, .rank = 16 },
        },
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
    };
    defer m.deinit();

    var lc = m.loadCtx();
    try expectError(error.Dsv41WeightLayout, initDspark(&lc, &w));
    try testing.expect(m.dspark == null);
}

test "dsv41 InitBatch: O(1) disown and unstage preserve swap-remove index integrity across interleaved removals" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    const m = try testing.allocator.create(Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{},
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
    };
    defer m.deinit();
    var batch: InitBatch = .{};
    m.init_batch = &batch;
    defer {
        m.init_batch = null;
        batch.deinit(testing.allocator);
    }

    var arrs: [5]A = undefined;
    for (&arrs, 0..) |*slot, i| {
        const vals = [_]f32{ @floatFromInt(i + 1), @floatFromInt(i + 2) };
        const raw = try mlx.newData(&vals, &[_]c_int{2}, .float32);
        var lc = m.loadCtx();
        slot.* = try lc.own(raw);
        try lc.stageEval(slot.*);
    }
    try testing.expectEqual(@as(usize, 5), m.owned.items.len);
    try testing.expectEqual(@as(usize, 5), batch.pending.items.len);

    // Disown index 1 (swaps in index 4), then disown the swapped-in element (was index 4, now index 1), then index 0.
    var lc = m.loadCtx();
    lc.disown(arrs[1]);
    try testing.expectEqual(@as(usize, 4), m.owned.items.len);
    try testing.expectEqual(@as(usize, 4), batch.pending.items.len);
    try testing.expectEqual(@as(?usize, 1), batch.owned_idx.get(@intFromPtr(arrs[4].ctx)));
    try testing.expectEqual(@as(?usize, 1), batch.pending_idx.get(@intFromPtr(arrs[4].ctx)));

    lc.disown(arrs[4]);
    try testing.expectEqual(@as(usize, 3), m.owned.items.len);
    try testing.expectEqual(@as(usize, 3), batch.pending.items.len);
    try testing.expectEqual(@as(?usize, 1), batch.owned_idx.get(@intFromPtr(arrs[3].ctx)));
    try testing.expectEqual(@as(?usize, 1), batch.pending_idx.get(@intFromPtr(arrs[3].ctx)));

    lc.disown(arrs[0]);
    try testing.expectEqual(@as(usize, 2), m.owned.items.len);
    try testing.expectEqual(@as(usize, 2), batch.pending.items.len);

    try batch.flush();
    try testing.expectEqual(@as(usize, 0), batch.pending.items.len);
    try testing.expectEqual(@as(u64, 0), batch.pending_bytes);
}

test "dsv41 abortVerifyReq drains pipelined layers and falls back to resetState on drain error" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    const m = try testing.allocator.create(Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 0, .window = 4 },
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
    };
    defer m.deinit();

    var req: Request = .{ .model = m };
    defer req.deinit();
    req.state = .{
        .gpa = testing.allocator,
        .n = 3,
        .layers = try testing.allocator.alloc(LState, 0),
    };
    try beginVerifyReq(m, &req, 2);
    req.state.?.n = 5;

    // Seed an in-flight pipelined array: abortVerifyReq must drain it before rolling back.
    const inflight = try mlx.newData(&[_]f32{1.0}, &[_]c_int{1}, .float32);
    try testing.expect(m.pipe.push(2, inflight) == null);
    try testing.expectEqual(@as(usize, 1), m.pipe.n);

    abortVerifyReq(m, &req);
    try testing.expectEqual(@as(usize, 0), m.pipe.n);
    try testing.expect(req.state != null);
    try testing.expectEqual(@as(usize, 3), req.state.?.n);
    try testing.expect(req.state.?.verify == null);

    // When pipeDrain fails, abortVerifyReq must fall back cleanly to resetState without UB or leaks.
    try beginVerifyReq(m, &req, 2);
    req.state.?.n = 5;
    m.drain_fault = .out_of_memory;
    defer m.drain_fault = null;
    abortVerifyReq(m, &req);
    try testing.expect(req.state == null);
}

test "dsv41 finishVerifyJoined preserves verify snapshots on error for caller abortVerifyReq rollback" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    const m = try testing.allocator.create(Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 0, .window = 4, .n_mtp = 0, .dim = 2, .eps = 1e-6 },
        .serves_rows = true,
        .act = .float32,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
    };
    defer m.deinit();

    // Give main_proj a [2, 2] weight and main_norm a [2] weight so req0's [keep, 2] commitMain succeeds
    // while req1's mismatched [keep, 5] mh fails inside commitMain.
    var lc = m.loadCtx();
    const w_proj = try lc.own(try mlx.newData(&[_]f32{ 1, 0, 0, 1 }, &[_]c_int{ 2, 2 }, .float32));
    const w_norm = try lc.own(try mlx.newData(&[_]f32{ 1, 1 }, &[_]c_int{2}, .float32));
    m.dspark = .{
        .main_proj = .{ .w = w_proj },
        .main_norm = w_norm,
        .norm = none,
        .markov_embed = none,
        .markov_head = none,
        .conf = none,
        .banks = &.{},
    };

    var req0: Request = .{ .model = m };
    defer req0.deinit();
    req0.state = .{ .gpa = testing.allocator, .n = 2, .layers = try testing.allocator.alloc(LState, 0) };
    var req1: Request = .{ .model = m };
    defer req1.deinit();
    req1.state = .{ .gpa = testing.allocator, .n = 2, .layers = try testing.allocator.alloc(LState, 0) };

    try beginVerifyReq(m, &req0, 3);
    try beginVerifyReq(m, &req1, 3);
    req0.state.?.n = 5;
    req1.state.?.n = 5;
    req0.state.?.verify.?.mh = try mlx.newData(&[_]f32{ 1, 2, 3, 4, 5, 6 }, &[_]c_int{ 3, 2 }, .float32);
    req1.state.?.verify.?.mh = try mlx.newData(&[_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }, &[_]c_int{ 3, 5 }, .float32);

    const res = finishVerifyJoined(m, &.{ &req0, &req1 }, &.{ 1, 0 });
    try testing.expect(std.meta.isError(res));
    var err_buf: [512]u8 = undefined;
    try testing.expect(mlx.takeError(&err_buf) != null);
    // Verify snapshots must remain intact after failure so caller errdefer -> abortVerifyReq can roll back both.
    try testing.expect(req0.state.?.verify != null);
    try testing.expect(req1.state.?.verify != null);

    abortVerifyReq(m, &req0);
    abortVerifyReq(m, &req1);
    try testing.expectEqual(@as(usize, 2), req0.state.?.n);
    try testing.expectEqual(@as(usize, 2), req1.state.?.n);
    try testing.expect(req0.state.?.verify == null);
    try testing.expect(req1.state.?.verify == null);

    // If a wrapped DSpark stage ring was already dirtied (`ds_dirty`), abortVerifyReq must fall back to resetState
    // instead of keeping stale stage rows, and Request.park must drop any open verify snapshot before parking.
    try beginVerifyReq(m, &req0, 3);
    req0.state.?.verify.?.ds_dirty = true;
    abortVerifyReq(m, &req0);
    try testing.expect(req0.state == null);

    m.serves_rows = false;
    req1.state.?.n = 2;
    try beginVerifyReq(m, &req1, 2);
    try testing.expect(req1.state.?.verify != null);
    req1.park();
    try testing.expect(req1.state == null);
    try testing.expect(m.dec_state != null);
    try testing.expect(m.dec_state.?.verify == null);
}

test "dsv41 DSpark: commitMainJoined writes STQ stage rings slot-for-slot like solo commitMain across wrap (DSV41_STQ_TINY)" {
    const H = struct {
        fn expectStageRingBits(sc: *Scope, a: *const State, b: *const State, lo: usize, hi: usize) !void {
            try testing.expectEqual(a.ds.len, b.ds.len);
            for (a.ds, b.ds) |*ra, *rb| {
                try testing.expectEqual(ra.cap, rb.cap);
                const xa = try ra.read(sc, lo, hi);
                const xb = try rb.read(sc, lo, hi);
                try testing.expectEqualSlices(u8, try hostBytes(sc, xa), try hostBytes(sc, xb));
            }
        }
    };
    try mlx.requireGpu();
    const dir = try stqFixtureDir();
    const s = mlx.gpuStream();
    const m = try tinyModel(dir, .{ .act = .bfloat16, .qat = true, .experts = false, .dspark = true }, s);
    defer m.deinit();
    const c = &m.cfg;
    const ds = m.dspark orelse return error.TestUnexpectedResult;
    try testing.expect(ds.main_proj.stq != null);
    try testing.expect(c.n_mtp > 0 and c.dspark.n_targets > 0 and c.window > 0);
    for (0..c.n_mtp) |si| try testing.expect(m.layers[c.layers + si].wkv.stq != null);

    const armed = m.arm(.rows);
    defer armed.end();
    var sc = m.scope();
    defer sc.deinit();

    var st0 = try dsv41_model.newState(m);
    defer st0.deinit();
    var st1 = try dsv41_model.newState(m);
    defer st1.deinit();
    var ref0 = try dsv41_model.newState(m);
    defer ref0.deinit();
    var ref1 = try dsv41_model.newState(m);
    defer ref1.deinit();

    const nt: usize = @intCast(c.dspark.n_targets);
    const hidden: usize = @intCast(c.dim);
    const win: usize = @intCast(c.window);
    const stagger: usize = @min(@as(usize, 3), win);
    const steps = win + 3;
    const vals = try testing.allocator.alloc(f32, (steps + stagger) * 2 * nt * hidden);
    defer testing.allocator.free(vals);
    var prng = std.Random.DefaultPrng.init(0x5d1_5709);
    const rnd = prng.random();
    for (vals) |*v| v.* = (rnd.float(f32) * 2 - 1) * 0.5;
    const one_id = [_]u32{0};

    // Stagger pass 1 ahead so the two joined passes wrap on different ring slots.
    for (0..stagger) |k| {
        const pre = try sc.astype(try sc.floats(vals[(steps * 2 + k) * nt * hidden ..][0 .. nt * hidden], &.{ 1, ci(nt * hidden) }), m.act);
        try dsv41_model.commitMain(&sc, m, &st1, pre, k, .wait);
        try dsv41_model.commitMain(&sc, m, &ref1, pre, k, .wait);
        st1.n = k + 1;
        ref1.n = k + 1;
    }

    var sh = try Shared.init(testing.allocator, 1);
    defer sh.deinit(testing.allocator);

    for (0..steps) |p| {
        const p1 = p + stagger;
        var targets0: [cfg_mod.max_targets]A = @splat(none);
        var targets1: [cfg_mod.max_targets]A = @splat(none);
        for (0..nt) |t| {
            const base0 = (p * 2 * nt + t) * hidden;
            const base1 = (p * 2 * nt + nt + t) * hidden;
            targets0[t] = try sc.astype(try sc.floats(vals[base0..][0..hidden], &.{ 1, ci(hidden) }), m.act);
            targets1[t] = try sc.astype(try sc.floats(vals[base1..][0..hidden], &.{ 1, ci(hidden) }), m.act);
        }
        var passes = [2]dsv41_model.Pass{
            .{ .st = &st0, .ids = &one_id, .p0 = p, .span = SPAN, .rows = &.{}, .x = none, .cpre = none, .sh = sh, .targets = targets0, .targets_fixed = false },
            .{ .st = &st1, .ids = &one_id, .p0 = p1, .span = SPAN, .rows = &.{}, .x = none, .cpre = none, .sh = sh, .targets = targets1, .targets_fixed = false },
        };
        if (p == 0) {
            var one = [1]dsv41_model.Pass{passes[0]};
            try testing.expect(!try dsv41_forward.commitMainJoined(&sc, m, &one));
            try testing.expectEqual(@as(usize, 0), st0.n);
        }
        try testing.expect(try dsv41_forward.commitMainJoined(&sc, m, &passes));
        try testing.expectEqual(p + 1, st0.n);
        try testing.expectEqual(p1 + 1, st1.n);

        const row0 = try sc.astype(try sc.floats(vals[(p * 2) * nt * hidden ..][0 .. nt * hidden], &.{ 1, ci(nt * hidden) }), m.act);
        const row1 = try sc.astype(try sc.floats(vals[(p * 2 + 1) * nt * hidden ..][0 .. nt * hidden], &.{ 1, ci(nt * hidden) }), m.act);
        try dsv41_model.commitMain(&sc, m, &ref0, row0, p, .wait);
        try dsv41_model.commitMain(&sc, m, &ref1, row1, p1, .wait);

        const lo0 = if (p + 1 > win) p + 1 - win else 0;
        const lo1 = if (p1 + 1 > win) p1 + 1 - win else 0;
        try H.expectStageRingBits(&sc, &st0, &ref0, lo0, p + 1);
        try H.expectStageRingBits(&sc, &st1, &ref1, lo1, p1 + 1);
    }

    try H.expectStageRingBits(&sc, &st0, &ref0, 0, win);
    try H.expectStageRingBits(&sc, &st1, &ref1, 0, win);

    // The wrapped slot holds the newest token with that residue, not the stale first token.
    const wrap_pos = ((steps - 1) / win) * win;
    var wrap_ref = try dsv41_model.newState(m);
    defer wrap_ref.deinit();
    const wrap_row = try sc.astype(try sc.floats(vals[(wrap_pos * 2) * nt * hidden ..][0 .. nt * hidden], &.{ 1, ci(nt * hidden) }), m.act);
    try dsv41_model.commitMain(&sc, m, &wrap_ref, wrap_row, wrap_pos, .wait);
    try H.expectStageRingBits(&sc, &st0, &wrap_ref, 0, 1);
}

test "dsv41 DSpark: finishVerifyJoined marks a wrapped STQ stage ring ds_dirty so abortVerifyReq resets instead of restoring stale rows (DSV41_STQ_TINY)" {
    const H = struct {
        fn setVerifyMh(m: *Model, req: *Request, rows: usize, vals: []const f32, which: usize) !void {
            const c = &m.cfg;
            const cols: usize = @as(usize, @intCast(c.dspark.n_targets)) * @as(usize, @intCast(c.dim));
            const base = which * rows * cols;
            var sc = m.scope();
            defer sc.deinit();
            const arr = try sc.astype(try sc.floats(vals[base .. base + rows * cols], &.{ ci(rows), ci(cols) }), m.act);
            const v = &req.state.?.verify.?;
            if (v.mh.ctx != null) _ = mlx.mlx_array_free(v.mh);
            v.mh = sc.out(arr);
        }
    };
    try mlx.requireGpu();
    const dir = try stqFixtureDir();
    const s = mlx.gpuStream();
    const m = try tinyModel(dir, .{ .act = .bfloat16, .qat = true, .experts = false, .dspark = true }, s);
    defer m.deinit();
    m.serves_rows = true;
    defer m.serves_rows = false;
    const c = &m.cfg;
    const ds = m.dspark orelse return error.TestUnexpectedResult;
    try testing.expect(ds.main_proj.stq != null);
    try testing.expect(c.n_mtp > 0 and c.dspark.n_targets > 0 and c.window >= 4);
    for (0..c.n_mtp) |si| try testing.expect(m.layers[c.layers + si].wkv.stq != null);

    const nt: usize = @intCast(c.dspark.n_targets);
    const hidden: usize = @intCast(c.dim);
    const win: usize = @intCast(c.window);
    const rows = 3;
    const accepteds = [_]usize{ 1, 0 }; // keep 2 and 1 rows
    const mh_vals = try testing.allocator.alloc(f32, 2 * rows * nt * hidden);
    defer testing.allocator.free(mh_vals);
    var prng = std.Random.DefaultPrng.init(0x5d1_5b7);
    for (mh_vals) |*v| v.* = (prng.random().float(f32) * 2 - 1) * 0.5;

    const head_dim: usize = @intCast(c.head_dim);
    try testing.expect(head_dim > 1);
    const cases = [_]struct { n0: usize, wrapped: bool }{
        .{ .n0 = win, .wrapped = true },
        .{ .n0 = 2, .wrapped = false },
    };
    for (cases) |case| {
        const n0 = case.n0;
        var req0: Request = .{ .model = m, .state = try dsv41_model.newState(m) };
        defer req0.deinit();
        var req1: Request = .{ .model = m, .state = try dsv41_model.newState(m) };
        defer req1.deinit();
        req0.state.?.n = n0;
        req1.state.?.n = n0;
        try beginVerifyReq(m, &req0, rows);
        try beginVerifyReq(m, &req1, rows);
        try H.setVerifyMh(m, &req0, rows, mh_vals, 0);
        try H.setVerifyMh(m, &req1, rows, mh_vals, 1);
        // Narrow backing buffer + mismatched ring.width bypasses the ring.width == head_dim
        // in-place dispatch guard so Ring.write fails with TensorShape after ds_dirty is set.
        const ds0 = &req1.state.?.ds[0];
        const cap = ds0.cap;
        const dt = ds0.dt;
        ds0.deinit();
        ds0.* = try store_mod.Ring.init(cap, head_dim - 1, dt, s);
        ds0.width = head_dim + 1;
        const res = finishVerifyJoined(m, &.{ &req0, &req1 }, &accepteds);
        try testing.expect(std.meta.isError(res));
        var err_buf: [512]u8 = undefined;
        try testing.expect(mlx.takeError(&err_buf) != null);
        try testing.expect(req0.state.?.verify != null and req1.state.?.verify != null);
        try testing.expectEqual(case.wrapped, req0.state.?.verify.?.ds_dirty);
        try testing.expectEqual(case.wrapped, req1.state.?.verify.?.ds_dirty);
        abortVerifyReq(m, &req0);
        abortVerifyReq(m, &req1);
        if (case.wrapped) {
            try testing.expect(req0.state == null);
            try testing.expect(req1.state == null);
        } else {
            try testing.expect(req0.state != null and req1.state != null);
            try testing.expectEqual(n0, req0.state.?.n);
            try testing.expectEqual(n0, req1.state.?.n);
            try testing.expect(req0.state.?.verify == null and req1.state.?.verify == null);
        }
    }
}

test "dsv41 Request.dropState clears pipeDrain error latch on drain_fault and faulted async pipe wait" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    const m = try testing.allocator.create(Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 0, .window = 4, .n_mtp = 0, .dim = 2, .eps = 1e-6 },
        .serves_rows = true,
        .act = .float32,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
    };
    defer m.deinit();

    var req0: Request = .{ .model = m };
    defer req0.deinit();
    req0.state = .{ .gpa = testing.allocator, .n = 2, .layers = try testing.allocator.alloc(LState, 0) };
    m.drain_fault = .out_of_memory;
    defer m.drain_fault = null;
    req0.dropState();
    m.drain_fault = null;
    try testing.expect(req0.state == null);
    try testing.expect(!mlx.errorPending());

    var req1: Request = .{ .model = m };
    defer req1.deinit();
    req1.state = .{ .gpa = testing.allocator, .n = 2, .layers = try testing.allocator.alloc(LState, 0) };
    const inflight = try mlx.newData(&[_]f32{1.0}, &[_]c_int{1}, .float32);
    try testing.expect(m.pipe.push(2, inflight) == null);
    mlx.armLatchingFaultForTest(1);
    defer mlx.armLatchingFaultForTest(0);
    req1.dropState();
    const fired = mlx.latchingFaultFiredForTest();
    mlx.armLatchingFaultForTest(0);
    try testing.expect(fired);
    try testing.expectEqual(@as(usize, 0), m.pipe.n);
    try testing.expect(req1.state == null);
    try testing.expect(!mlx.errorPending());
}

test "dsv41 draftBatch with skip_head initializes all out_drafts safely for deinit" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    const emb_vals: [8 * 4]f32 = @splat(0);
    const emb_w = try mlx.newData(&emb_vals, &[_]c_int{ 8, 4 }, .float32);
    defer _ = mlx.mlx_array_free(emb_w);
    const m = try testing.allocator.create(Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{
            .layers = 0,
            .window = 4,
            .n_mtp = 0,
            .dim = 4,
            .hc_mult = 2,
            .vocab = 8,
            .eps = 1e-6,
            .dspark = .{ .block = 4, .noise_id = 1 },
        },
        .serves_rows = true,
        .skip_head = true,
        .act = .float32,
        .qat_on = false,
        .embed = .{ .w = emb_w },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
        .dspark = .{
            .main_proj = .{ .w = none },
            .main_norm = none,
            .norm = none,
            .markov_embed = none,
            .markov_head = none,
            .conf = none,
            .banks = &.{},
        },
    };
    defer m.deinit();

    var req0: Request = .{ .model = m };
    defer req0.deinit();
    req0.state = .{ .gpa = testing.allocator, .n = 2, .layers = try testing.allocator.alloc(LState, 0) };
    var req1: Request = .{ .model = m };
    defer req1.deinit();
    req1.state = .{ .gpa = testing.allocator, .n = 3, .layers = try testing.allocator.alloc(LState, 0) };

    var sentinel = [_]u32{ 42, 43 };
    var drafts = [2]dsv41_forward.Draft{
        .{ .gpa = testing.allocator, .ids = &sentinel, .logits = &.{}, .conf = &.{} },
        .{ .gpa = testing.allocator, .ids = &sentinel, .logits = &.{}, .conf = &.{} },
    };
    try dsv41_forward.draftBatch(m, &.{ &req0, &req1 }, &.{ 0, 2 }, &.{ 2, 2 }, .none, &drafts);
    for (&drafts) |*d| {
        try testing.expectEqual(@as(usize, 0), d.ids.len);
        try testing.expectEqual(@as(usize, 0), d.logits.len);
        try testing.expectEqual(@as(usize, 0), d.conf.len);
        d.deinit();
    }
}

test "dsv41 draftMeasured and draftBatch early-return on TP follower after sharded allGatherVocab even with skip_head=false" {
    const core = @import("../tensor/core.zig");
    const plan = @import("../tensor/plan/plan_api.zig");
    const tp = @import("../tp.zig");
    try mlx.requireGpu();

    const saved_rank = tp.shared().rank;
    const saved_size = tp.shared().size;
    const saved_planned = tp.shared().planned_size;
    defer {
        tp.shared().rank = saved_rank;
        tp.shared().size = saved_size;
        tp.setPlannedSize(saved_planned);
    }

    const s = mlx.engine.stream();
    const eng_scope = mlx.engine.enter(s);
    defer eng_scope.end();
    const vocab: usize = 256;
    const local_vocab: usize = 128;
    const dim_sz: usize = 4;
    const head_plan = try tp.SlicePlan.initWithVocab(1, 2, 2, 256, @intCast(vocab));

    const emb_vals: [vocab * dim_sz]f32 = @splat(0);
    const emb_w = try mlx.newData(&emb_vals, &[_]c_int{ @intCast(vocab), @intCast(dim_sz) }, .float32);
    defer _ = mlx.mlx_array_free(emb_w);
    const head_vals: [local_vocab * dim_sz]f32 = @splat(0);
    const head_w = try mlx.newData(&head_vals, &[_]c_int{ @intCast(local_vocab), @intCast(dim_sz) }, .float32);
    defer _ = mlx.mlx_array_free(head_w);
    const norm_vals: [dim_sz]f32 = @splat(1);
    const norm_w = try mlx.newData(&norm_vals, &[_]c_int{@intCast(dim_sz)}, .float32);
    defer _ = mlx.mlx_array_free(norm_w);
    const mhead_vals: [local_vocab * dim_sz]f32 = @splat(0);
    const mhead_w = try mlx.newData(&mhead_vals, &[_]c_int{ @intCast(local_vocab), @intCast(dim_sz) }, .float32);
    defer _ = mlx.mlx_array_free(mhead_w);

    const m = try testing.allocator.create(Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{
            .layers = 0,
            .window = 4,
            .n_mtp = 0,
            .dim = @intCast(dim_sz),
            .hc_mult = 2,
            .vocab = @intCast(vocab),
            .eps = 1e-6,
            .dspark = .{ .block = 4, .noise_id = 1 },
        },
        .serves_rows = true,
        .skip_head = false,
        .head_plan = head_plan,
        .vocab_lo = 128,
        .vocab_hi = 256,
        .act = .float32,
        .qat_on = false,
        .embed = .{ .w = emb_w },
        .head = .{ .w = head_w },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
        .dspark = .{
            .main_proj = .{ .w = none },
            .main_norm = none,
            .norm = norm_w,
            // Deliberately unset: entering the Markov loop on the follower would fail.
            .markov_embed = none,
            .markov_head = mhead_w,
            .conf = none,
            .banks = &.{},
        },
    };
    defer m.deinit();

    var req0: Request = .{ .model = m };
    defer req0.deinit();
    req0.state = .{ .gpa = testing.allocator, .n = 2, .layers = try testing.allocator.alloc(LState, 0) };
    var req1: Request = .{ .model = m };
    defer req1.deinit();
    req1.state = .{ .gpa = testing.allocator, .n = 3, .layers = try testing.allocator.alloc(LState, 0) };

    tp.shared().size = 2;
    tp.shared().rank = 1;
    tp.setPlannedSize(2);
    try testing.expect(tp.isFollower());
    try testing.expect(m.vocabSharded());

    var driver: plan.Driver = .{ .gpa = testing.allocator };
    defer driver.deinit();
    var rec = plan.Recorder.begin(testing.allocator);
    defer rec.deinit();
    try core.beginRecording(.{ .dry = .{ .driver = &driver, .fill = .zeros } }, &rec);
    defer core.endRecording() catch {};

    {
        const scope = try dsv41_model.enterForward(m, &req0);
        defer scope.endForward();
        var d = try dsv41_forward.draftMeasured(m, 0, .full, 2, null);
        defer d.deinit();
        try testing.expectEqual(@as(usize, 0), d.ids.len);
        try testing.expectEqual(@as(usize, 0), d.logits.len);
        try testing.expectEqual(@as(usize, 0), d.conf.len);
    }

    var sentinel = [_]u32{ 42, 43 };
    var drafts = [2]dsv41_forward.Draft{
        .{ .gpa = testing.allocator, .ids = &sentinel, .logits = &.{}, .conf = &.{} },
        .{ .gpa = testing.allocator, .ids = &sentinel, .logits = &.{}, .conf = &.{} },
    };
    try dsv41_forward.draftBatch(m, &.{ &req0, &req1 }, &.{ 0, 2 }, &.{ 2, 2 }, .full, &drafts);
    for (&drafts) |*d| {
        try testing.expectEqual(@as(usize, 0), d.ids.len);
        try testing.expectEqual(@as(usize, 0), d.logits.len);
        try testing.expectEqual(@as(usize, 0), d.conf.len);
        d.deinit();
    }
}

test "dsv41 draftMeasured and draftBatch full-head TP leader preserves bf16 markov_head dtype" {
    const core = @import("../tensor/core.zig");
    const plan = @import("../tensor/plan/plan_api.zig");
    const tp = @import("../tp.zig");
    try mlx.requireGpu();

    const saved_rank = tp.shared().rank;
    const saved_size = tp.shared().size;
    const saved_planned = tp.shared().planned_size;
    defer {
        tp.shared().rank = saved_rank;
        tp.shared().size = saved_size;
        tp.setPlannedSize(saved_planned);
    }

    const s = mlx.engine.stream();
    const eng_scope = mlx.engine.enter(s);
    defer eng_scope.end();
    const vocab: usize = 256;
    const local_vocab: usize = 128;
    const dim_sz: usize = 4;
    const rank_sz: usize = 4;
    const head_plan = try tp.SlicePlan.initWithVocab(0, 2, 2, 256, @intCast(vocab));

    const emb_vals: [vocab * dim_sz]f32 = @splat(0);
    const emb_f32 = try mlx.newData(&emb_vals, &[_]c_int{ @intCast(vocab), @intCast(dim_sz) }, .float32);
    defer _ = mlx.mlx_array_free(emb_f32);
    var emb_w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&emb_w, emb_f32, .bfloat16, s));
    defer _ = mlx.mlx_array_free(emb_w);

    const head_vals: [local_vocab * dim_sz]f32 = @splat(0);
    const head_w = try mlx.newData(&head_vals, &[_]c_int{ @intCast(local_vocab), @intCast(dim_sz) }, .float32);
    defer _ = mlx.mlx_array_free(head_w);

    const norm_vals: [dim_sz]f32 = @splat(1);
    const norm_f32 = try mlx.newData(&norm_vals, &[_]c_int{@intCast(dim_sz)}, .float32);
    defer _ = mlx.mlx_array_free(norm_f32);
    var norm_w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&norm_w, norm_f32, .bfloat16, s));
    defer _ = mlx.mlx_array_free(norm_w);

    const mhead_vals: [local_vocab * rank_sz]f32 = @splat(0);
    const mhead_f32 = try mlx.newData(&mhead_vals, &[_]c_int{ @intCast(local_vocab), @intCast(rank_sz) }, .float32);
    defer _ = mlx.mlx_array_free(mhead_f32);
    var mhead_w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&mhead_w, mhead_f32, .bfloat16, s));
    defer _ = mlx.mlx_array_free(mhead_w);

    const membed_vals: [vocab * rank_sz]f32 = @splat(0);
    const membed_f32 = try mlx.newData(&membed_vals, &[_]c_int{ @intCast(vocab), @intCast(rank_sz) }, .float32);
    defer _ = mlx.mlx_array_free(membed_f32);
    var membed_w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&membed_w, membed_f32, .bfloat16, s));
    defer _ = mlx.mlx_array_free(membed_w);

    const conf_vals: [dim_sz + rank_sz]f32 = @splat(0);
    const conf_w = try mlx.newData(&conf_vals, &[_]c_int{ 1, @intCast(dim_sz + rank_sz) }, .float32);
    defer _ = mlx.mlx_array_free(conf_w);
    try mlx.check(mlx.mlx_array_eval(emb_w));
    try mlx.check(mlx.mlx_array_eval(norm_w));
    try mlx.check(mlx.mlx_array_eval(mhead_w));
    try mlx.check(mlx.mlx_array_eval(membed_w));

    const m = try testing.allocator.create(Model);
    m.* = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{
            .layers = 0,
            .window = 4,
            .n_mtp = 0,
            .dim = @intCast(dim_sz),
            .hc_mult = 2,
            .vocab = @intCast(vocab),
            .eps = 1e-6,
            .dspark = .{ .block = 4, .noise_id = 1, .rank = @intCast(rank_sz) },
        },
        .fused = true,
        .serves_rows = true,
        .skip_head = false,
        .head_plan = head_plan,
        .vocab_lo = 0,
        .vocab_hi = local_vocab,
        .act = .bfloat16,
        .qat_on = false,
        .embed = .{ .w = emb_w },
        .head = .{ .w = head_w },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
        .dspark = .{
            .main_proj = .{ .w = none },
            .main_norm = none,
            .norm = norm_w,
            .markov_embed = membed_w,
            .markov_head = mhead_w,
            .conf = conf_w,
            .banks = &.{},
        },
    };
    defer m.deinit();

    var req0: Request = .{ .model = m };
    defer req0.deinit();
    req0.state = .{ .gpa = testing.allocator, .n = 2, .layers = try testing.allocator.alloc(LState, 0) };
    var req1: Request = .{ .model = m };
    defer req1.deinit();
    req1.state = .{ .gpa = testing.allocator, .n = 3, .layers = try testing.allocator.alloc(LState, 0) };

    tp.shared().size = 2;
    tp.shared().rank = 0;
    tp.setPlannedSize(2);
    try testing.expect(!tp.isFollower());
    try testing.expect(m.vocabSharded());

    const prev_dry_makes = core.testPtrs().dry_makes.*;
    core.testPtrs().dry_makes.* = true;
    defer core.testPtrs().dry_makes.* = prev_dry_makes;

    var driver: plan.Driver = .{ .gpa = testing.allocator };
    defer driver.deinit();
    var rec = plan.Recorder.begin(testing.allocator);
    defer rec.deinit();
    try core.beginRecording(.{ .dry = .{ .driver = &driver, .fill = .zeros } }, &rec);
    defer core.endRecording() catch {};

    {
        const scope = try dsv41_model.enterForward(m, &req0);
        defer scope.endForward();
        var d = try dsv41_forward.draftMeasured(m, 0, .full, 2, null);
        defer d.deinit();
        try testing.expectEqual(@as(usize, 3), d.ids.len);
        try testing.expectEqual(@as(usize, 2 * vocab), d.logits.len);
        try testing.expectEqual(@as(usize, 2), d.conf.len);
    }

    var drafts: [2]dsv41_forward.Draft = undefined;
    try dsv41_forward.draftBatch(m, &.{ &req0, &req1 }, &.{ 0, 2 }, &.{ 2, 2 }, .full, &drafts);
    for (&drafts) |*d| {
        try testing.expectEqual(@as(usize, 3), d.ids.len);
        try testing.expectEqual(@as(usize, 2 * vocab), d.logits.len);
        try testing.expectEqual(@as(usize, 2), d.conf.len);
        d.deinit();
    }

    // Uneven head_grains % size (e.g. TP4 on 129280 vocab) exercises GPU `dsv41_stitch_vocab` with bf16.
    const uneven_plan = try tp.SlicePlan.initWithVocab(0, 2, 2, 256, 384);
    var sc = m.scope();
    defer sc.deinit();
    const uneven_local = try sc.zeros(&.{ @intCast(rank_sz), 256 }, .bfloat16);
    const uneven_full = try @import("dsv41_mla.zig").allGatherVocabNative(&sc, uneven_local, uneven_plan);
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(uneven_full));
    try testing.expectEqual(@as(c_int, 384), mlx.getShape(uneven_full)[1]);
}

test "dsv41 sharedApply frees trailing output handles when Scope.keep hits OOM" {
    try mlx.requireGpu();
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const dec = exl3.format.Decode.tabled(.spec1, .w15);
    const in_dim: usize = 128;
    const w0: usize = 128;
    const w1: usize = 128;
    const total_out = w0 + w1;
    const rate_n: usize = 16;

    const words = try testing.allocator.alloc(u16, (in_dim / 16) * (total_out / 16) * rate_n);
    defer testing.allocator.free(words);
    @memset(words, 0);
    const suh_h = try testing.allocator.alloc(u16, 2 * in_dim);
    defer testing.allocator.free(suh_h);
    @memset(suh_h, 0);
    const svh_h = try testing.allocator.alloc(u16, total_out);
    defer testing.allocator.free(svh_h);
    @memset(svh_h, 0);
    const x_h = try testing.allocator.alloc(u16, in_dim);
    defer testing.allocator.free(x_h);
    @memset(x_h, 0);

    const tr = try mlx.newData(words.ptr, &[_]c_int{ 1, @intCast(in_dim / 16), @intCast(total_out / 16), @intCast(rate_n) }, .uint16);
    defer _ = mlx.mlx_array_free(tr);
    const suh = try mlx.newData(suh_h.ptr, &[_]c_int{ 2, @intCast(in_dim) }, .float16);
    defer _ = mlx.mlx_array_free(suh);
    const svh = try mlx.newData(svh_h.ptr, &[_]c_int{ 1, @intCast(total_out) }, .float16);
    defer _ = mlx.mlx_array_free(svh);
    const x = try mlx.newData(x_h.ptr, &[_]c_int{ 1, @intCast(in_dim) }, .bfloat16);
    defer _ = mlx.mlx_array_free(x);

    const sh: exl3.linear.Shared = .{
        .p = .{ .trellis = tr, .suh = suh, .svh = svh },
        .cols = .{ 0, @intCast(w0), @intCast(total_out), 0, 0 },
        .count = 2,
    };

    try mlx.engine.sync();
    const used_before = mlx.engine.poolTotal() - mlx.engine.poolFree();

    // FailingAllocator fails on the very first ArrayList growth inside sc.keep(outs[0]), leaving outs[1] to the catch path.
    var fail = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    var sc = Scope.plain(fail.allocator(), es);
    defer sc.deinit();
    var outs: [2]A = undefined;
    try expectError(error.OutOfMemory, w_mod.sharedApply(&sc, sh, dec, x, &outs));
    try mlx.engine.sync();
    const used_after = mlx.engine.poolTotal() - mlx.engine.poolFree();
    try testing.expectEqual(used_before, used_after);
}

test "dsv41 warmKernelsFor unwinds ownBegin on error and joined forward ignores pass_fixed in wide session mode" {
    const core = @import("../tensor/core.zig");
    const dsv41_warm = @import("dsv41_warm.zig");
    try mlx.requireGpu();
    const cpu_s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu_s);

    // 1. warmKernelsFor on_engine error path: own_depth and m.s must unwind cleanly via defer.
    const es_w = mlx.engine.stream();
    var emb_w: A = none;
    defer _ = mlx.mlx_array_free(emb_w);
    var norm_w: A = none;
    defer _ = mlx.mlx_array_free(norm_w);
    {
        const wscope = mlx.engine.enter(es_w);
        defer wscope.end();
        const ev: [8 * 4]f32 = @splat(0);
        const nv: [4]f32 = @splat(1);
        emb_w = try mlx.newData(&ev, &[_]c_int{ 8, 4 }, .float32);
        norm_w = try mlx.newData(&nv, &[_]c_int{4}, .float32);
    }
    var fail = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    const m = try testing.allocator.create(Model);
    m.* = .{
        .gpa = fail.allocator(),
        .s = cpu_s,
        .cfg = .{ .layers = 0, .window = 4, .n_mtp = 0, .dim = 4, .hc_mult = 2, .vocab = 8, .max_pos = 64, .eps = 1e-6 },
        .serves_rows = false,
        .act = .float32,
        .qat_on = false,
        .embed = .{ .w = emb_w },
        .head = .{ .w = emb_w },
        .norm = norm_w,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
    };
    defer {
        m.gpa = testing.allocator;
        m.deinit();
    }
    try expectError(error.OutOfMemory, dsv41_warm.warmKernelsFor(m, .all));
    try testing.expectEqual(@as(u32, 0), m.own_depth);
    try testing.expectEqual(cpu_s.ctx, m.s.ctx);

    // 2. Joined forward (buildLayerRows) respects activePassFixed() when plan_api.current().mode == .wide:
    // with DSV41_TINY loaded and m.pass_fixed installed, a joined step under .wide mode must leave pf.x untouched.
    if (std.c.getenv("DSV41_TINY")) |env_dir| {
        const dir = std.mem.span(env_dir);
        const es = mlx.engine.stream();
        const scope = mlx.engine.enter(es);
        defer scope.end();
        const tm = try tinyModel(dir, .{}, es);
        defer tm.deinit();
        tm.serves_rows = true;
        var r0: Request = .{ .model = tm };
        defer r0.deinit();
        var r1: Request = .{ .model = tm };
        defer r1.deinit();
        // Seed both requests with 1 token so they have live KV states before joined extendRows.
        for ([_]*Request{ &r0, &r1 }, [_]u32{ 1, 2 }) |req, tok| {
            const fscope = try dsv41_model.enterForward(tm, req);
            defer fscope.endForward();
            // The second token completes the first ratio-two group inside the wide arena.
            try dsv41_model.reserveFor(tm, 2);
            const seed = try dsv41_model.extend(tm, &.{tok}, .last);
            defer _ = mlx.mlx_array_free(seed);
            try mlx.check(mlx.mlx_array_eval(seed));
        }
        try tm.makePassFixed(64);
        const pf = tm.pass_fixed orelse return error.TestUnexpectedResult;
        const px0 = try mlx.engine.hostWritable(pf.x[0].?);
        const px1 = try mlx.engine.hostWritable(pf.x[1].?);
        @memset(px0, 0xA5);
        @memset(px1, 0xA5);
        try core.arenaFor(.{ .g = 64 << 20, .h = 4 << 20, .guard = 256 });
        defer core.arenaRelease() catch {};
        try core.beginWide();
        var wide_open = true;
        errdefer if (wide_open) core.abortWide();
        {
            const gs = try exl3.linear.GemmScope.begin();
            defer gs.end();
            const out = try dsv41_forward.extendRows(tm, &.{
                .{ .request = &r0, .ids = &.{3} },
                .{ .request = &r1, .ids = &.{4} },
            });
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
            r0.dropState();
            r1.dropState();
        }
        wide_open = false;
        try core.endWide();
        // Neither fixed stream slot may be written during a .wide session.
        for (px0) |b| try testing.expectEqual(@as(u8, 0xA5), b);
        for (px1) |b| try testing.expectEqual(@as(u8, 0xA5), b);
    }
}

test "issue #483: dsv41 Request.reset frees logits_fixed and pick_fixed so idle slots hold zero off-ledger bytes" {
    try mlx.requireGpu();

    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    mlx.engine.close();
    mlx.engine.trim();

    var m: Model = .{
        .gpa = testing.allocator,
        .s = s,
        .cfg = .{ .layers = 0, .window = 4, .n_mtp = 0, .dim = 4, .hc_mult = 2, .vocab = 4096, .max_pos = 64, .eps = 1e-6 },
        .serves_rows = false,
        .act = .float32,
        .qat_on = false,
        .embed = .{ .w = none },
        .head = .{ .w = none },
        .norm = none,
        .layers = &.{},
        .rope_plain = .{ .freqs = none },
        .rope_yarn = .{ .freqs = none },
        .logits_rows = 16,
    };

    var req: Request = .{};
    defer req.deinit();

    const pool_before = mlx.engine.poolTotal();
    try m.makeRequestLogits(&req);
    try testing.expect(req.logits_fixed[0] != null);
    try testing.expect(req.logits_fixed[1] != null);
    try testing.expect(req.pick_fixed[0] != null);
    try testing.expect(req.pick_fixed[1] != null);
    req.logits_turn = 1;
    req.pick_turn = 1;
    try testing.expect(mlx.engine.poolTotal() > pool_before);

    req.reset();
    mlx.engine.close();
    mlx.engine.trim();

    try testing.expect(req.logits_fixed[0] == null);
    try testing.expect(req.logits_fixed[1] == null);
    try testing.expect(req.pick_fixed[0] == null);
    try testing.expect(req.pick_fixed[1] == null);
    try testing.expectEqual(@as(u1, 0), req.logits_turn);
    try testing.expectEqual(@as(u1, 0), req.pick_turn);
    try testing.expectEqual(pool_before, mlx.engine.poolTotal());
}

test "dsv41 weights: loadLin, loadHc, loadBank, loadLayer, and initDspark reject wrong-rank tensors before dim() without panicking" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    const putZeros = struct {
        fn run(map: *model_weights.Weights, name: []const u8, shape: []const c_int, dt: mlx.mlx_dtype, st: S) !void {
            var arr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(arr);
            try mlx.check(mlx.mlx_zeros(&arr, shape.ptr, @intCast(shape.len), dt, st));
            try map.map.put(try map.allocator.dupe(u8, name), arr);
        }
    }.run;

    var cfg: cfg_mod.Config = .{
        .vocab = 4,
        .dim = 32,
        .layers = 0,
        .heads = 1,
        .head_dim = 32,
        .o_groups = 1,
        .o_lora = 32,
        .moe_inter = 32,
        .n_mtp = 1,
        .dspark = .{ .block = 2, .experts = 1, .top_k = 1, .rank = 16 },
    };

    const mkCtx = struct {
        fn f(
            c: *const cfg_mod.Config,
            st: S,
            owned: *std.ArrayList(A),
            built: *w_mod.BuiltBytes,
            layers: *[]Layer,
            engrams: *[]w_mod.EngramLayer,
            hash: *?engram.Hash,
            token_map: *[]u32,
            engram_pool: *?*engram.ReadPool,
            dspark: *?w_mod.DsparkW,
        ) w_mod.LoadCtx {
            return .{
                .gpa = testing.allocator,
                .cfg = c,
                .s = st,
                .act = .bfloat16,
                .drop = null,
                .owned = owned,
                .built = built,
                .init_batch = null,
                .layers = layers,
                .engrams = engrams,
                .hash = hash,
                .token_map = token_map,
                .engram_pool = engram_pool,
                .dspark = dspark,
            };
        }
    }.f;

    var owned: std.ArrayList(A) = .empty;
    defer {
        for (owned.items) |a| _ = mlx.mlx_array_free(a);
        owned.deinit(testing.allocator);
    }
    var built: w_mod.BuiltBytes = .{};
    var layers: []Layer = &.{};
    defer if (layers.len > 0) testing.allocator.free(layers);
    var engrams: []w_mod.EngramLayer = &.{};
    var hash: ?engram.Hash = null;
    var token_map: []u32 = &.{};
    var engram_pool: ?*engram.ReadPool = null;
    var dspark: ?w_mod.DsparkW = null;
    var lc = mkCtx(&cfg, s, &owned, &built, &layers, &engrams, &hash, &token_map, &engram_pool, &dspark);

    // 1. loadLin: rank-1 fp8 scale and rank-1 dense weight both return Dsv41WeightLayout (no dim(scales, 1) OOB).
    {
        var w = model_weights.Weights.init(testing.allocator);
        defer w.deinit();
        try putZeros(&w, "p.weight", &.{ 32, 32 }, .uint8, s);
        try putZeros(&w, "p.scale", &.{1}, .uint8, s);
        try expectError(error.Dsv41WeightLayout, w_mod.loadLin(&lc, &w, "p", .bfloat16));
    }
    {
        var w = model_weights.Weights.init(testing.allocator);
        defer w.deinit();
        try putZeros(&w, "p.weight", &.{32}, .bfloat16, s);
        try expectError(error.Dsv41WeightLayout, w_mod.loadLin(&lc, &w, "p", .bfloat16));
    }

    // 2. loadHc: rank-1 fn_w, rank-2 scale, rank-2 base all return Dsv41WeightLayout.
    {
        var w = model_weights.Weights.init(testing.allocator);
        defer w.deinit();
        try putZeros(&w, "layers.0.hc_attn_fn", &.{24}, .float32, s);
        try putZeros(&w, "layers.0.hc_attn_scale", &.{3}, .float32, s);
        try putZeros(&w, "layers.0.hc_attn_base", &.{24}, .float32, s);
        try expectError(error.Dsv41WeightLayout, w_mod.loadHc(&lc, &w, "layers", 0, "attn"));
    }
    {
        var w = model_weights.Weights.init(testing.allocator);
        defer w.deinit();
        try putZeros(&w, "layers.0.hc_attn_fn", &.{ 24, 128 }, .float32, s);
        try putZeros(&w, "layers.0.hc_attn_scale", &.{ 1, 3 }, .float32, s);
        try putZeros(&w, "layers.0.hc_attn_base", &.{24}, .float32, s);
        try expectError(error.Dsv41WeightLayout, w_mod.loadHc(&lc, &w, "layers", 0, "attn"));
    }
    {
        var w = model_weights.Weights.init(testing.allocator);
        defer w.deinit();
        try putZeros(&w, "layers.0.hc_attn_fn", &.{ 24, 128 }, .float32, s);
        try putZeros(&w, "layers.0.hc_attn_scale", &.{3}, .float32, s);
        try putZeros(&w, "layers.0.hc_attn_base", &.{ 1, 24 }, .float32, s);
        try expectError(error.Dsv41WeightLayout, w_mod.loadHc(&lc, &w, "layers", 0, "attn"));
    }

    // 3. loadBank: rank-1 expert weight or rank-1 expert scale returns Dsv41WeightLayout.
    {
        var w = model_weights.Weights.init(testing.allocator);
        defer w.deinit();
        try putZeros(&w, "layers.0.ffn.experts.0.w1.weight", &.{32}, .int8, s);
        try putZeros(&w, "layers.0.ffn.experts.0.w1.scale", &.{ 32, 1 }, .uint8, s);
        try expectError(error.Dsv41WeightLayout, w_mod.loadBank(&lc, &w, "layers", 0, "w1", 1, 32, 32));
    }
    {
        var w = model_weights.Weights.init(testing.allocator);
        defer w.deinit();
        try putZeros(&w, "layers.0.ffn.experts.0.w1.weight", &.{ 32, 16 }, .int8, s);
        try putZeros(&w, "layers.0.ffn.experts.0.w1.scale", &.{32}, .uint8, s);
        try expectError(error.Dsv41WeightLayout, w_mod.loadBank(&lc, &w, "layers", 0, "w1", 1, 32, 32));
    }

    // 4. loadLayer: rank-1 dense wo_a.weight and rank-1 ffn.gate.weight return Dsv41WeightLayout before dim() / ownReshape.
    {
        var w = model_weights.Weights.init(testing.allocator);
        defer w.deinit();
        try putZeros(&w, "layers.0.attn.wo_a.weight", &.{32}, .bfloat16, s);
        try expectError(error.Dsv41WeightLayout, w_mod.loadLayer(&lc, &w, "layers", 0, 0));
    }
    {
        var w = model_weights.Weights.init(testing.allocator);
        defer w.deinit();
        try putZeros(&w, "layers.0.attn.wo_a.weight", &.{ 32, 32 }, .bfloat16, s);
        try putZeros(&w, "layers.0.ffn.gate.weight", &.{32}, .bfloat16, s);
        try expectError(error.Dsv41WeightLayout, w_mod.loadLayer(&lc, &w, "layers", 0, 0));
    }

    {
        cfg.layers = 64;
        defer cfg.layers = 0;
        var w = model_weights.Weights.init(testing.allocator);
        defer w.deinit();
        try putZeros(&w, "mtp.0.attn.wo_a.weight", &.{32}, .bfloat16, s);
        try expectError(error.Dsv41WeightLayout, w_mod.loadLayer(&lc, &w, "mtp", 0, 64));
    }

    // 4b. loadEmbed and dsv41_model.init: rank-1 dense embed.weight and rank-1 dense head.weight return Dsv41WeightLayout.
    {
        var w = model_weights.Weights.init(testing.allocator);
        defer w.deinit();
        try putZeros(&w, "embed.weight", &.{32}, .bfloat16, s);
        try expectError(error.Dsv41WeightLayout, w_mod.loadEmbed(&lc, &w));
    }
    {
        var w = model_weights.Weights.init(testing.allocator);
        defer w.deinit();
        try putZeros(&w, "embed.weight", &.{ 4, 32 }, .bfloat16, s);
        try putZeros(&w, "head.weight", &.{32}, .bfloat16, s);
        try putZeros(&w, "norm.weight", &.{32}, .bfloat16, s);
        const init_cfg: cfg_mod.Config = .{
            .vocab = 4,
            .dim = 32,
            .layers = 0,
            .heads = 1,
            .head_dim = 32,
            .rope_dim = 32,
            .o_groups = 1,
            .o_lora = 32,
            .moe_inter = 32,
        };
        try expectError(error.Dsv41WeightLayout, init(testing.allocator, init_cfg, &w, "", s, .{ .experts = false, .dspark = false }));
    }

    // 5. initDspark: rank-1 confidence_head.proj.weight / markov_head.embed.weight return Dsv41WeightLayout.
    for ([_]bool{ false, true }) |bad_embed| {
        var w = model_weights.Weights.init(testing.allocator);
        defer w.deinit();
        for ([_][]const u8{
            "mtp.0.attn.wo_a.weight",             "mtp.0.attn.wq_a.weight",
            "mtp.0.attn.wq_b.weight",             "mtp.0.attn.wkv.weight",
            "mtp.0.attn.wo_b.weight",             "mtp.0.ffn.gate.weight",
            "mtp.0.ffn.shared_experts.w1.weight", "mtp.0.ffn.shared_experts.w3.weight",
            "mtp.0.ffn.shared_experts.w2.weight", "mtp.0.main_proj.weight",
        }) |n| try putZeros(&w, n, &.{ 32, 32 }, .bfloat16, s);
        for ([_][]const u8{
            "mtp.0.attn_norm.weight",   "mtp.0.ffn_norm.weight",
            "mtp.0.attn.q_norm.weight", "mtp.0.attn.kv_norm.weight",
            "mtp.0.main_norm.weight",   "mtp.0.norm.weight",
        }) |n| try putZeros(&w, n, &.{32}, .bfloat16, s);
        for ([_][]const u8{ "mtp.0.hc_attn_fn", "mtp.0.hc_ffn_fn" }) |n| try putZeros(&w, n, &.{ 1, 1 }, .float32, s);
        for ([_][]const u8{
            "mtp.0.hc_attn_scale", "mtp.0.hc_attn_base",
            "mtp.0.hc_ffn_scale",  "mtp.0.hc_ffn_base",
        }) |n| try putZeros(&w, n, &.{1}, .float32, s);
        try putZeros(&w, "mtp.0.attn.attn_sink", &.{1}, .float32, s);
        try putZeros(&w, "mtp.0.ffn.gate.bias", &.{1}, .float32, s);
        for ([_][]const u8{ "w1", "w3", "w2" }) |p| {
            var wb: NameBuf = undefined;
            var sb: NameBuf = undefined;
            try putZeros(&w, try key(&wb, "mtp.0.ffn.experts.0.{s}.weight", .{p}), &.{ 32, 16 }, .int8, s);
            try putZeros(&w, try key(&sb, "mtp.0.ffn.experts.0.{s}.scale", .{p}), &.{ 32, 1 }, .uint8, s);
        }
        if (bad_embed) {
            try putZeros(&w, "mtp.0.confidence_head.proj.weight", &.{ 1, 48 }, .float32, s);
            try putZeros(&w, "mtp.0.markov_head.embed.weight", &.{16}, .bfloat16, s);
        } else {
            try putZeros(&w, "mtp.0.confidence_head.proj.weight", &.{48}, .float32, s);
            try putZeros(&w, "mtp.0.markov_head.embed.weight", &.{ 4, 16 }, .bfloat16, s);
        }
        try putZeros(&w, "mtp.0.markov_head.head.weight", &.{ 4, 16 }, .bfloat16, s);
        try expectError(error.Dsv41WeightLayout, initDspark(&lc, &w));
    }
}

test "dsv41 loop: inactive loop (depth=1, control=false) does not block canNextSpecRows or split resident core_end CBs" {
    const forward = @import("dsv41_forward.zig");
    const Hooks = struct {
        fn canQueue(_: *anyopaque, _: usize) bool {
            return true;
        }
        fn queue(_: *anyopaque, _: *Scope, _: usize, _: A, _: A, _: A, _: A, _: w_mod.SharedOp, _: ?[]const A) anyerror!w_mod.Experts.Queued {
            unreachable;
        }
        fn settle(_: *anyopaque, _: *Scope, _: usize, _: A, _: A, _: A, _: w_mod.SharedOp, _: []const i32, _: @import("sushi_trellis").rate_groups.Kept) anyerror!?A {
            unreachable;
        }
        fn apply(_: *anyopaque, _: *Scope, _: usize, _: A, _: A, _: A, _: A, _: A, _: ?w_mod.SharedOp) anyerror!A {
            unreachable;
        }
        fn lease(_: *anyopaque, _: *Scope, _: usize, _: A) anyerror!w_mod.Experts.Lease {
            unreachable;
        }
        fn release(_: *anyopaque) void {}
        fn layerResident(_: *anyopaque, _: usize) callconv(.c) bool {
            return false;
        }
    };

    var dummy_ctx: u8 = 0;
    var m: Model = undefined;
    m.gpa = testing.allocator;
    m.cfg = .{ .layers = 10, .window = 8, .index_sources = 0 };
    m.s = .{ .ctx = null };
    m.act = .bfloat16;
    m.layers = &.{};
    m.fused = false;
    m.qat_on = false;
    m.experts = .{ .hook = .{
        .ctx = &dummy_ctx,
        .apply = Hooks.apply,
        .lease = Hooks.lease,
        .release = Hooks.release,
        .layer_resident = Hooks.layerResident,
        .spec = .{ .can = Hooks.canQueue, .queue = Hooks.queue, .settle = Hooks.settle },
    } };
    m.route_spec = true;
    m.route_spec_rebuilds = 0;
    m.sync_layers = false;
    m.trace = null;
    m.tap = null;
    m.profile = null;
    m.ced_split = null;

    var lp: dsv41_model.Loop = undefined;
    lp.meta = .{
        .core_start = 4,
        .core_end = 7,
        .passes = 1,
        .entry_rank = 1,
        .dim = 32,
        .hc = 1,
        .lora_scale = 1.0,
        .round = .trainer,
        .control = false,
        .entry_sha256 = @splat(0),
        .has_core = true,
        .has_coda = true,
    };
    lp.depth = 1;
    m.loop = &lp;

    var st: State = undefined;
    st.ablation = null;
    var pass: dsv41_model.Pass = undefined;
    pass.st = &st;
    pass.ids = &.{1};
    pass.tail = null;
    pass.img = .{ .ctx = null };

    // Inactive loop (`depth == 1, !control`): both solo and joined allow CB riding into layer 4 and 7,
    // and `activeLoopCoreEnd` returns 0 so resident runs are not split at core_end.
    try testing.expectEqual(@as(usize, 0), dsv41_model.activeLoopCoreEnd(&m));
    try testing.expect(dsv41_model.canNextSpecSolo(&m, &pass, 3));
    try testing.expect(forward.canNextSpecRows(&m, 2, 3));
    try testing.expect(dsv41_model.canNextSpecSolo(&m, &pass, 6));
    try testing.expect(forward.canNextSpecRows(&m, 2, 6));

    // Active loop (`depth == 3`): both solo and joined suppress CB riding across core_start (4) and core_end (7),
    // and `activeLoopCoreEnd` returns 7.
    lp.depth = 3;
    try testing.expectEqual(@as(usize, 7), dsv41_model.activeLoopCoreEnd(&m));
    try testing.expect(!dsv41_model.canNextSpecSolo(&m, &pass, 3));
    try testing.expect(!forward.canNextSpecRows(&m, 2, 3));
    try testing.expect(!dsv41_model.canNextSpecSolo(&m, &pass, 6));
    try testing.expect(!forward.canNextSpecRows(&m, 2, 6));
    try testing.expect(dsv41_model.canNextSpecSolo(&m, &pass, 4));
    try testing.expect(forward.canNextSpecRows(&m, 2, 4));
}

test "dsv41 defer expand: L==1 eligibility, PassFixed ping-pong non-aliasing, and layer/loop/spec boundaries" {
    const base: dsv41_model.DeferExpandGate = .{
        .tp_on = true,
        .has_loop = false,
        .li = 0,
        .layers = 40,
        .spec_on = false,
        .spec_ring_empty = true,
        .rows = 1,
        .piped = false,
        .wait = false,
        .has_trace = false,
        .has_tap = false,
        .has_width_probe = false,
        .has_prof = false,
        .has_img = false,
        .next_has_engram = false,
        .next_is_dspark_target = false,
        .next_is_ced_replay = false,
        .fused = true,
        .next_hc_mix_ok = true,
        .dim_mod32_ok = true,
        .next_stage_fast_fits = true,
    };

    // 1. L == 1 through NARROW_ROWS (16) are eligible; L == 0 and L > NARROW_ROWS are excluded.
    try testing.expect(!dsv41_model.canDeferExpand(blk: {
        var g = base;
        g.rows = 0;
        break :blk g;
    }));
    for ([_]usize{ 1, 2, 6, NARROW_ROWS }) |rows| {
        var g = base;
        g.rows = rows;
        try testing.expect(dsv41_model.canDeferExpand(g));
    }
    try testing.expect(!dsv41_model.canDeferExpand(blk: {
        var g = base;
        g.rows = NARROW_ROWS + 1;
        break :blk g;
    }));

    // 2. Boundary / safety guards: TP off, loop active, final layer, speculative layer or non-empty spec_ring,
    // next Engram / DSpark target / CED replay, diagnostic hooks, and kernel shape checks.
    const must_reject = [_]struct { label: []const u8, g: dsv41_model.DeferExpandGate }{
        .{ .label = "tp_off", .g = blk: {
            var g = base;
            g.tp_on = false;
            break :blk g;
        } },
        .{ .label = "has_loop", .g = blk: {
            var g = base;
            g.has_loop = true;
            break :blk g;
        } },
        .{ .label = "final_layer", .g = blk: {
            var g = base;
            g.li = 39;
            break :blk g;
        } },
        .{ .label = "spec_on", .g = blk: {
            var g = base;
            g.spec_on = true;
            break :blk g;
        } },
        .{ .label = "spec_ring_nonempty", .g = blk: {
            var g = base;
            g.spec_ring_empty = false;
            break :blk g;
        } },
        .{ .label = "piped", .g = blk: {
            var g = base;
            g.piped = true;
            break :blk g;
        } },
        .{ .label = "wait", .g = blk: {
            var g = base;
            g.wait = true;
            break :blk g;
        } },
        .{ .label = "trace", .g = blk: {
            var g = base;
            g.has_trace = true;
            break :blk g;
        } },
        .{ .label = "tap", .g = blk: {
            var g = base;
            g.has_tap = true;
            break :blk g;
        } },
        .{ .label = "width_probe", .g = blk: {
            var g = base;
            g.has_width_probe = true;
            break :blk g;
        } },
        .{ .label = "prof", .g = blk: {
            var g = base;
            g.has_prof = true;
            break :blk g;
        } },
        .{ .label = "img", .g = blk: {
            var g = base;
            g.has_img = true;
            break :blk g;
        } },
        .{ .label = "next_engram", .g = blk: {
            var g = base;
            g.next_has_engram = true;
            break :blk g;
        } },
        .{ .label = "next_dspark_target", .g = blk: {
            var g = base;
            g.next_is_dspark_target = true;
            break :blk g;
        } },
        .{ .label = "next_ced_replay", .g = blk: {
            var g = base;
            g.next_is_ced_replay = true;
            break :blk g;
        } },
        .{ .label = "not_fused", .g = blk: {
            var g = base;
            g.fused = false;
            break :blk g;
        } },
        .{ .label = "hc_mix_mismatch", .g = blk: {
            var g = base;
            g.next_hc_mix_ok = false;
            break :blk g;
        } },
        .{ .label = "dim_not_mod32", .g = blk: {
            var g = base;
            g.dim_mod32_ok = false;
            break :blk g;
        } },
        .{ .label = "stage_fast_no_fit", .g = blk: {
            var g = base;
            g.next_stage_fast_fits = false;
            break :blk g;
        } },
    };
    for (must_reject) |case| {
        try testing.expect(!dsv41_model.canDeferExpand(case.g));
    }

    // 3. Full 40-layer DS4.1 schedule + PassFixed ping-pong non-aliasing invariant across L=1 (plain & DSpark):
    // Layer 0 starts with pf.x[0] live (`x_turn = 0`), `pend_ex = false`. Every layer reads `pf.x[x_turn]` (and
    // `pend_ex` if deferred by `li - 1`), writes `out.x` into the strictly disjoint opposite slot `pf.x[x_turn ^ 1]`,
    // releases `pf.x[x_turn]`, and flips `x_turn`. Engram layers (1, 14), DSpark targets, and post-layer-39 head
    // always observe materialized `p.x` (`pend_ex == false`).
    const c = try cfg_mod.parseText(cfg_mod.release_config);
    for ([_]bool{ false, true }) |drafting| {
        var x_turn: u1 = 0;
        var cpre_turn: u1 = 0;
        var pend_ex = false;
        var deferred_count: usize = 0;
        for (0..c.layers) |li| {
            // Consumers that read materialized `p.x` before `blockWith` must never see deferred `pend_ex`.
            if (c.engram.layerAt(li) != null or (drafting and c.isDsparkTarget(li))) {
                try testing.expect(!pend_ex);
            }
            const read_x_slot = x_turn;
            const read_cpre_slot = cpre_turn;
            // `engramWrite` flips `x_turn` into the opposite sole slot when Engram fires on `li`.
            const post_input_x_slot: u1 = if (c.engram.layerAt(li) != null) read_x_slot ^ 1 else read_x_slot;
            const write_x_slot: u1 = post_input_x_slot ^ 1;
            const write_cpre_slot: u1 = read_cpre_slot ^ 1;
            // Read and write PassFixed slots are strictly disjoint on every layer regardless of deferral.
            try testing.expect(write_x_slot != post_input_x_slot);
            try testing.expect(write_cpre_slot != read_cpre_slot);

            const has_next = li + 1 < c.layers;
            var g = base;
            g.li = li;
            g.layers = c.layers;
            g.next_has_engram = has_next and c.engram.layerAt(li + 1) != null;
            g.next_is_dspark_target = has_next and drafting and c.isDsparkTarget(li + 1);
            const defer_this = dsv41_model.canDeferExpand(g);
            if (defer_this) deferred_count += 1;
            pend_ex = defer_this;
            x_turn = write_x_slot;
            cpre_turn = write_cpre_slot;
        }
        // Final layer must never defer so `finishPass` / `headLogits` always read materialized `p.x`.
        try testing.expect(!pend_ex);
        // Without DSpark drafting: 40 layers - 1 final - 2 pre-Engram (layers 0 and 13) = 37 deferred layers.
        if (!drafting) try testing.expectEqual(@as(usize, c.layers - 1 - c.engram.n), deferred_count);
    }
}

test "dsv41 moe: joinedDecodeMoeOutDtype selects native BF16 on TP joined 17..192 rows and stays F32 otherwise" {
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, moe_mod.joinedDecodeMoeOutDtype(true, true, .bfloat16, .bfloat16));
    try testing.expectEqual(mlx.mlx_dtype.float32, moe_mod.joinedDecodeMoeOutDtype(false, true, .bfloat16, .bfloat16));
    try testing.expectEqual(mlx.mlx_dtype.float32, moe_mod.joinedDecodeMoeOutDtype(true, false, .bfloat16, .bfloat16));
    try testing.expectEqual(mlx.mlx_dtype.float32, moe_mod.joinedDecodeMoeOutDtype(true, true, .bfloat16, .float32));
    try testing.expectEqual(mlx.mlx_dtype.float32, moe_mod.joinedDecodeMoeOutDtype(true, true, .float32, .bfloat16));
}
