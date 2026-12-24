// Unit and kernel tests extracted from trunk.zig.

const std = @import("std");
const test_note = @import("test_note.zig");
const expert_stream_fixtures = @import("expert_stream_fixtures_test.zig");
const imatrix_capture = @import("imatrix.zig");
const sushi_trellis = @import("sushi_trellis");
const mlx = @import("tensor.zig");
const test_support = @import("test_support.zig");
const TrellisMoeHarness = test_support.TrellisMoeHarness;
const mlxSettledActiveBytes = test_support.mlxSettledActiveBytes;
const testReadF32 = test_support.testReadF32;
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const ModelConfig = model_mod.ModelConfig;
const trunk = @import("trunk.zig");
const trunk_kernels = @import("trunk_kernels.zig");
const expectError = @import("test_expect.zig").expectError;

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "a streamed expert engine whose imatrix collector fails is deinit'd, not only freed" {
    try test_note.needArchs(&.{"qwen4"});
    try mlx.requireGpu();
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try expert_stream_fixtures.writeTinyExpertCheckpoint(t.allocator, tmp.dir, 4, 64, 64);
    defer t.allocator.free(raw);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(t.io, &path_buf);
    const config = ModelConfig{ .model_type = "qwen4_exp", .num_hidden_layers = 1, .num_experts = 4, .hidden_size = 64, .moe_intermediate_size = 64, .expert_cache_bytes = 2 * 24576, .expert_source_dir = path_buf[0..path_len] };
    // Armed capture: the collector is the allocation that can fail after the engine exists.
    _ = setenv(imatrix_capture.ENV_VAR, "/nonexistent/imatrix.safetensors", 1);
    defer _ = unsetenv(imatrix_capture.ENV_VAR);
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = fail_index });
        const parts = trunk.Trunk.initExpertStream(failing.allocator(), &config, mlx.gpuStream()) catch continue;
        try t.expect(parts.imatrix != null);
        parts.imatrix.?.deinit();
        parts.engine.deinit();
        failing.allocator().destroy(parts.engine);
        break;
    }
}

test "batched decode mask at verify width: row j of slot n sees its own causal prefix only" {
    try mlx.requireGpu();
    const t = std.testing;
    var xfm: trunk.Trunk = undefined;
    xfm.s = mlx.gpuStream();
    xfm.allocator = t.allocator;
    xfm.cells = .{};
    // Two slots, three verify rows each; kv_len is the length AFTER the rows were appended.
    const kv_lens = [_]i32{ 5, 8 };
    const mask = try xfm.buildBatchedDecodeMask(&kv_lens, 8, 3);
    defer _ = mlx.mlx_array_free(mask);
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, mask, .float32, xfm.s));
    try mlx.check(mlx.mlx_array_eval(f));
    const d = mlx.mlx_array_data_float32(f) orelse return error.TensorArrayDataNull;
    const sh = mlx.getShape(f);
    try t.expectEqual(@as(c_int, 2), sh[0]);
    try t.expectEqual(@as(c_int, 3), sh[2]);
    try t.expectEqual(@as(c_int, 8), sh[3]);
    for (0..2) |n| for (0..3) |j| for (0..8) |pos| {
        const visible = @as(i32, @intCast(pos)) < kv_lens[n] - 3 + 1 + @as(i32, @intCast(j));
        const v = d[(n * 3 + j) * 8 + pos];
        if (visible) try t.expectEqual(@as(f32, 0.0), v) else try t.expect(v == -std.math.inf(f32));
    };
}

const testing = std.testing;

test "TrunkCells.destroy frees partial-null cells independently without leaking" {
    const alloc = testing.allocator;
    const layer_weights = @import("layer_weights.zig");
    {
        const bc = try alloc.create(layer_weights.BitsCache);
        bc.* = .{};
        var cells: trunk.TrunkCells = .{ .bits_cache = bc };
        cells.destroy(alloc);
        try testing.expect(cells.bits_cache == null and cells.consts == null);
    }
    {
        const cs = try alloc.create(trunk.TrunkConsts);
        cs.* = .{};
        var cells: trunk.TrunkCells = .{ .consts = cs };
        cells.destroy(alloc);
        try testing.expect(cells.bits_cache == null and cells.consts == null);
    }
    {
        var cells = try trunk.TrunkCells.create(alloc);
        cells.destroy(alloc);
        cells.destroy(alloc); // idempotent
        try testing.expect(cells.bits_cache == null and cells.consts == null);
    }
}

// Bar: after the conv, freeing the chunk input leaves only the tail resident.

// Bar: output and stored state byte-equal with the copy on and off.

// Bar: every layer's tail is copied and named in a cadence eval inside the loop (the peak itself is measured live, not on a tiny fixture).

test "fused SwiGLU is bit-identical to the sigmoid+multiply+multiply chain" {
    try mlx.requireGpu();
    // The reason this kernel exists instead of extending mlx_compile to the
    // silu arm: the compiled fusion is NOT bit-identical (greedy diverged at
    // token ~55 on a 40-layer MoE). Assert what the compiled path could not.
    const s = mlx.gpuStream();
    const allocator = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x51117001);
    const rnd = prng.random();
    trunk_kernels.swiglu_fused_override = true;
    defer trunk_kernels.swiglu_fused_override = null;

    // Sizes that are and are not multiples of the threadgroup, so the grid
    // round-up and the kernel's bound check are both exercised.
    for ([_]c_int{ 8, 512, 4096, 4097 }) |n| {
        for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
            const cnt: usize = @intCast(n);
            const gbuf = try allocator.alloc(f32, cnt);
            defer allocator.free(gbuf);
            const ubuf = try allocator.alloc(f32, cnt);
            defer allocator.free(ubuf);
            for (gbuf, 0..) |*v, i| v.* = switch (i % 5) {
                0 => -30.0,
                1 => 25.0,
                2 => 0.0,
                else => (rnd.float(f32) - 0.5) * 10.0,
            };
            for (ubuf) |*v| v.* = (rnd.float(f32) - 0.5) * 4.0;

            const sh = [_]c_int{n};
            const g32 = mlx.mlx_array_new_data(gbuf.ptr, &sh, 1, .float32);
            defer _ = mlx.mlx_array_free(g32);
            const u32a = mlx.mlx_array_new_data(ubuf.ptr, &sh, 1, .float32);
            defer _ = mlx.mlx_array_free(u32a);
            var gate = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gate);
            try mlx.check(mlx.mlx_astype(&gate, g32, dt, s));
            var up = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(up);
            try mlx.check(mlx.mlx_astype(&up, u32a, dt, s));

            // Reference: exactly the ops computeGeglu's fallback issues.
            var sig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sig);
            try mlx.check(mlx.mlx_sigmoid(&sig, gate, s));
            var act = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(act);
            try mlx.check(mlx.mlx_multiply(&act, gate, sig, s));
            var ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref);
            try mlx.check(mlx.mlx_multiply(&ref, act, up, s));

            const got = (try trunk_kernels.fusedSwiGLU(s, gate, up)) orelse return error.FusedSwigluDeclined;
            defer _ = mlx.mlx_array_free(got);

            const ref_host = try allocator.alloc(f32, cnt);
            defer allocator.free(ref_host);
            const got_host = try allocator.alloc(f32, cnt);
            defer allocator.free(got_host);
            try testReadF32(ref, ref_host, s);
            try testReadF32(got, got_host, s);
            try testing.expectEqualSlices(f32, ref_host, got_host);
        }
    }
}

test "fused SwiGLU config cache keys on the SHAPE, not the element count (restore crash)" {
    try mlx.requireGpu();
    // Live 2026-07-29: a 16-token hot-cache-restore suffix prefill on a MoE
    // killed the server with "[matmul] (1,16,512) vs (8192,2048)". A MoE
    // layer's SwiGLU at 16 tokens is (1,16,512) = 8192 elements — the SAME
    // count, rank and dtype as a dense mlp_only layer at decode (1,1,8192).
    // The config cache was keyed on {n, tg, ndim, dtype}, so the second call
    // reused a config whose baked OUTPUT SHAPE was the first caller's, and
    // the dense down-proj matmul died on the mislabeled activation. The key
    // must be the full shape; equal products are not equal shapes.
    const s = mlx.gpuStream();
    const allocator = testing.allocator;
    trunk_kernels.swiglu_fused_override = true;
    defer trunk_kernels.swiglu_fused_override = null;

    const shapes = [2][3]c_int{ .{ 1, 16, 512 }, .{ 1, 1, 8192 } };
    for (shapes) |sh| {
        const cnt: usize = 8192;
        const buf = try allocator.alloc(f32, cnt);
        defer allocator.free(buf);
        for (buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) - 3.0;
        const a32 = mlx.mlx_array_new_data(buf.ptr, &sh, 3, .float32);
        defer _ = mlx.mlx_array_free(a32);
        var gate = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gate);
        try mlx.check(mlx.mlx_astype(&gate, a32, .bfloat16, s));

        const got = (try trunk_kernels.fusedSwiGLU(s, gate, gate)) orelse return error.FusedSwigluDeclined;
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_array_eval(got));
        const osh = mlx.getShape(got);
        try testing.expectEqualSlices(c_int, &sh, osh);
    }
}

test "fused SwiGLU matches the chain on EVERY finite bf16 gate value" {
    try mlx.requireGpu();
    // Random sampling said bit-identical while the live model diverged at
    // token ~55, so the sigmoid is swept exhaustively instead: all 65536 bf16
    // bit patterns, which is the whole domain of the activation.
    const s = mlx.gpuStream();
    const allocator = testing.allocator;
    trunk_kernels.swiglu_fused_override = true;
    defer trunk_kernels.swiglu_fused_override = null;

    const N: usize = 1 << 16;
    const sh = [_]c_int{@intCast(N)};
    // An f32 whose low 16 mantissa bits are zero converts to bf16 EXACTLY, so
    // walking the top half of the f32 word walks every bf16 pattern there is —
    // subnormals, both zeros, infinities and NaNs included.
    const gbuf = try allocator.alloc(f32, N);
    defer allocator.free(gbuf);
    for (gbuf, 0..) |*v, i| v.* = @bitCast(@as(u32, @intCast(i)) << 16);
    const g32 = mlx.mlx_array_new_data(gbuf.ptr, &sh, 1, .float32);
    defer _ = mlx.mlx_array_free(g32);
    var gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate);
    try mlx.check(mlx.mlx_astype(&gate, g32, .bfloat16, s));

    const ones = try allocator.alloc(f32, N);
    defer allocator.free(ones);
    for (ones, 0..) |*v, i| v.* = if (i % 3 == 0) 1.0 else if (i % 3 == 1) -0.375 else 2.5;
    const up32 = mlx.mlx_array_new_data(ones.ptr, &sh, 1, .float32);
    defer _ = mlx.mlx_array_free(up32);
    var up = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up);
    try mlx.check(mlx.mlx_astype(&up, up32, .bfloat16, s));

    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, gate, s));
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    try mlx.check(mlx.mlx_multiply(&act, gate, sig, s));
    var ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref);
    try mlx.check(mlx.mlx_multiply(&ref, act, up, s));

    const got = (try trunk_kernels.fusedSwiGLU(s, gate, up)) orelse return error.FusedSwigluDeclined;
    defer _ = mlx.mlx_array_free(got);

    const ref_host = try allocator.alloc(f32, N);
    defer allocator.free(ref_host);
    const got_host = try allocator.alloc(f32, N);
    defer allocator.free(got_host);
    try testReadF32(ref, ref_host, s);
    try testReadF32(got, got_host, s);
    var bad: usize = 0;
    var first: usize = 0;
    for (ref_host, got_host, 0..) |r, g, i| {
        // NaN inputs produce NaN on both sides; compare them as bit patterns.
        const same = (std.math.isNan(r) and std.math.isNan(g)) or r == g;
        if (!same) {
            if (bad == 0) first = i;
            bad += 1;
        }
    }
    if (bad != 0) {
        std.debug.print("swiglu mismatch on {d}/{d} bf16 values; first at 0x{X:0>4}: ref={d} got={d}\n", .{ bad, N, first, ref_host[first], got_host[first] });
    }
    try testing.expectEqual(@as(usize, 0), bad);
}

test "fused SwiGLU declines mismatched shapes rather than reading out of bounds" {
    const s = mlx.gpuStream();
    trunk_kernels.swiglu_fused_override = true;
    defer trunk_kernels.swiglu_fused_override = null;
    const g_sh = [_]c_int{ 4, 8 };
    const u_sh = [_]c_int{ 4, 4 };
    var gbuf: [32]f32 = @splat(0.5);
    var ubuf: [16]f32 = @splat(0.25);
    const g32 = mlx.mlx_array_new_data(&gbuf, &g_sh, 2, .float32);
    defer _ = mlx.mlx_array_free(g32);
    const u32a = mlx.mlx_array_new_data(&ubuf, &u_sh, 2, .float32);
    defer _ = mlx.mlx_array_free(u32a);
    var g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g);
    try mlx.check(mlx.mlx_astype(&g, g32, .bfloat16, s));
    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    try mlx.check(mlx.mlx_astype(&u, u32a, .bfloat16, s));
    try testing.expect((try trunk_kernels.fusedSwiGLU(s, g, u)) == null);
    // f32 is declined outright — see the dtype gate's comment.
    try testing.expect((try trunk_kernels.fusedSwiGLU(s, g32, g32)) == null);
}

// Helper for the GDN seq-kernel parity test below: run the recurrence via the
// requested kernel variant and return the FINAL state [B,Hv,Dv,Dk] as f32.

// Like gdnTestRun(seq=true) but returns the state at an arbitrary position `pos`
// (not just the last) — mirrors what `ssmRollbackFromCapture` slices out.

// ── GDN blocked-seq kernel test harness ──

test "decodeAsyncLadderStride: ships OFF (measured negative); auto/<n> opt in" {
    const t = testing;
    // Unset and "auto" both take the measured default; a caller must be able
    // to turn the ladder OFF for an A/B, and a silent fallback to ON would
    // make the off-cell output-identical to the on-cell and read as a null win.
    try t.expectEqual(@as(u32, 0), trunk.Trunk.decodeAsyncLadderStride(null));
    try t.expectEqual(@as(u32, 0), trunk.Trunk.decodeAsyncLadderStride(""));
    try t.expectEqual(@as(u32, 0), trunk.Trunk.decodeAsyncLadderStride("0"));
    try t.expectEqual(@as(u32, 0), trunk.Trunk.decodeAsyncLadderStride("off"));
    try t.expectEqual(@as(u32, 8), trunk.Trunk.decodeAsyncLadderStride("auto"));
    try t.expectEqual(@as(u32, 1), trunk.Trunk.decodeAsyncLadderStride("1"));
    try t.expectEqual(@as(u32, 4), trunk.Trunk.decodeAsyncLadderStride("4"));
    // Garbage stays OFF rather than silently enabling a measured-negative lever.
    try t.expectEqual(@as(u32, 0), trunk.Trunk.decodeAsyncLadderStride("banana"));
}

test "prefillEvalCadenceApplies: spec-verify-width forwards skip the cadence entirely" {
    const t = std.testing;
    // Spec-decode verify forwards (PLD/drafter/MTP: seq 2..9) are
    // decode-shaped — KB-scale transients — but ride the prefill layer loop
    // because they're multi-token. The mid-loop eval() cadence only costs
    // them synchronous pipeline drains (measured: cadence 4 on the 64-layer
    // qwen3.6-27B = 16 drains per MTP round, ~13 ms of a 48 ms depth-1
    // round, superlinear in draft depth). seq-1 decode never ran cadence
    // evals, so exempting verify widths bounds nothing new.
    try t.expect(!trunk.Trunk.prefillEvalCadenceApplies(2));
    try t.expect(!trunk.Trunk.prefillEvalCadenceApplies(9));
    try t.expect(!trunk.Trunk.prefillEvalCadenceApplies(31));
    // Real prefill chunks keep the cadence (and the budget-driven flip).
    try t.expect(trunk.Trunk.prefillEvalCadenceApplies(32));
    try t.expect(trunk.Trunk.prefillEvalCadenceApplies(512));
    try t.expect(trunk.Trunk.prefillEvalCadenceApplies(8192));
}

test "prefillEvalCadence: quantized-KV dequant forces eval-per-layer even at fused head dims" {
    const t = std.testing;
    // hd 128 is fused (zero scores) but denseView rebuilds the FULL cache per
    // layer under --kv-quant: 2 x 600K x 8 x 128 x 2B = 2.46 GB > 2 GiB.
    try t.expectEqual(@as(u32, 1), trunk.Trunk.prefillEvalCadence(48, 128, 8, 8, 8192, 600_000, true));
    // Same shape with dense fp16 KV: nothing to dequantize, keep coarse.
    try t.expectEqual(@as(u32, 48), trunk.Trunk.prefillEvalCadence(48, 128, 8, 8, 8192, 600_000, false));
}

// ── fused hd-256 prefill attention parity ──

// ── Verify-width QSA gather (S = 2 .. FUSED256_MIN_Q_LEN-1) ──

// ── Fused sparse attention at verify widths (sushi_attn_qsa256_q) ──

// ── KV cache growth policy (issue #110) ──────────────────────────────────────

// ── Constant-table dtype class guard ─────────────────────────────────────────
// A constant lookup table built at load in f32 and multiplied into a bf16
// activation PROMOTES the product to f32 (mlx's promotion rule). Once that
// product was post-RoPE q/k, so the f32 travelled through SDPA, o_proj and the
// residual — every projection and expert weight for the REST of the forward was
// upcast on read, at 3x the token cost, with nothing in the op count, the
// kernel choice or a pre-loop dtype log to show for it.

test "dtypeStep reports a residual change once, in the direction it moved" {
    // Pure decision layer of [dtype-trace]. The mscale bug presented as a
    // UNIFORM 3x with an identical op count, so the only cheap way to find the
    // next one is to watch the residual itself — and a watcher that reports
    // every layer is unreadable while one that reports only the endpoints
    // can't say WHERE it happened.
    try std.testing.expectEqual(mlx.DtypeStep.quiet, mlx.dtypeStep(.bfloat16, .bfloat16));
    try std.testing.expectEqual(mlx.DtypeStep.widened, mlx.dtypeStep(.bfloat16, .float32));
    try std.testing.expectEqual(mlx.DtypeStep.narrowed, mlx.dtypeStep(.float32, .bfloat16));
    // Equal width but a different dtype still changes kernel selection.
    try std.testing.expectEqual(mlx.DtypeStep.changed, mlx.dtypeStep(.bfloat16, .float16));

    // Walk a stack that widens at layer 7 and stays wide: exactly one report,
    // naming layer 7. A per-layer dump would emit 40 lines; endpoints alone
    // would say "it widened" without saying where.
    const stack = [_]mlx.mlx_dtype{
        .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16,
        .float32,  .float32,  .float32,  .float32,
    };
    var prev = stack[0];
    var reports: usize = 0;
    var first_at: usize = 0;
    for (stack[1..], 1..) |cur, idx| {
        if (mlx.dtypeStep(prev, cur) != .quiet) {
            if (reports == 0) first_at = idx;
            reports += 1;
        }
        prev = cur;
    }
    try std.testing.expectEqual(@as(usize, 1), reports);
    try std.testing.expectEqual(@as(usize, 7), first_at);
}

test "dtypeTraceArm latches one trace per forward path" {
    // The trace must fire on the FIRST forward of each path and then cost
    // nothing — a per-layer FFI dtype read on every token would be a real
    // (small) tax, and repeated identical lines would bury the one that
    // matters. Distinct paths latch independently so a vision tower and its
    // text trunk both get traced in the same boot.
    mlx.resetDtypeTraceForTest();
    try std.testing.expect(mlx.dtypeTraceArm("moe"));
    try std.testing.expect(!mlx.dtypeTraceArm("moe"));
    try std.testing.expect(mlx.dtypeTraceArm("vision"));
    try std.testing.expect(!mlx.dtypeTraceArm("vision"));
    try std.testing.expect(!mlx.dtypeTraceArm("moe"));
}

// The YaRN `mscale != 1.0` arm registered only an `errdefer` for its `scaled` intermediate, so
// every successful call leaked one array per decode tick, each pinning its `MTLSharedEvent`,
// until the process wedged at the 65,535 cap. Settled residency is the observable.
test "trunk_kernels.ropeAngleRows hands back every array it builds, success path included" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const allocator = testing.allocator;

    var freq_buf: [32]f32 = undefined;
    for (&freq_buf, 0..) |*f, i| f.* = std.math.pow(f32, 10000000.0, @as(f32, @floatFromInt(i)) / 32.0);
    const f_shape = [_]c_int{32};
    const freqs = mlx.mlx_array_new_data(&freq_buf, &f_shape, 1, .float32);
    defer _ = mlx.mlx_array_free(freqs);
    try mlx.check(mlx.mlx_array_eval(freqs));
    const no_base = mlx.mlx_optional_float{ .value = 0, .has_value = false };
    // qwen4_exp geometry: head_dim 256 x partial_rotary_factor 0.25.
    const rd: c_int = 64;

    // 1.0 is the unscaled arm; the second value is the YaRN attention factor at `factor: 4.0`.
    for ([_]f32{ 1.0, 1.1386294364929199 }) |mscale| {
        const c0 = mlx.op_count.load(.monotonic);
        const warm = try trunk_kernels.ropeAngleRows(s, rd, no_base, freqs, 0, 1, allocator, mscale);
        const n_ops = mlx.op_count.load(.monotonic) - c0;
        try mlx.check(mlx.mlx_array_eval(warm));
        _ = mlx.mlx_array_free(warm);
        try testing.expect(n_ops >= 2);

        var k: u64 = 0;
        while (k <= n_ops) : (k += 1) {
            const base = mlxSettledActiveBytes(s);
            mlx.fault.arm(k); // arm(0) is a no-op arm: the SUCCESS path
            const r = trunk_kernels.ropeAngleRows(s, rd, no_base, freqs, @intCast(k + 1), 1, allocator, mscale);
            mlx.fault.disarm();
            if (r) |a| {
                try mlx.check(mlx.mlx_array_eval(a));
                _ = mlx.mlx_array_free(a);
            } else |err| try testing.expectEqual(error.TensorError, err);
            const after = mlxSettledActiveBytes(s);
            if (after != base) std.debug.print(
                "[angle-rows] mscale={d} k={d}: base {d} after {d}\n",
                .{ mscale, k, base, after },
            );
            try testing.expectEqual(base, after);
        }
    }
}

// ── Chunked vision splice (issue #197) ───────────────────────────────────────
// A vision prompt prefills in chunks; the splice's row lookup is a cumsum over
// the CURRENT forward's placeholder mask, so each chunk passes the rows earlier
// chunks consumed as `row_offset` — a restarted scatter silently reuses the
// first image rows in every chunk (coherent output, wrong image content).

test "spliceVisionRows: two chunks with row offsets equal the whole-prompt splice" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    const hidden: c_int = 4;
    const seq: c_int = 6;
    const img_id: u32 = 99;
    // token ids: [7, 99, 99, 8, 99, 9] — placeholders at 1, 2 (chunk A) and 4
    // (chunk B), so the boundary lands INSIDE the image row sequence.
    const ids = [_]i32{ 7, 99, 99, 8, 99, 9 };
    // h rows: row i filled with i+1 (bf16-exact values).
    var h_data: [6 * 4]f32 = undefined;
    for (0..6) |r| for (0..4) |c| {
        h_data[r * 4 + c] = @floatFromInt(r + 1);
    };
    // vision rows: row k filled with 100+k — distinct per row, so a restarted
    // scatter (row 0 reused in chunk B) produces different bytes.
    var ve_data: [3 * 4]f32 = undefined;
    for (0..3) |r| for (0..4) |c| {
        ve_data[r * 4 + c] = @floatFromInt(100 + r);
    };
    const ve_shape = [_]c_int{ 1, 3, hidden };
    const ve = mlx.mlx_array_new_data(&ve_data, &ve_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(ve);

    const readRow = struct {
        fn f(arr: mlx.mlx_array, row: usize, out: *[4]f32, st: mlx.mlx_stream) !void {
            var f32arr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f32arr);
            try mlx.check(mlx.mlx_astype(&f32arr, arr, .float32, st));
            try mlx.check(mlx.mlx_array_eval(f32arr));
            const ptr = mlx.mlx_array_data_float32(f32arr).?;
            for (0..4) |c| out[c] = ptr[row * 4 + c];
        }
    }.f;

    // Whole-prompt splice (the reference: what the unchunked path computes).
    var full_rows: [6][4]f32 = undefined;
    {
        const h_shape = [_]c_int{ 1, seq, hidden };
        const h = mlx.mlx_array_new_data(&h_data, &h_shape, 3, .float32);
        const ids_shape = [_]c_int{ 1, seq };
        const tid = mlx.mlx_array_new_data(&ids, &ids_shape, 2, .int32);
        defer _ = mlx.mlx_array_free(tid);
        const spliced = try trunk.Trunk.spliceVisionRows(h, tid, ve, img_id, 0, 0, s);
        defer _ = mlx.mlx_array_free(spliced);
        for (0..6) |r| try readRow(spliced, r, &full_rows[r], s);
    }

    // Chunk A = tokens [0..3), offset 0; chunk B = tokens [3..6), offset 2
    // (chunk A consumed 2 placeholder rows).
    const chunks = [_]struct { start: usize, len: c_int, off: usize }{
        .{ .start = 0, .len = 3, .off = 0 },
        .{ .start = 3, .len = 3, .off = 2 },
    };
    for (chunks) |ck| {
        const h_shape = [_]c_int{ 1, ck.len, hidden };
        const h = mlx.mlx_array_new_data(h_data[ck.start * 4 ..].ptr, &h_shape, 3, .float32);
        const ids_shape = [_]c_int{ 1, ck.len };
        const tid = mlx.mlx_array_new_data(ids[ck.start..].ptr, &ids_shape, 2, .int32);
        defer _ = mlx.mlx_array_free(tid);
        const spliced = try trunk.Trunk.spliceVisionRows(h, tid, ve, img_id, 0, ck.off, s);
        defer _ = mlx.mlx_array_free(spliced);
        for (0..@intCast(ck.len)) |r| {
            var got: [4]f32 = undefined;
            try readRow(spliced, r, &got, s);
            for (0..4) |c| try std.testing.expectEqual(full_rows[ck.start + r][c], got[c]);
        }
    }
}

test "spliceVisionRows: the rows of a skipped leading block are not needed once the offset drops by their count" {
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    const img_id: u32 = 99;
    // [7, 99, 99, 8, 99, 9]: the first block holds one row; a prefix of three tokens restores it
    // and the second block's first row, so the tail splices from row 2 of the whole array.
    const ids = [_]i32{ 8, 99, 9 };
    var h_data: [3 * 4]f32 = undefined;
    for (0..3) |r| for (0..4) |c| {
        h_data[r * 4 + c] = @floatFromInt(r + 1);
    };
    var ve_data: [3 * 4]f32 = undefined;
    for (0..3) |r| for (0..4) |c| {
        ve_data[r * 4 + c] = @floatFromInt(100 + r);
    };
    const h_shape = [_]c_int{ 1, 3, 4 };
    const ids_shape = [_]c_int{ 1, 3 };
    const tid = mlx.mlx_array_new_data(&ids, &ids_shape, 2, .int32);
    defer _ = mlx.mlx_array_free(tid);

    const whole = mlx.mlx_array_new_data(&ve_data, &[_]c_int{ 1, 3, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(whole);
    const tail_only = mlx.mlx_array_new_data(ve_data[4..].ptr, &[_]c_int{ 1, 2, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(tail_only);

    const h_a = mlx.mlx_array_new_data(&h_data, &h_shape, 3, .float32);
    const via_whole = try trunk.Trunk.spliceVisionRows(h_a, tid, whole, img_id, 0, 2, s);
    defer _ = mlx.mlx_array_free(via_whole);
    const h_b = mlx.mlx_array_new_data(&h_data, &h_shape, 3, .float32);
    const via_tail = try trunk.Trunk.spliceVisionRows(h_b, tid, tail_only, img_id, 0, 1, s);
    defer _ = mlx.mlx_array_free(via_tail);

    for ([_]mlx.mlx_array{ via_whole, via_tail }) |arr| try mlx.check(mlx.mlx_array_eval(arr));
    var f_whole = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f_whole);
    var f_tail = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f_tail);
    try mlx.check(mlx.mlx_astype(&f_whole, via_whole, .float32, s));
    try mlx.check(mlx.mlx_astype(&f_tail, via_tail, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f_whole));
    try mlx.check(mlx.mlx_array_eval(f_tail));
    const a = mlx.mlx_array_data_float32(f_whole).?[0..12];
    const b = mlx.mlx_array_data_float32(f_tail).?[0..12];
    try std.testing.expectEqualSlices(f32, a, b);
    try std.testing.expectEqual(@as(f32, 102), b[4]);
}

test "spliceVisionRows: on the engine's stream the splice gives MLX's bytes, image and video rows at any offset" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const hidden: usize = 64;
    const Case = struct { ids: []const i32, rows: usize, offset: usize, video: u32 };
    const cases = [_]Case{
        .{ .ids = &.{ 1, 2, 9, 9, 9, 9, 3 }, .rows = 4, .offset = 0, .video = 0 },
        .{ .ids = &.{ 9, 9, 3, 4 }, .rows = 6, .offset = 4, .video = 0 },
        .{ .ids = &.{ 1, 9, 11, 11, 9, 2 }, .rows = 4, .offset = 0, .video = 11 },
        .{ .ids = &.{ 1, 2, 3 }, .rows = 4, .offset = 0, .video = 0 },
        .{ .ids = &.{ 1, 9, 9, 9 }, .rows = 2, .offset = 1, .video = 0 },
    };
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    for (cases, 0..) |c, ci| {
        const t = c.ids.len;
        const hv = try a.alloc(f32, t * hidden);
        defer a.free(hv);
        const ev = try a.alloc(f32, c.rows * hidden);
        defer a.free(ev);
        var prng = std.Random.DefaultPrng.init(ci + 1);
        for (hv) |*x| x.* = prng.random().float(f32) * 2 - 1;
        for (ev) |*x| x.* = prng.random().float(f32) * 8 - 4;
        var bytes: [2][]u8 = undefined;
        var made: usize = 0;
        defer for (bytes[0..made]) |b| a.free(b);
        for ([_]mlx.mlx_stream{ gpu, mlx.engine.stream() }) |s| {
            const hf = try mlx.newData(hv.ptr, &[_]c_int{ 1, @intCast(t), @intCast(hidden) }, .float32);
            defer _ = mlx.mlx_array_free(hf);
            const ef = try mlx.newData(ev.ptr, &[_]c_int{ 1, @intCast(c.rows), @intCast(hidden) }, .float32);
            defer _ = mlx.mlx_array_free(ef);
            var e = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(e);
            try mlx.check(mlx.mlx_astype(&e, ef, .bfloat16, s));
            const ids = try mlx.newData(c.ids.ptr, &[_]c_int{ 1, @intCast(t) }, .int32);
            defer _ = mlx.mlx_array_free(ids);
            // The splice takes `h`.
            var h = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&h, hf, .bfloat16, s));
            const out = try trunk.Trunk.spliceVisionRows(h, ids, e, 9, c.video, c.offset, s);
            defer _ = mlx.mlx_array_free(out);
            var cont = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cont);
            try mlx.check(mlx.mlx_contiguous(&cont, out, false, s));
            try mlx.check(mlx.mlx_array_eval(cont));
            const n = mlx.mlx_array_size(cont) * mlx.mlx_array_itemsize(cont);
            bytes[made] = try a.dupe(u8, mlx.mlx_array_data_uint8(cont).?[0..n]);
            made += 1;
        }
        try std.testing.expectEqualSlices(u8, bytes[0], bytes[1]);
    }
}

test "spliceVisionRows: video placeholders are scattered like image rows (Qwen video_token_id)" {
    // Live 2026-08-26 (qwen4_exp, 4-frame clip): 690 <|video_pad|> tokens were
    // inserted and the tower encoded 690 rows, but the mask keyed on image |
    // audio ids only, so no video row ever reached the prompt and the model
    // described a clip it never saw.
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    const hidden: c_int = 4;
    const img_id: u32 = 99;
    const vid_id: u32 = 77;
    // [99, 7, 77, 77] — one image row, text, two video rows from ONE source.
    const ids = [_]i32{ 99, 7, 77, 77 };
    var h_data: [16]f32 = @splat(0);
    var ve_data: [3 * 4]f32 = undefined;
    for (0..3) |r| for (0..4) |c| {
        ve_data[r * 4 + c] = @floatFromInt(50 + r);
    };
    const ve_shape = [_]c_int{ 1, 3, hidden };
    const ve = mlx.mlx_array_new_data(&ve_data, &ve_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(ve);
    const h_shape = [_]c_int{ 1, 4, hidden };
    const h = mlx.mlx_array_new_data(&h_data, &h_shape, 3, .float32);
    const ids_shape = [_]c_int{ 1, 4 };
    const tid = mlx.mlx_array_new_data(&ids, &ids_shape, 2, .int32);
    defer _ = mlx.mlx_array_free(tid);
    const spliced = try trunk.Trunk.spliceVisionRows(h, tid, ve, img_id, vid_id, 0, s);
    defer _ = mlx.mlx_array_free(spliced);
    var f32arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32arr);
    try mlx.check(mlx.mlx_astype(&f32arr, spliced, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f32arr));
    const ptr = mlx.mlx_array_data_float32(f32arr).?;
    try std.testing.expectEqual(@as(f32, 50), ptr[0]); // image row 0
    try std.testing.expectEqual(@as(f32, 0), ptr[4]); // text untouched
    try std.testing.expectEqual(@as(f32, 51), ptr[8]); // video row 1
    try std.testing.expectEqual(@as(f32, 52), ptr[12]); // video row 2
}

// ── qwen4_exp fixture parity (env-gated: QWEN4_TEST_MODEL + QWEN4_FIXTURE) ──

// Row i of a batched decode is slot i's solo tick, byte for byte: ragged KV past the QSA budget, slots joining
// and leaving, one M-RoPE slot. `QWEN4_ROWS_OLD=1` drives the padded batch instead (the red probe).

test "mlx check fault injection: the ownership shape releases its array on every faulted op" {
    // The machinery behind the fixture-gated sweep below, exercised on a shape
    // that holds nothing but the ownership pattern of `qwen4MtpForward`'s `h`:
    // an array born from an op, guarded by ONE function-scope errdefer,
    // rebound through a BLOCK-scoped slice that frees its predecessor itself,
    // then handed to a further fallible op. Every array here is eval'd, so a
    // leaked handle holds real Metal bytes and the active-memory oracle can
    // see it. The `leaky` arm is the NEGATIVE CONTROL: the same shape minus
    // the one errdefer must trip the oracle, or a green sweep means nothing.
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const allocator = testing.allocator;

    const H = struct {
        fn guarded(st: mlx.mlx_stream, seed: mlx.mlx_array) !mlx.mlx_array {
            var h = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_multiply(&h, seed, seed, st));
            errdefer _ = mlx.mlx_array_free(h);
            try mlx.check(mlx.mlx_array_eval(h));
            {
                var h_last = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(h_last);
                try mlx.check(mlx.mlx_add(&h_last, h, seed, st));
                try mlx.check(mlx.mlx_array_eval(h_last));
                _ = mlx.mlx_array_free(h);
                h = h_last;
            }
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_multiply(&out, h, seed, st));
            try mlx.check(mlx.mlx_array_eval(out));
            _ = mlx.mlx_array_free(h);
            return out;
        }
        /// Same shape, ONE errdefer short. `h` lives in the CALLER's frame, so
        /// the test can free whatever this function drops after measuring it —
        /// an mlx op OVERWRITES its destination handle, so a copy taken before
        /// the op is a stale pointer, not a rescue line.
        fn leaky(st: mlx.mlx_stream, seed: mlx.mlx_array, h: *mlx.mlx_array) !mlx.mlx_array {
            try mlx.check(mlx.mlx_multiply(h, seed, seed, st));
            try mlx.check(mlx.mlx_array_eval(h.*));
            {
                var h_last = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(h_last);
                try mlx.check(mlx.mlx_add(&h_last, h.*, seed, st));
                try mlx.check(mlx.mlx_array_eval(h_last));
                _ = mlx.mlx_array_free(h.*);
                h.* = h_last;
            }
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_multiply(&out, h.*, seed, st));
            try mlx.check(mlx.mlx_array_eval(out));
            _ = mlx.mlx_array_free(h.*);
            h.* = .{ .ctx = null };
            return out;
        }
    };

    const n_elem: usize = 1 << 20; // 4 MB per array: far above measurement noise
    const host = try allocator.alloc(f32, n_elem);
    defer allocator.free(host);
    @memset(host, 1.5);
    const shape = [_]c_int{@intCast(n_elem)};
    const seed = mlx.mlx_array_new_data(host.ptr, &shape, 1, .float32);
    defer _ = mlx.mlx_array_free(seed);
    try mlx.check(mlx.mlx_array_eval(seed));

    // One un-faulted run: warms the allocator and counts the checked ops the
    // shape issues, which is the sweep's upper bound. Its output is freed here.
    const c0 = mlx.op_count.load(.monotonic);
    const warm = try H.guarded(s, seed);
    const n_ops = mlx.op_count.load(.monotonic) - c0;
    _ = mlx.mlx_array_free(warm);
    try testing.expect(n_ops >= 6);

    var fired: usize = 0;
    var k: u64 = 1;
    while (k <= n_ops) : (k += 1) {
        const base = mlxSettledActiveBytes(s);
        mlx.fault.arm(k);
        const r = H.guarded(s, seed);
        const did = mlx.fault.didFire();
        mlx.fault.disarm();
        if (r) |ok| {
            _ = mlx.mlx_array_free(ok);
        } else |err| {
            try testing.expectEqual(error.TensorError, err);
            try testing.expect(did);
            fired += 1;
        }
        // A DOUBLE free would abort this binary here rather than fail an
        // assertion — that abort is the other half of the proof.
        const after = mlxSettledActiveBytes(s);
        if (after != base) std.debug.print("[fault] guarded k={d}: base {d} after {d}\n", .{ k, base, after });
        try testing.expectEqual(base, after);
    }
    try testing.expectEqual(n_ops, fired);

    // Negative control: the same sweep without the errdefer must be CAUGHT.
    var caught: usize = 0;
    k = 1;
    while (k <= n_ops) : (k += 1) {
        var probe = mlx.mlx_array_new();
        const base = mlxSettledActiveBytes(s);
        mlx.fault.arm(k);
        const r = H.leaky(s, seed, &probe);
        mlx.fault.disarm();
        if (r) |ok| {
            _ = mlx.mlx_array_free(ok);
        } else |_| {}
        if (mlxSettledActiveBytes(s) > base + (n_elem * @sizeOf(f32)) / 2) caught += 1;
        if (probe.ctx != null) _ = mlx.mlx_array_free(probe);
        const after_ctl = mlxSettledActiveBytes(s);
        if (after_ctl != base) std.debug.print("[fault] leaky k={d}: base {d} after {d}\n", .{ k, base, after_ctl });
        try testing.expectEqual(base, after_ctl);
    }
    errdefer std.debug.print("[fault] ownership shape: {d} checked ops, {d} faulted cleanly, leak oracle caught {d}\n", .{ n_ops, fired, caught });
    try testing.expect(caught >= 1);
}

// ── The fused QSA pooled-key kernel against the composed chain ──

// Bar: bit-identical at every block count, rope position, table and key range the indexer hands it.

// ── The QSA all-visible identity skip at the engagement boundary ──

// ── Fused QSA block select (sushi_qsa_select) ──

test "trunk_kernels.diagEnvOnCached answers once and latches" {
    var cache: ?bool = null;
    try testing.expectEqual(false, trunk_kernels.diagEnvOnCached(&cache, "SUSHI_NO_SUCH_DIAG_SWITCH_PROBE"));
    try testing.expectEqual(@as(?bool, false), cache);
    cache = true;
    try testing.expectEqual(true, trunk_kernels.diagEnvOnCached(&cache, "SUSHI_NO_SUCH_DIAG_SWITCH_PROBE"));
}

test "sushi coder GPU grouped layer matches the original uniform bank" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var h = try TrellisMoeHarness.init(arena.allocator(), s, 1, 181);
    defer h.deinit();
    h.xfm.config.num_experts = 512;
    h.xfm.config.num_experts_per_tok = 4;
    const original = try h.xfm.moeMLP(h.x, &h.mw);
    defer _ = mlx.mlx_array_free(original);
    var slices: [18]mlx.mlx_array = undefined;
    var built: usize = 0;
    defer for (slices[0..built]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var banks: [2]sushi_trellis.Bank = undefined;
    for (0..2) |group| {
        const bank = &banks[group];
        for ([_]*sushi_trellis.Proj{ &bank.gate, &bank.up, &bank.down }) |proj| {
            for ([_]mlx.mlx_array{ h.mw.switch_gate_w, h.mw.switch_gate_s, h.mw.switch_gate_b }, 0..) |a, part| {
                const sh = mlx.getShape(a);
                var starts: [4]c_int = @splat(0);
                var ends: [4]c_int = @splat(0);
                const strides: [4]c_int = @splat(1);
                @memcpy(ends[0..sh.len], sh);
                starts[0] = @intCast(group * 2);
                ends[0] = starts[0] + 2;
                var slice = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&slice, a, &starts, sh.len, &ends, sh.len, &strides, sh.len, s));
                slices[built] = slice;
                built += 1;
                switch (part) {
                    0 => proj.trellis = slice,
                    1 => proj.suh = slice,
                    else => proj.svh = slice,
                }
            }
        }
    }
    h.mw.trellis_ragged = try sushi_trellis.Ragged.init(s, &banks);
    defer h.mw.trellis_ragged.?.deinit();
    const grouped = try h.xfm.moeMLP(h.x, &h.mw);
    defer _ = mlx.mlx_array_free(grouped);
    // Both groups carry the uniform bank's rate, so the grouped layer is the uniform one to the byte.
    var a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a);
    var b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.mlx_astype(&a, original, .float32, s));
    try mlx.check(mlx.mlx_astype(&b, grouped, .float32, s));
    try mlx.check(mlx.mlx_array_eval(a));
    try mlx.check(mlx.mlx_array_eval(b));
    try t.expectEqualSlices(f32, mlx.mlx_array_data_float32(a).?[0..128], mlx.mlx_array_data_float32(b).?[0..128]);
}

test "shared expert gate tail admits the joined verifier envelope only" {
    try testing.expect(trunk_kernels.sharedGateRowsEligibleFor(&.{ 2, 2, 2, 2 }, 32));
    try testing.expect(trunk_kernels.sharedGateRowsEligibleFor(&.{ 5, 5, 5, 5 }, 32));
    try testing.expect(trunk_kernels.sharedGateRowsEligibleFor(&.{ 2, 3 }, 32));
    try testing.expect(trunk_kernels.sharedGateRowsEligibleFor(&.{ 4, 4, 4, 4, 4, 4, 4, 4 }, 32));
    try testing.expect(trunk_kernels.sharedGateRowsEligibleFor(&@as([32]c_int, @splat(1)), 32));
    try testing.expect(!trunk_kernels.sharedGateRowsEligibleFor(&.{ 7, 7, 7, 7, 7 }, 32));
    try testing.expect(!trunk_kernels.sharedGateRowsEligibleFor(&@as([33]c_int, @splat(1)), 32));
    try testing.expect(!trunk_kernels.sharedGateRowsEligibleFor(&.{1}, 32));

    // Cooler ceiling: 64 total rows and widths 1..9.
    for (33..65) |rows| {
        const ones: [64]c_int = @splat(1);
        try testing.expect(trunk_kernels.sharedGateRowsEligibleFor(ones[0..rows], 64));
        try testing.expect(!trunk_kernels.sharedGateRowsEligibleFor(ones[0..rows], 32));
    }
    const ones_65: [65]c_int = @splat(1);
    try testing.expect(!trunk_kernels.sharedGateRowsEligibleFor(&ones_65, 64));
    try testing.expect(!trunk_kernels.sharedGateRowsEligibleFor(&.{1}, 64));
    try testing.expect(!trunk_kernels.sharedGateRowsEligibleFor(&.{}, 64));
    try testing.expect(!trunk_kernels.sharedGateRowsEligibleFor(&.{ 1, 1 }, 0));
    try testing.expect(!trunk_kernels.sharedGateRowsEligibleFor(&.{ 1, 1 }, -1));
    for (1..10) |width| try testing.expect(trunk_kernels.sharedGateRowsEligibleFor(&.{ 1, @intCast(width) }, 64));
    try testing.expect(trunk_kernels.sharedGateRowsEligibleFor(&@as([8]c_int, @splat(5)), 64));
    try testing.expect(trunk_kernels.sharedGateRowsEligibleFor(&@as([8]c_int, @splat(8)), 64));
    try testing.expect(trunk_kernels.sharedGateRowsEligibleFor(&@as([7]c_int, @splat(9)), 64));
    try testing.expect(trunk_kernels.sharedGateRowsEligibleFor(&@as([4]c_int, @splat(8)), 32));
    try testing.expect(!trunk_kernels.sharedGateRowsEligibleFor(&.{ 9, 8, 8, 8, 8, 8, 8, 8 }, 64));
    try testing.expect(!trunk_kernels.sharedGateRowsEligibleFor(&.{ 10, 1 }, 64));
    try testing.expect(!trunk_kernels.sharedGateRowsEligibleFor(&.{ 0, 1 }, 64));
}

test "Cooler joined router (dense & affine8) and shared gate tail match serial bit-exact through 64 rows with zero late pipelines" {
    const trunk_moe = @import("trunk_moe.zig");
    const mtp_dense_rows = @import("mtp_dense_rows.zig");
    const mtp_qmv = @import("mtp_qmv.zig");
    const Linear = @import("linear.zig").Linear;
    const Trunk = trunk.Trunk;
    const MoeMlpWeights = trunk.MoeMlpWeights;
    try mlx.requireGpu();

    const k: c_int = 256;
    const n_exp: c_int = 64;
    const gs: c_int = 64;
    var rng = std.Random.DefaultPrng.init(0xB464);

    // Cooler stream widens joined dense/affine8 routers & shared gate to 64 rows (widths 1..9), 0 late pipelines after seal, and declines 65.
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was);
    const was_sealed = mlx.engine.sealed();
    mlx.engine.seal(false);
    defer mlx.engine.seal(was_sealed);

    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    var cache = try trunk.KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var t = std.mem.zeroInit(Trunk, .{ .s = es, .allocator = testing.allocator, .cache = cache });
    const raw = try test_support.attn256RandBf16Scaled(rng.random(), &.{ n_exp, k }, 0.1, es);
    defer _ = mlx.mlx_array_free(raw);
    const gate = try test_support.attn256RandBf16Scaled(rng.random(), &.{ 1, k }, 0.1, es);
    defer _ = mlx.mlx_array_free(gate);
    var router_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(router_w);
    var gate_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_w);
    try mlx.check(mlx.mlx_transpose_axes(&router_w, raw, &.{ 1, 0 }, 2, es));
    try mlx.check(mlx.mlx_transpose_axes(&gate_w, gate, &.{ 1, 0 }, 2, es));
    try mlx.check(mlx.mlx_array_eval(router_w));
    try mlx.check(mlx.mlx_array_eval(gate_w));
    var wh: [n_exp * k / 4]u32 = undefined;
    for (&wh) |*v| v.* = rng.random().int(u32);
    const sh: [n_exp * k / gs]u16 = @splat(0x3b80);
    const bh: [n_exp * k / gs]u16 = @splat(0xbf00);
    const aw = try mlx.newData(&wh, &.{ n_exp, k / 4 }, .uint32);
    defer _ = mlx.mlx_array_free(aw);
    const asc = try mlx.newData(&sh, &.{ n_exp, k / gs }, .bfloat16);
    defer _ = mlx.mlx_array_free(asc);
    const abi = try mlx.newData(&bh, &.{ n_exp, k / gs }, .bfloat16);
    defer _ = mlx.mlx_array_free(abi);

    const mw_dense = std.mem.zeroInit(MoeMlpWeights, .{
        .router = Linear{ .dense = router_w },
        .shared_expert_gate = Linear{ .dense = gate_w },
    });
    var aff_solved_e: @import("linear.zig").Affine.Solved = .{ .bits = 8, .group = gs, .mode = .affine };
    const mw_aff = std.mem.zeroInit(MoeMlpWeights, .{
        .router = Linear{ .affine = .{ .w = aw, .s = asc, .b = abi, .solved = &aff_solved_e } },
        .shared_expert_gate = Linear{ .dense = gate_w },
    });

    const calls_saved = trunk.mtp_verify_shared_gate_rows_calls;
    defer trunk.mtp_verify_shared_gate_rows_calls = calls_saved;

    // Warm once at 4 rows before sealing so affine8 sibling M=2..64 PSOs and dense/gate PSOs compile pre-seal.
    {
        const x4 = try test_support.attn256RandBf16Scaled(rng.random(), &.{ 1, 4, k }, 1, es);
        defer _ = mlx.mlx_array_free(x4);
        const wr1 = (try trunk_moe.moeJoinedRouter(&t, x4, 4, &mw_dense)) orelse return error.WarmRouterDeclined;
        defer _ = mlx.mlx_array_free(wr1);
        const wr2 = (try trunk_moe.moeJoinedRouter(&t, x4, 4, &mw_aff)) orelse return error.WarmAffRouterDeclined;
        defer _ = mlx.mlx_array_free(wr2);
        const ws: [2]mlx.mlx_array = .{ x4, x4 };
        const ww: [2]c_int = .{ 2, 2 };
        const wg = (try trunk_moe.moeAddSharedGateRows(&t, x4, x4, &ws, x4, &ww, &mw_dense)) orelse return error.WarmGateDeclined;
        defer _ = mlx.mlx_array_free(wg);
        try mlx.check(mlx.mlx_array_eval(wr1));
        try mlx.check(mlx.mlx_array_eval(wr2));
        try mlx.check(mlx.mlx_array_eval(wg));
    }

    mlx.engine.seal(true);
    const late_before = mlx.engine.latePipelines();

    // Cases cover 40 rows (8x5), 63 rows (7x9, pinning width=9), and 64 rows (8x8).
    const cases = [_]struct { n_slots: usize, width: c_int }{
        .{ .n_slots = 8, .width = 5 },
        .{ .n_slots = 7, .width = 9 },
        .{ .n_slots = 8, .width = 8 },
    };
    for (cases) |c| {
        const rows: c_int = @as(c_int, @intCast(c.n_slots)) * c.width;
        const x = try test_support.attn256RandBf16Scaled(rng.random(), &.{ 1, rows, k }, 1, es);
        defer _ = mlx.mlx_array_free(x);
        var slots: [8]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (slots[0..c.n_slots]) |slot| {
            if (slot.ctx != null) _ = mlx.mlx_array_free(slot);
        };
        var widths: [8]c_int = @splat(c.width);
        for (slots[0..c.n_slots], 0..) |*slot, i| {
            const start = @as(c_int, @intCast(i)) * c.width;
            slot.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(slot, x, &.{ 0, start, 0 }, 3, &.{ 1, start + c.width, k }, 3, &.{ 1, 1, 1 }, 3, es));
        }

        const dr0_b = mtp_dense_rows.callsPtr().*[0];
        const router_d = (try trunk_moe.moeJoinedRouter(&t, x, @intCast(rows), &mw_dense)) orelse return error.JoinedRouterDeclined;
        defer _ = mlx.mlx_array_free(router_d);
        try testing.expect(mtp_dense_rows.callsPtr().*[0] > dr0_b);

        const qmv_b = mtp_qmv.rowsArmCallsPtr().*[0];
        const router_a = (try trunk_moe.moeJoinedRouter(&t, x, @intCast(rows), &mw_aff)) orelse return error.JoinedAffRouterDeclined;
        defer _ = mlx.mlx_array_free(router_a);
        try testing.expect(mtp_qmv.rowsArmCallsPtr().*[0] > qmv_b);

        const dr1_b = mtp_dense_rows.callsPtr().*[1];
        const sg_b = trunk.mtp_verify_shared_gate_rows_calls;
        const tail = (try trunk_moe.moeAddSharedGateRows(&t, x, x, slots[0..c.n_slots], x, widths[0..c.n_slots], &mw_dense)) orelse return error.JoinedGateDeclined;
        defer _ = mlx.mlx_array_free(tail);
        try testing.expect(mtp_dense_rows.callsPtr().*[1] > dr1_b);
        try testing.expect(trunk.mtp_verify_shared_gate_rows_calls > sg_b);

        try mlx.check(mlx.mlx_array_eval(router_d));
        try mlx.check(mlx.mlx_array_eval(router_a));
        try mlx.check(mlx.mlx_array_eval(tail));
        try testing.expectEqual(late_before, mlx.engine.latePipelines());

        // Compare bit-exact against solo per-slot execution.
        mlx.engine.seal(false);
        defer mlx.engine.seal(true);
        for (slots[0..c.n_slots], 0..) |slot, i| {
            const solo_rd = try trunk_moe.moeRouterLogits(&t, slot, &mw_dense);
            defer _ = mlx.mlx_array_free(solo_rd);
            const solo_ra = try trunk_moe.moeRouterLogits(&t, slot, &mw_aff);
            defer _ = mlx.mlx_array_free(solo_ra);
            const solo_g = try trunk_moe.moeAddSharedDown(&t, slot, slot, slot, &mw_dense, null);
            defer _ = mlx.mlx_array_free(solo_g);
            try mlx.check(mlx.mlx_array_eval(solo_rd));
            try mlx.check(mlx.mlx_array_eval(solo_ra));
            try mlx.check(mlx.mlx_array_eval(solo_g));
            const r_cnt: usize = @intCast(c.width * n_exp);
            try testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(solo_rd).?[0..r_cnt], mlx.mlx_array_data_bfloat16(router_d).?[i * r_cnt ..][0..r_cnt]);
            try testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(solo_ra).?[0..r_cnt], mlx.mlx_array_data_bfloat16(router_a).?[i * r_cnt ..][0..r_cnt]);
            const g_cnt: usize = @intCast(c.width * k);
            try testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(solo_g).?[0..g_cnt], mlx.mlx_array_data_bfloat16(tail).?[i * g_cnt ..][0..g_cnt]);
        }
    }

    // 65 rows declines on Cooler for dense router, affine8 router, and shared gate.
    mlx.engine.seal(false);
    const x65 = try test_support.attn256RandBf16Scaled(rng.random(), &.{ 1, 65, k }, 1, es);
    defer _ = mlx.mlx_array_free(x65);
    try testing.expect((try trunk_moe.moeJoinedRouter(&t, x65, 65, &mw_dense)) == null);
    try testing.expect((try trunk_moe.moeJoinedRouter(&t, x65, 65, &mw_aff)) == null);
    var s65: [65]mlx.mlx_array = @splat(x65);
    const w65: [65]c_int = @splat(1);
    try testing.expect((try trunk_moe.moeAddSharedGateRows(&t, x65, x65, &s65, x65, &w65, &mw_dense)) == null);
}

test "trunk_kernels.computeYarnFreqs matches HF _compute_yarn_parameters (full-attn rope)" {
    // Golden values from the reference YaRN math and the pure-Python
    // cross-check: head_dim 128, partial 0.5 → dim 64 →
    // 32 freqs; base 5e5, factor 32, beta_fast 32, beta_slow 1, orig_max 8192.
    // low/high correction dims truncate to 9/18.
    var freqs: [32]f64 = undefined;
    trunk_kernels.computeYarnFreqs(&freqs, 128, 0.5, 500000.0, 32.0, 32.0, 1.0, 8192, true);
    // Spot-check the denominator array mlx_fast_rope consumes (angle = pos/freqs).
    const golden = [_]struct { idx: usize, val: f64 }{
        .{ .idx = 0, .val = 1.000000000e+00 },
        .{ .idx = 1, .val = 1.506929076e+00 },
        .{ .idx = 2, .val = 2.270835240e+00 },
        .{ .idx = 7, .val = 1.764613870e+01 },
        .{ .idx = 15, .val = 1.324904288e+03 },
        .{ .idx = 16, .val = 2.868264127e+03 },
        .{ .idx = 23, .val = 3.992865387e+05 },
        .{ .idx = 31, .val = 1.061761980e+07 },
    };
    for (golden) |g| {
        try testing.expectApproxEqRel(g.val, freqs[g.idx], 1e-7);
    }
    // Below the low correction dim (9): pure extrapolation → freqs = base^(2i/64).
    try testing.expectApproxEqRel(std.math.pow(f64, 500000.0, 0.0), freqs[0], 1e-9);
    // Above the high correction dim (18): pure interpolation → freqs = factor·base^(2i/64).
    try testing.expectApproxEqRel(32.0 * std.math.pow(f64, 500000.0, @as(f64, 2 * 31) / 64.0), freqs[31], 1e-6);
}

test "Trunk.initTrunk drops transformed offset norm and cleans up cleanly on mid-init error" {
    const t = std.testing;
    const alloc = t.allocator;
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);

    const putOnes = struct {
        fn f(weights: *model_weights.Weights, name: []const u8, shape: []const c_int, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !void {
            var arr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(arr);
            try mlx.check(mlx.mlx_ones(&arr, shape.ptr, @intCast(shape.len), dt, st));
            try mlx.check(mlx.mlx_array_eval(arr));
            const key = try weights.allocator.dupe(u8, name);
            errdefer weights.allocator.free(key);
            try weights.map.put(key, arr);
        }
    }.f;

    var weights = model_weights.Weights.init(alloc);
    defer weights.deinit();
    try putOnes(&weights, "model.embed_tokens.weight", &.{ 8, 16 }, .bfloat16, s);
    try putOnes(&weights, "model.norm.weight", &.{16}, .bfloat16, s);
    try putOnes(&weights, "model.lm_head.weight", &.{ 8, 16 }, .bfloat16, s);

    // Layer 0 weights are intentionally omitted so initTrunk fails after transforming
    // and dropping `model.norm.weight`. errdefer must free the owned `final_norm`,
    // weights.deinit() must not double-free, and aliased weights stay intact.
    const cfg = ModelConfig{
        .model_type = "synthetic",
        .weight_prefix = "model",
        .expert_layout = .mxfp4_individual,
        .num_hidden_layers = 1,
        .hidden_size = 16,
        .vocab_size = 8,
        .quant_bits = 0,
        .has_final_norm = true,
        .norm_has_offset = true,
    };
    try expectError(error.MissingWeight, trunk.Trunk.initTrunk(t.io, alloc, cfg, &weights, s));
    try t.expect(weights.get("model.norm.weight") == null);
    try t.expect(weights.get("model.embed_tokens.weight") != null);
    try t.expect(weights.get("model.lm_head.weight") != null);
    try t.expectEqual(@as(u32, 2), weights.count());
}

test "trunk_ops: maskScalars never captures arena stores into TrunkConsts under planActive" {
    try mlx.requireGpu();
    const core = @import("tensor/core.zig");
    const t = std.testing;
    const was = mlx.engine.enabled;
    mlx.engine.enable();
    defer test_support.restoreEngine(was);
    const s = mlx.engine.stream();
    const off_scope = mlx.engine.makers(false);
    defer off_scope.end();

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    var xfm = test_support.testTrunk("qwen4_exp");
    xfm.s = s;
    xfm.allocator = t.allocator;
    xfm.cells = try trunk.TrunkCells.create(t.allocator);
    defer xfm.cells.destroy(t.allocator);
    {
        const w = core.widePhase();
        defer w.end();
        const sc = mlx.engine.enter(s);
        defer sc.end();
        xfm.scalars = try trunk.ScalarConsts.make(s, 1e-6);
    }
    defer xfm.scalars.free();

    {
        try core.beginNarrow();
        errdefer core.abortNarrow();
        {
            const mask = try xfm.buildBatchedDecodeMask(&.{ 3, 2 }, 6, 1);
            defer _ = mlx.mlx_array_free(mask);
            try t.expect(mlx.engine.isOurs(mask));
            try t.expect(xfm.cells.consts.?.mask_zero == null);
            try t.expect(xfm.cells.consts.?.mask_neg_inf == null);
        }
        try core.endNarrow();
    }
}

test "prefillEvalCadence: small transients keep the coarse cadence" {
    const t = std.testing;
    const attn_kernels = @import("attn_kernels.zig");
    attn_kernels.shared().fused256_override = false;
    defer attn_kernels.shared().fused256_override = null;
    try t.expectEqual(@as(u32, 4), trunk.Trunk.prefillEvalCadence(4, 256, 16, 8, 2048, 2048, false));
    try t.expectEqual(@as(u32, 4), trunk.Trunk.prefillEvalCadence(4, 256, 16, 8, 5140, 5140, false));
    try t.expectEqual(@as(u32, 48), trunk.Trunk.prefillEvalCadence(48, 128, 8, 8, 8192, 500_000, false));
}

test "prefillEvalCadence: fused hd-256 kernel drops the score term" {
    const t = std.testing;
    const attn_kernels = @import("attn_kernels.zig");
    attn_kernels.shared().fused256_override = true;
    defer attn_kernels.shared().fused256_override = null;
    try t.expectEqual(@as(u32, 4), trunk.Trunk.prefillEvalCadence(4, 256, 16, 8, 8192, 102_448, false));
    try t.expectEqual(@as(u32, 1), trunk.Trunk.prefillEvalCadence(4, 256, 16, 8, 8192, 400_000, true));
}

test "prefillEvalCadence: big unfused score tensor forces eval-per-layer" {
    const t = std.testing;
    const attn_kernels = @import("attn_kernels.zig");
    attn_kernels.shared().fused256_override = false;
    defer attn_kernels.shared().fused256_override = null;
    try t.expectEqual(@as(u32, 1), trunk.Trunk.prefillEvalCadence(4, 256, 16, 8, 8192, 16384, false));
    try t.expectEqual(@as(u32, 4), trunk.Trunk.prefillEvalCadence(4, 256, 16, 8, 8192, 8192, false));
    try t.expectEqual(@as(u32, 1), trunk.Trunk.prefillEvalCadence(4, 256, 16, 8, 1024, 102_448, false));
}

test "verify_moe: moeSharedDown .qmatmul reuses INT8 NAX across shared gate/up/down at M=256" {
    try mlx.requireGpu();
    const nax_gate = @import("nax_gate.zig");
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const Linear = @import("linear.zig").Linear;
    const trunk_ops = @import("trunk_ops.zig");
    const affine_int8_nax = @import("affine_int8_nax.zig");
    const th = @import("tensor_helpers_test.zig");
    var prng = std.Random.DefaultPrng.init(0x5A12);
    const rnd = prng.random();

    const M: c_int = @intCast(affine_int8_nax.MIN_M);
    const hidden: c_int = 512;
    const inter: c_int = 512;

    const x = try th.attn256RandBf16Scaled(rnd, &.{ 1, M, hidden }, 1.0, s);
    defer _ = mlx.mlx_array_free(x);

    const g_dense = try th.attn256RandBf16Scaled(rnd, &.{ inter, hidden }, 1.0, s);
    defer _ = mlx.mlx_array_free(g_dense);
    const u_dense = try th.attn256RandBf16Scaled(rnd, &.{ inter, hidden }, 1.0, s);
    defer _ = mlx.mlx_array_free(u_dense);
    const d_dense = try th.attn256RandBf16Scaled(rnd, &.{ hidden, inter }, 1.0, s);
    defer _ = mlx.mlx_array_free(d_dense);

    var tg = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(tg);
    var tu = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(tu);
    var td = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(td);
    try mlx.check(mlx.mlx_quantize(&tg, g_dense, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
    try mlx.check(mlx.mlx_quantize(&tu, u_dense, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, s));
    try mlx.check(mlx.mlx_quantize(&td, d_dense, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(6), "affine", .{}, s));

    var gw: [3]mlx.mlx_array = undefined;
    var uw: [3]mlx.mlx_array = undefined;
    var dw: [3]mlx.mlx_array = undefined;
    for (0..3) |i| {
        gw[i] = mlx.mlx_array_new();
        uw[i] = mlx.mlx_array_new();
        dw[i] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&gw[i], tg, i));
        try mlx.check(mlx.mlx_vector_array_get(&uw[i], tu, i));
        try mlx.check(mlx.mlx_vector_array_get(&dw[i], td, i));
    }
    defer for (0..3) |i| {
        _ = mlx.mlx_array_free(gw[i]);
        _ = mlx.mlx_array_free(uw[i]);
        _ = mlx.mlx_array_free(dw[i]);
    };

    var xfm: trunk.Trunk = undefined;
    xfm.s = s;
    xfm.config = .{
        .quant_bits = 4,
        .quant_group_size = 64,
        .quant_mode = .affine,
        .hidden_act = .silu,
    };
    xfm.scalars = .{};
    xfm.cells = .{};
    xfm.spec = .{};
    xfm.spec_capture_ssm = false;

    const mw = std.mem.zeroInit(trunk.MoeMlpWeights, .{
        .shared_gate = try Linear.bind(&xfm.config, gw[0], gw[1], gw[2]),
        .shared_up = try Linear.bind(&xfm.config, uw[0], uw[1], uw[2]),
        .shared_down = try Linear.bind(&xfm.config, dw[0], dw[1], dw[2]),
    });

    const before_shared = affine_int8_nax.shared().engaged;
    const before_shared_q = affine_int8_nax.shared().quant_calls;
    const before_shared_sw = affine_int8_nax.shared().fused_swiglu_quant_calls;
    const got = (try xfm.moeSharedDown(.qmatmul, x, &mw, &.{})).?;
    defer _ = mlx.mlx_array_free(got);
    try testing.expectEqual(before_shared + 3, affine_int8_nax.shared().engaged);
    try testing.expectEqual(before_shared_q + 1, affine_int8_nax.shared().quant_calls);
    try testing.expectEqual(before_shared_sw + 1, affine_int8_nax.shared().fused_swiglu_quant_calls);

    const before_ref = affine_int8_nax.shared().engaged;
    const before_ref_q = affine_int8_nax.shared().quant_calls;
    const ref_gate = try xfm.qmatmul(x, &mw.shared_gate);
    defer _ = mlx.mlx_array_free(ref_gate);
    const ref_up = try xfm.qmatmul(x, &mw.shared_up);
    defer _ = mlx.mlx_array_free(ref_up);
    try testing.expect(!(try th.qsaArraysAllEqual(ref_gate, ref_up, s)));
    const ref_act = try trunk_ops.computeGeglu(&xfm, ref_gate, ref_up);
    defer _ = mlx.mlx_array_free(ref_act);
    const want = try xfm.qmatmul(ref_act, &mw.shared_down);
    defer _ = mlx.mlx_array_free(want);
    try testing.expectEqual(before_ref + 3, affine_int8_nax.shared().engaged);
    try testing.expectEqual(before_ref_q + 3, affine_int8_nax.shared().quant_calls);

    try testing.expect(try th.qsaArraysAllEqual(got, want, s));
}

test "initHost names its arch from birth without GPU scalar allocations or cells" {
    try mlx.requireGpu();
    const arch_meta = @import("arch/meta.zig");
    const arch_handle = @import("arch/handle.zig");
    const tag = arch_meta.ofModelType("deepseek_v41") orelse return error.SkipZigTest;
    var shell = try trunk.Trunk.initHost(std.testing.allocator, .{ .model_type = "deepseek_v41" }, mlx.gpuStream());
    defer shell.deinit();
    try std.testing.expectEqual(tag, arch_handle.handleOf(&shell).tag);
    try std.testing.expect(shell.scalars.one.ctx == null);
    try std.testing.expect(shell.scalars.rms_eps_arr.ctx == null);
    try std.testing.expect(shell.cells.bits_cache == null);
    try std.testing.expect(shell.cells.consts == null);
}

fn imxQuantBank(s: mlx.mlx_stream, alloc: std.mem.Allocator, rnd: std.Random, e: c_int, out_dim: c_int, in_dim: c_int, owned: *std.ArrayList(mlx.mlx_array)) ![3]mlx.mlx_array {
    const buf = try alloc.alloc(f32, @intCast(e * out_dim * in_dim));
    defer alloc.free(buf);
    for (buf) |*v| v.* = (rnd.float(f32) - 0.5) * 0.4;
    const a32 = try mlx.newData(buf.ptr, &[_]c_int{ e, out_dim, in_dim }, .float32);
    defer _ = mlx.mlx_array_free(a32);
    var bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bf);
    try mlx.check(mlx.mlx_astype(&bf, a32, .bfloat16, s));
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(&triple, bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
    var out: [3]mlx.mlx_array = undefined;
    for (&out, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, triple, i));
        try owned.append(alloc, a.*);
    }
    return out;
}

test "imatrix capture on the streamed QUANTIZED MoE path keys the routing's global ids" {
    const alloc = std.testing.allocator;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const seFillBf16 = @import("trunk_helpers_test.zig").seFillBf16;
    const hidden: c_int = 128;
    const inter: c_int = 64;
    const u: c_int = 4;
    const experts: c_int = 8;
    const topk: c_int = 2;
    var prng = std.Random.DefaultPrng.init(0x515A);
    const rnd = prng.random();

    var owned: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (owned.items) |a| _ = mlx.mlx_array_free(a);
        owned.deinit(alloc);
    }
    const gate = try imxQuantBank(s, alloc, rnd, u, inter, hidden, &owned);
    const up = try imxQuantBank(s, alloc, rnd, u, inter, hidden, &owned);
    const down = try imxQuantBank(s, alloc, rnd, u, inter, hidden, &owned);
    const none = mlx.mlx_array{ .ctx = null };
    const one = mlx.mlx_array_new_float(1.0);
    try owned.append(alloc, one);
    const mw = trunk.MoeMlpWeights{
        .switch_gate_w = gate[0],
        .switch_gate_s = gate[1],
        .switch_gate_b = gate[2],
        .switch_up_w = up[0],
        .switch_up_s = up[1],
        .switch_up_b = up[2],
        .switch_down_w = down[0],
        .switch_down_s = down[1],
        .switch_down_b = down[2],
        .shared_gate_w = none,
        .shared_gate_s = none,
        .shared_gate_b = none,
        .shared_up_w = none,
        .shared_up_s = none,
        .shared_up_b = none,
        .shared_down_w = none,
        .shared_down_s = none,
        .shared_down_b = none,
    };

    const col = try imatrix_capture.Collector.init(alloc, s, "/dev/null", 2, experts, .{ .layer_prefix = "model.layers." });
    defer col.deinit();
    var xfm: trunk.Trunk = undefined;
    xfm.s = s;
    xfm.config = .{
        .model_type = "synthetic_moe",
        .num_experts = @intCast(experts),
        .num_experts_per_tok = @intCast(topk),
        .hidden_size = hidden,
        .moe_intermediate_size = inter,
        .quant_bits = 4,
        .quant_group_size = 64,
        .quant_mode = .affine,
        .hidden_act = .silu,
    };
    xfm.scalars = .{ .one = one };
    xfm.cells = .{};
    xfm.arch_state = .{};
    xfm.spec = .{};
    xfm.imatrix = col;

    for ([_]c_int{ 2, 1 }) |rows| {
        const layer: u16 = if (rows == 2) 1 else 0;
        const x_host = try alloc.alloc(u16, @intCast(rows * hidden));
        defer alloc.free(x_host);
        seFillBf16(rnd, x_host);
        if (rows == 2) @memset(x_host[0..@intCast(hidden)], 0);
        const x = mlx.mlx_array_new_data(x_host.ptr, &[_]c_int{ 1, rows, hidden }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(x);
        const slots_host = try alloc.alloc(i32, @intCast(rows * topk));
        defer alloc.free(slots_host);
        const globals_host = try alloc.alloc(i32, slots_host.len);
        defer alloc.free(globals_host);
        for (slots_host, 0..) |*slot, i| {
            slot.* = @intCast(u - 1 - @as(i32, @intCast(i)));
            globals_host[i] = slot.* + u;
        }
        const slab_inds = mlx.mlx_array_new_data(slots_host.ptr, &[_]c_int{ 1, rows, topk }, 3, .int32);
        defer _ = mlx.mlx_array_free(slab_inds);
        const globals = mlx.mlx_array_new_data(globals_host.ptr, &[_]c_int{ rows, topk }, 2, .int32);
        defer _ = mlx.mlx_array_free(globals);
        const w_host = try alloc.alloc(u16, @intCast(rows * topk));
        defer alloc.free(w_host);
        seFillBf16(rnd, w_host);
        const scores = mlx.mlx_array_new_data(w_host.ptr, &[_]c_int{ 1, rows, topk }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(scores);

        const out = try xfm.moeMLP2WithRouter(x, x, &mw, null, false, null, .{
            .inds = slab_inds,
            .norm_scores = scores,
            .imatrix = .{ .collector = col, .layer = layer, .global_ids = globals },
        });
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));

        const slot = &col.layers[layer];
        try std.testing.expectEqual(@as(u64, @intCast(rows)), slot.tokens);
        try std.testing.expect(slot.gu.ctx != null and slot.down.ctx != null and slot.rows.ctx != null);
        try std.testing.expectEqualSlices(c_int, &[_]c_int{ experts, hidden }, mlx.getShape(slot.gu));
        try std.testing.expectEqualSlices(c_int, &[_]c_int{ experts, inter }, mlx.getShape(slot.down));
        try mlx.check(mlx.mlx_array_eval(slot.rows));
        try mlx.check(mlx.mlx_array_eval(slot.gu));
        try mlx.check(mlx.mlx_array_eval(slot.down));
        const routed = mlx.mlx_array_data_float32(slot.rows).?;
        const gu_acc = mlx.mlx_array_data_float32(slot.gu).?;
        const dn_acc = mlx.mlx_array_data_float32(slot.down).?;
        for (0..@intCast(u)) |e| try std.testing.expectEqual(@as(f32, 0), routed[e]);
        for (0..@intCast(u * hidden)) |i| try std.testing.expectEqual(@as(f32, 0), gu_acc[i]);
        for (0..@intCast(u * inter)) |i| try std.testing.expectEqual(@as(f32, 0), dn_acc[i]);
        var high: f32 = 0;
        for (@intCast(u)..@intCast(experts)) |e| high += routed[e];
        try std.testing.expectEqual(@as(f32, @floatFromInt(rows * topk)), high);
        for (@intCast(u)..@intCast(experts)) |e| {
            if (routed[e] == 0) continue;
            var mass: f32 = 0;
            for (0..@intCast(inter)) |c| mass += dn_acc[e * @as(usize, @intCast(inter)) + c];
            const zero_row = rows == 2 and e >= @as(usize, @intCast(experts - topk));
            if (zero_row) try std.testing.expectEqual(@as(f32, 0), mass) else try std.testing.expect(mass > 0);
        }
    }
}

test "exl3 shared add releases routed output study3" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const layer_weights = @import("layer_weights.zig");
    const th = @import("tensor_helpers_test.zig");
    var xfm: trunk.Trunk = undefined;
    xfm.config = .{};
    xfm.arch_state = .{};
    xfm.cells = .{};
    xfm.spec = .{};
    xfm.spec_capture_ssm = false;
    xfm.expert_stream = null;
    xfm.imatrix = null;
    xfm.allocator = std.testing.allocator;
    xfm.s = s;
    xfm.config.expert_layout = .trellis_k4;
    xfm.config.hidden_act = .silu;
    xfm.config.quant_bits = 4;
    xfm.config.quant_group_size = 64;
    xfm.config.moe_intermediate_size = 128;
    var rng = std.Random.DefaultPrng.init(1103);
    const x = try th.attn256RandBf16(rng.random(), &.{ 1, 64, 128 }, s);
    defer _ = mlx.mlx_array_free(x);
    const shared = try th.attn256RandBf16(rng.random(), &.{ 128, 128 }, s);
    defer _ = mlx.mlx_array_free(shared);
    const gate = try th.attn256RandBf16(rng.random(), &.{ 128, 1 }, s);
    defer _ = mlx.mlx_array_free(gate);
    const trh: [8 * 8 * 64]u16 = @splat(1234);
    const tr = mlx.mlx_array_new_data(&trh, &.{ 1, 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr);
    const sh: [128]u16 = @splat(0x3c00);
    const scale = mlx.mlx_array_new_data(&sh, &.{ 1, 128 }, 2, .float16);
    defer _ = mlx.mlx_array_free(scale);
    const ih: [64]u32 = @splat(0);
    const inds = mlx.mlx_array_new_data(&ih, &.{ 1, 64, 1 }, 3, .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const sc: [64]u16 = @splat(0x3f80);
    const scores = mlx.mlx_array_new_data(&sc, &.{ 1, 64, 1 }, 3, .bfloat16);
    defer _ = mlx.mlx_array_free(scores);
    var mw = std.mem.zeroInit(trunk.MoeMlpWeights, .{});
    mw.switch_gate_w = tr;
    mw.switch_up_w = tr;
    mw.switch_down_w = tr;
    mw.switch_gate_s = scale;
    mw.switch_up_s = scale;
    mw.switch_down_s = scale;
    mw.switch_gate_b = scale;
    mw.switch_up_b = scale;
    mw.switch_down_b = scale;
    mw.shared_gate_w = shared;
    mw.shared_up_w = shared;
    mw.shared_down_w = shared;
    mw.shared_expert_gate = .{ .dense = gate };
    try layer_weights.bindLinears(&mw, &xfm.config);
    var before: usize = 0;
    var after: usize = 0;
    for (0..5) |rep| {
        const out = try xfm.moeMLP2WithRouter(x, x, &mw, null, false, null, .{ .inds = inds, .norm_scores = scores });
        try mlx.check(mlx.mlx_array_eval(out));
        _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_synchronize(s));
        _ = mlx.mlx_clear_cache();
        if (rep == 0) try mlx.check(mlx.mlx_get_active_memory(&before));
    }
    try mlx.check(mlx.mlx_get_active_memory(&after));
    if (after > before + 4096) {
        std.debug.print("[study3 ownership] before={d} after={d} retained={d}\n", .{ before, after, after -| before });
        return error.TestUnexpectedResult;
    }
}

fn quantizedExperts(s: mlx.mlx_stream, rnd: std.Random, experts: c_int, out_dim: c_int, in_dim: c_int, bits: u32, group: u32) ![3]mlx.mlx_array {
    const dense = try @import("tensor_helpers_test.zig").attn256RandBf16(rnd, &.{ experts, out_dim, in_dim }, s);
    defer _ = mlx.mlx_array_free(dense);
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_quantize(&parts, dense, .{ .value = @intCast(group), .has_value = true }, .{ .value = @intCast(bits), .has_value = true }, "affine", .{ .ctx = null }, s));
    var out: [3]mlx.mlx_array = undefined;
    for (&out, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, parts, i));
        try mlx.check(mlx.mlx_array_eval(a.*));
    }
    return out;
}

fn routedParamsCase(bits: u32, group: u32, rows: c_int) !void {
    const s = mlx.gpuStream();
    const layer_weights = @import("layer_weights.zig");
    const hidden: c_int = 256;
    const inter: c_int = 128;
    const experts: c_int = 4;
    var rng = std.Random.DefaultPrng.init(0x5017 + bits * 31 + @as(u64, @intCast(rows)));
    const rnd = rng.random();
    var xfm: trunk.Trunk = undefined;
    xfm.config = .{ .hidden_size = hidden, .moe_intermediate_size = inter, .quant_bits = 4, .quant_group_size = 64, .hidden_act = .silu, .num_experts = experts, .num_experts_per_tok = 2 };
    xfm.arch_state = .{};
    xfm.cells = .{};
    xfm.allocator = testing.allocator;
    xfm.s = s;
    xfm.expert_stream = null;
    xfm.imatrix = null;
    xfm.spec = .{};
    xfm.spec_capture_ssm = false;
    const gate = try quantizedExperts(s, rnd, experts, inter, hidden, bits, group);
    const up = try quantizedExperts(s, rnd, experts, inter, hidden, bits, group);
    const down = try quantizedExperts(s, rnd, experts, hidden, inter, bits, group);
    defer for ([_][3]mlx.mlx_array{ gate, up, down }) |t| for (t) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const none = mlx.mlx_array{ .ctx = null };
    var mw = std.mem.zeroInit(trunk.MoeMlpWeights, .{});
    mw.switch_gate_w, mw.switch_gate_s, mw.switch_gate_b = gate;
    mw.switch_up_w, mw.switch_up_s, mw.switch_up_b = up;
    mw.switch_down_w, mw.switch_down_s, mw.switch_down_b = down;
    inline for (.{ "shared_gate", "shared_up", "shared_down" }) |p| inline for (.{ "_w", "_s", "_b" }) |k| {
        @field(mw, p ++ k) = none;
    };
    try layer_weights.bindLinears(&mw, &xfm.config);
    const x = try @import("tensor_helpers_test.zig").attn256RandBf16(rnd, &.{ 1, rows, hidden }, s);
    defer _ = mlx.mlx_array_free(x);
    var ids: [16]u32 = undefined;
    var probs: [16]u16 = undefined;
    for (0..@intCast(rows)) |r| {
        ids[2 * r] = @intCast(r % 4);
        ids[2 * r + 1] = @intCast((r + 2) % 4);
        probs[2 * r] = 0x3f00;
        probs[2 * r + 1] = 0x3e80;
    }
    const inds = try mlx.newData(&ids, &.{ 1, rows, 2 }, .uint32);
    defer _ = mlx.mlx_array_free(inds);
    const scores = try mlx.newData(&probs, &.{ 1, rows, 2 }, .bfloat16);
    defer _ = mlx.mlx_array_free(scores);

    const probed = try xfm.moeMLP2WithRouter(x, x, &mw, null, false, null, .{ .inds = inds, .norm_scores = scores });
    defer _ = mlx.mlx_array_free(probed);
    try layer_weights.bindSwitchParams(&mw, &xfm.config);
    const qps = mw.switch_qp.?;
    for (qps) |qp| try testing.expectEqual(trunk.QuantParams{ .bits = bits, .group_size = group, .mode = .affine }, qp);
    const bound = try xfm.moeMLP2WithRouter(x, x, &mw, null, false, null, .{ .inds = inds, .norm_scores = scores });
    defer _ = mlx.mlx_array_free(bound);
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, probed, bound, false, s));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    try testing.expect(same);
}

test "routed bank parameters solved at load give the bytes of the per-call solve, and the same parameters" {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    for ([_][2]u32{ .{ 4, 64 }, .{ 8, 64 }, .{ 4, 32 } }) |p| for ([_]c_int{ 1, 3, 8 }) |rows| try routedParamsCase(p[0], p[1], rows);
}
