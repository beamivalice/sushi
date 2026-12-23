//! Phase 3C GPU hardware verification suite for Step-5 SSD KV-offload (`test-step5-kv-offload`).
//!
//! Runs under BOTH `SUSHI_METAL4=1` (default Split-CB) and `SUSHI_METAL4=0` (Two-Encoder Same-CB):
//! 1. Bit-exact parity (`max_abs_diff == 0.0`, exact BF16 bits) across ALL 4 KV widths (`BF16`, `kv8`, `kv6`, `kv4`)
//!    for multi-token prefill + decode with a tight `slab_pool` forcing real SSD flushes, evictions, and `F_NOCACHE=1` `pread`s.
//! 2. `forwardAttnJoinedGroups` bit-exact parity (`c = 3` concurrent requests, mixed decode + MTP-3 verify widths) across all 4 widths.
//! 3. MTP-3 speculative rollback (`truncateForRollback`): 0 SSD bytes written for rejected drafts + bit-exact shallow & deep boundary hydration.
//! 4. Two-FD `.kvp` commit (`commitOffloadKvp`) + restore (`restoreOffloadKvp`) + `#640` unaligned prefix truncation parity.
//! 5. `reconfigSeats` static `N_SLABS` pin-headroom admission gate (admits within cap, refuses above cap to force reload).
//! 6. Strict `plan.Mode.dry` no-op verification (zero signals, zero SSD I/O).
const std = @import("std");
const testing = std.testing;
const api = @import("../tensor/api.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const kv_quant = @import("../kv_quant.zig");
const kv_disk_cache = @import("../kv_disk_client.zig");
const governor_mod = @import("../ssd_io_governor.zig");
const trunk = @import("../trunk.zig");
const step5_config = @import("step5_config.zig");
const step5_bill = @import("step5_bill.zig");
const step5_index = @import("step5_index.zig");
const step5_store = @import("step5_store.zig");
const step5_forward = @import("step5_forward.zig");
const step5_offload = @import("step5_offload.zig");
const step5_prefix = @import("step5_prefix.zig");
const step5_model = @import("step5_model.zig");
const step5_state = @import("step5_state.zig");
const step5_arch = @import("arch.zig");
const Arr = api.Arr;

fn bf16Round(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return x;
    const lsb = (bits >> 16) & 1;
    return @bitCast((bits +% 0x7FFF +% lsb) & 0xFFFF_0000);
}

fn miniConfig(n_sparse_layers: u32, topk: u32) step5_config.Config {
    var cfg: step5_config.Config = .{};
    cfg.hidden_size = 128;
    cfg.num_hidden_layers = n_sparse_layers;
    cfg.num_attention_heads = 16;
    cfg.num_attention_groups = 4;
    cfg.head_dim = 192;
    cfg.sliding_window = 64;
    cfg.rms_norm_eps = 1e-6;
    cfg.use_head_wise_attn_gate = true;
    cfg.sparse_config = .{
        .enabled = true,
        .proxy_dim = 64,
        .num_heads = 16,
        .region_block_size = 8,
        .topk = topk,
        .use_rope = true,
        .rope_dim = 32,
    };
    for (0..n_sparse_layers) |l| {
        cfg.layer_types[l] = .full;
        cfg.partial_rotary_factors[l] = 0.5;
        cfg.rope_theta[l] = 10000.0;
    }
    return cfg;
}

fn randBf16(o: *Ops, rnd: std.Random, shape: []const c_int, scale: f64) !Arr {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(buf);
    for (buf) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * scale));
    const f32_arr = try o.own(try api.newData(buf.ptr, shape, .float32));
    return o.cast(f32_arr, .bfloat16);
}

fn randF32(o: *Ops, rnd: std.Random, shape: []const c_int, scale: f64) !Arr {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(buf);
    for (buf) |*x| x.* = @floatCast(rnd.floatNorm(f64) * scale);
    return o.own(try api.newData(buf.ptr, shape, .float32));
}

fn buildInvFreq(o: *Ops, half: usize, theta: f64) !Arr {
    const buf = try testing.allocator.alloc(f32, half);
    defer testing.allocator.free(buf);
    const span: f64 = @floatFromInt(half * 2);
    for (0..half) |i| {
        const exp_val = @as(f64, @floatFromInt(i * 2)) / span;
        buf[i] = @floatCast(1.0 / std.math.pow(f64, theta, exp_val));
    }
    return o.own(try api.newData(buf.ptr, &.{@intCast(half)}, .float32));
}

fn buildSparseLayer(o: *Ops, cfg: *const step5_config.Config, layer_idx: usize, seed: u64) !step5_forward.Layer {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const h: c_int = @intCast(cfg.hidden_size);
    const hq: c_int = @intCast(cfg.num_attention_heads);
    const g: c_int = @intCast(cfg.num_attention_groups);
    const d: c_int = @intCast(cfg.head_dim);
    const sc = cfg.sparse_config;
    const dp: c_int = @intCast(sc.proxy_dim);
    const h_idx: c_int = @intCast(sc.num_heads);

    const qkv_w = try randBf16(o, rnd, &.{ (hq + 2 * g) * d, h }, 0.08);
    const o_w = try randBf16(o, rnd, &.{ h, hq * d }, 0.05);
    const g_w = try randBf16(o, rnd, &.{ hq, h }, 0.1);
    const q_norm = try randF32(o, rnd, &.{d}, 0.1);
    const k_norm = try randF32(o, rnd, &.{d}, 0.1);

    const idx_q = try randBf16(o, rnd, &.{ h_idx * dp, h }, 0.08);
    const idx_q_norm = try randBf16(o, rnd, &.{dp}, 0.1);
    const idx_k = try randBf16(o, rnd, &.{ dp, h }, 0.08);
    const idx_k_norm_w = try randBf16(o, rnd, &.{dp}, 0.1);
    const idx_k_norm_b = try randBf16(o, rnd, &.{dp}, 0.02);
    const idx_z = try randBf16(o, rnd, &.{ dp, h }, 0.08);
    const idx_w_f32 = try randF32(o, rnd, &.{ h_idx, h }, 0.08);
    const idx_w_bf16 = try o.cast(idx_w_f32, .bfloat16);

    const rot_half = cfg.rotarySpan(layer_idx) / 2;
    const idx_half = sc.rope_dim / 2;

    return .{
        .idx = layer_idx,
        .input_norm = try randBf16(o, rnd, &.{h}, 0.1),
        .post_norm = try randBf16(o, rnd, &.{h}, 0.1),
        .attn = .{
            .qkv = qkv_w,
            .q = .{ .w = api.none },
            .k = .{ .w = api.none },
            .v = .{ .w = api.none },
            .o = .{ .w = o_w },
            .g = .{ .w = g_w },
            .q_norm = q_norm,
            .k_norm = k_norm,
            .indexer = .{
                .q = .{ .w = idx_q },
                .q_norm = idx_q_norm,
                .k = .{ .w = idx_k },
                .k_norm_w = idx_k_norm_w,
                .k_norm_b = idx_k_norm_b,
                .z = .{ .w = idx_z },
                .w = idx_w_f32,
                .w_bf16 = idx_w_bf16,
            },
        },
        .attn_inv_freq = try buildInvFreq(o, rot_half, cfg.ropeTheta(layer_idx)),
        .idx_inv_freq = try buildInvFreq(o, idx_half, 10000.0),
        .ffn = .{ .dense = .{
            .gate = .{ .w = api.none },
            .up = .{ .w = api.none },
            .down = .{ .w = api.none },
        } },
    };
}

fn expectBitExactBf16(got_arr: Arr, want_arr: Arr) !void {
    const gf = try api.astype(got_arr, .float32);
    defer api.free(gf);
    const wf = try api.astype(want_arr, .float32);
    defer api.free(wf);
    try api.evalAll(&.{ gf, wf });
    const n = api.size(gf);
    try testing.expectEqual(n, api.size(wf));
    const gd = (try api.data(f32, gf))[0..n];
    const wd = (try api.data(f32, wf))[0..n];
    var max_abs: f32 = 0.0;
    for (gd, wd) |gv, wv| {
        try testing.expect(!std.math.isNan(gv));
        try testing.expect(!std.math.isNan(wv));
        const diff = @abs(gv - wv);
        if (diff > max_abs) max_abs = diff;
        try testing.expectEqual(@as(u32, @bitCast(wv)), @as(u32, @bitCast(gv)));
    }
    try testing.expectEqual(@as(f32, 0.0), max_abs);
}

fn makeDsaState(cfg: *const step5_config.Config, kv_cfg: kv_quant.KVQuantConfig) step5_store.LayerState {
    return .{ .dsa = step5_store.DsaState.init(
        cfg.num_attention_groups,
        cfg.head_dim,
        cfg.sparse_config.proxy_dim,
        cfg.sparse_config.region_block_size,
        kv_cfg,
    ) };
}

fn tmpDirPath(tmp: *std.testing.TmpDir, buf: *[std.fs.max_path_bytes]u8) ![]const u8 {
    return buf[0..try tmp.dir.realPath(std.testing.io, buf)];
}

fn addTestDiskEntry(tier: *kv_disk_cache.DiskTier, id: u64, n_toks: usize) !void {
    const a = tier.allocator;
    const dir = try std.fmt.allocPrint(a, "{s}/e{d}", .{ tier.root, id });
    defer a.free(dir);
    try tier.fs.mkdirExclusive(dir);

    const toks = try a.alloc(u32, n_toks);
    errdefer a.free(toks);
    for (toks, 0..) |*tk, i| tk.* = @intCast(100 + i);
    const tp = try std.fmt.allocPrint(a, "{s}/tokens.bin", .{dir});
    defer a.free(tp);
    const tok_bytes = std.mem.sliceAsBytes(toks);
    try tier.fs.writeAt(tp, true, 0, tok_bytes, tok_bytes.len);

    const e: kv_disk_cache.IndexEntry = .{
        .id = id,
        .tokens = toks,
        .kv_len = @intCast(n_toks),
        .has_tools = false,
        .quant = .dense,
        .bytes = tok_bytes.len,
        .chunk_bytes = try a.alloc(u64, 0),
        .ssm_positions = try a.alloc(u32, 0),
        .ssm_bytes = try a.alloc(u64, 0),
        .last_used = tier.bump(),
    };
    try tier.writeMeta(e);
    try tier.entries.append(a, e);
    tier.total_bytes += tok_bytes.len;
}

// ── Test 1: Bit-Exact Parity Across All 4 KV Widths (BF16, kv8, kv6, kv4) ───────────────────────

test "step5 offload: bit-exact parity across BF16/kv8/kv6/kv4 for prefill + decode with real SSD evictions and preads" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    try step5_index.probeTopkChecked(s);

    const cfg = miniConfig(1, 2); // topk=2 -> at most G*2+1 = 9 unique pages per T=1 window!
    var wo: Ops = .{ .s = s };
    defer wo.deinit();
    const layer = try buildSparseLayer(&wo, &cfg, 0, 0x57E5_0001);

    // Pre-generate deterministic prefill (T=100 = 13 pages with partial tail) + 6 decode tokens
    // (steps 0..3 finish page 12, step 4 crosses 12->13 triggering decode-time deferSeal + eviction, step 5 appends into page 13).
    var prng = std.Random.DefaultPrng.init(0x57E5_0002);
    const rnd = prng.random();
    const prefill_t: usize = 100;
    const decode_steps: usize = 6;
    const prefill_x = try randBf16(&wo, rnd, &.{ @intCast(prefill_t), @intCast(cfg.hidden_size) }, 0.35);
    var dec_x: [decode_steps]Arr = undefined;
    for (&dec_x) |*x| x.* = try randBf16(&wo, rnd, &.{ 1, @intCast(cfg.hidden_size) }, 0.35);

    const cases = [_]struct { kv: kv_quant.KVQuantConfig, bits: u8 }{
        .{ .kv = .dense, .bits = 16 },
        .{ .kv = kv_quant.KVQuantConfig.affine(8), .bits = 8 },
        .{ .kv = kv_quant.KVQuantConfig.affine(6), .bits = 6 },
        .{ .kv = kv_quant.KVQuantConfig.affine(4), .bits = 4 },
    };

    for (cases) |tc| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = try tmpDirPath(&tmp, &dir_buf);

        var gov: governor_mod.Governor = .{};
        var geom = step5_bill.pageGeometryFor(&cfg, tc.bits);
        // Tight 12-slab pool with 14 total pages (100 prefill + 6 decode):
        // At most 1 active tail + 9 unique pages/window = 10 pinned simultaneously (zero PoolExhausted),
        // while 14 > 12 forces real SSD flushes, LRU evictions, and F_NOCACHE=1 pread reloads!
        geom.max_pinned_windows = 1;
        geom.max_unique_pages_per_window = 9;
        geom.pinned_tail_slabs_per_layer = 1;
        const n_slabs: u32 = @intCast(geom.requiredSlabs(1, 1) + 1); // 12 slabs total!

        const rt = try step5_offload.Runtime.create(testing.allocator, .{
            .cfg = cfg,
            .kv_cfg = tc.kv,
            .geometry = geom,
            .n_slabs = n_slabs,
            .max_slots = 1,
            .max_pages = 32,
            .dir = dir,
            .lru_headroom_slabs = 1,
            .flush_watermark_percent = 50,
            .max_window_rows = 8,
            .keep_unsealed_tails = 1,
            .gov = &gov,
        });
        defer rt.destroy();

        try rt.beginRequest(0, 1, null);
        defer _ = rt.endRequest(0, null) catch {};

        var ram_st = makeDsaState(&cfg, tc.kv);
        defer ram_st.deinit();
        var off_st = makeDsaState(&cfg, tc.kv);
        defer off_st.deinit();
        step5_store.dsaAttachOffload(&off_st.dsa, rt, 0, 0);

        // 1. Multi-token prefill (T=100 -> spanned offload path + chunked appendKvSlab with partial tail).
        {
            var o: Ops = .{ .s = s };
            defer o.deinit();
            const want = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layer, prefill_x, &ram_st, 0, null, null);
            const got = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layer, prefill_x, &off_st, 0, null, null);
            try expectBitExactBf16(got, want);
        }

        // Force flush of all sealed pages from prefill to SSD so subsequent decode steps incur real evictions + preads.
        try rt.flushEpoch(s);
        _ = rt.manager.flushAll(5000);

        if (tc.bits == 16) {
            const hook = rt.cooler_hook.hook;
            const failed_seq = rt.next_seq + 17;
            hook.abort_fn(hook.ctx, failed_seq);
            try testing.expectEqual(failed_seq + 65536, rt.ev_cpu_ready.signaledValue());
            rt.worker_errors.store(1, .release);
            rt.resetAfterAbort();
            try testing.expectEqual(rt.next_seq, rt.ev_cpu_ready.signaledValue());
            try testing.expectEqual(rt.next_seq, rt.ev_gpu_step.signaledValue());
            try testing.expectEqual(rt.next_seq, rt.next_seq_atomic.load(.acquire));
            const recovered_seq = rt.next_seq;
            try testing.expect(recovered_seq > failed_seq + 65536);
        }

        // 2. 6 single-token decode steps (overlapped Indexer -> ev_gpu_step -> QKV+appendKv -> ev_cpu_ready -> sparseRegionsSlab*).
        for (0..decode_steps) |step| {
            const pos = prefill_t + step;
            var o: Ops = .{ .s = s };
            defer o.deinit();
            const want = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layer, dec_x[step], &ram_st, pos, null, null);
            const got = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layer, dec_x[step], &off_st, pos, null, null);
            try expectBitExactBf16(got, want);
        }

        try rt.flushEpoch(s);
        const st = rt.stats();
        try testing.expect(st.pwrites > 0);
        try testing.expect(st.evictions > 0);
        try testing.expect(st.preads > 0);
        try testing.expectEqual(@as(u64, 0), rt.counters().worker_errors);
    }
}

// ── Test 2: Joined Multi-Request Offload (Loop 1 / Loop 2) Across All 4 KV Widths ───────────────

test "step5 offload: forwardAttnJoinedGroups bit-exact parity across BF16/kv8/kv6/kv4 (c=3 mixed decode + verify)" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    try step5_index.probeTopkChecked(s);

    const cfg = miniConfig(1, 3);
    var wo: Ops = .{ .s = s };
    defer wo.deinit();
    const layer = try buildSparseLayer(&wo, &cfg, 0, 0x57E5_0010);

    var prng = std.Random.DefaultPrng.init(0x57E5_0011);
    const rnd = prng.random();
    const init_lens = [_]usize{ 24, 32, 16 };
    var pref_x: [3]Arr = undefined;
    for (init_lens, 0..) |len, i| {
        pref_x[i] = try randBf16(&wo, rnd, &.{ @intCast(len), @intCast(cfg.hidden_size) }, 0.35);
    }
    const row_lens = [_]u16{ 1, 3, 2 }; // total_rows = 6: mixed decode (1) + MTP verify (3, 2)!
    const total_rows: usize = 6;
    var step_xs: [3]Arr = undefined;
    for (&step_xs) |*x| x.* = try randBf16(&wo, rnd, &.{ @intCast(total_rows), @intCast(cfg.hidden_size) }, 0.35);

    const cases = [_]struct { kv: kv_quant.KVQuantConfig, bits: u8, tight: bool = false }{
        .{ .kv = .dense, .bits = 16 },
        .{ .kv = .dense, .bits = 16, .tight = true },
        .{ .kv = kv_quant.KVQuantConfig.affine(8), .bits = 8 },
        .{ .kv = kv_quant.KVQuantConfig.affine(6), .bits = 6 },
        .{ .kv = kv_quant.KVQuantConfig.affine(4), .bits = 4 },
    };

    for (cases) |tc| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = try tmpDirPath(&tmp, &dir_buf);

        var gov: governor_mod.Governor = .{};
        const geom = step5_bill.pageGeometryFor(&cfg, tc.bits);
        const joined_slabs = 4 * total_rows * cfg.num_attention_groups * (cfg.sparse_config.topk + 1);
        const n_slabs: u32 = @intCast(@max(geom.requiredSlabs(3, 8), if (tc.tight) 0 else joined_slabs));

        const rt = try step5_offload.Runtime.create(testing.allocator, .{
            .cfg = cfg,
            .kv_cfg = tc.kv,
            .geometry = geom,
            .n_slabs = n_slabs,
            .max_slots = 3,
            .max_pages = 32,
            .dir = dir,
            .lru_headroom_slabs = 8,
            .max_window_rows = 8,
            .gov = &gov,
        });
        defer rt.destroy();

        var ram_states: [3]step5_store.LayerState = undefined;
        var off_states: [3]step5_store.LayerState = undefined;
        for (0..3) |i| {
            try rt.beginRequest(@intCast(i), 1, null);
            ram_states[i] = makeDsaState(&cfg, tc.kv);
            off_states[i] = makeDsaState(&cfg, tc.kv);
            step5_store.dsaAttachOffload(&off_states[i].dsa, rt, @intCast(i), 0);
        }
        defer {
            for (0..3) |i| {
                ram_states[i].deinit();
                off_states[i].deinit();
                _ = rt.endRequest(@intCast(i), null) catch {};
            }
        }

        // Prefill each request independently to distinct lengths (24, 32, 16).
        for (0..3) |i| {
            var o: Ops = .{ .s = s };
            defer o.deinit();
            const want = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layer, pref_x[i], &ram_states[i], 0, null, null);
            const got = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layer, pref_x[i], &off_states[i], 0, null, null);
            try expectBitExactBf16(got, want);
        }

        // Run 3 consecutive joined mixed-width ticks through Loop 1 / Loop 2.
        var cur_pos = init_lens;
        var ram_ptrs = [_]*step5_store.LayerState{ &ram_states[0], &ram_states[1], &ram_states[2] };
        var off_ptrs = [_]*step5_store.LayerState{ &off_states[0], &off_states[1], &off_states[2] };

        const tight = rt.cappedPrefillSpan(total_rows) < total_rows;
        try testing.expectEqual(tc.tight, tight);
        for (step_xs[0..if (tight) @as(usize, 1) else step_xs.len]) |bx| {
            const before = rt.next_seq;
            var positions: [total_rows]c_int = undefined;
            var idx: usize = 0;
            for (0..3) |i| {
                for (0..row_lens[i]) |r| {
                    positions[idx] = @intCast(cur_pos[i] + r);
                    idx += 1;
                }
            }
            var o: Ops = .{ .s = s };
            defer o.deinit();
            const want = if (tight) blk: {
                var parts: [3]Arr = undefined;
                var r0: usize = 0;
                for (0..3) |i| {
                    const r1 = r0 + row_lens[i];
                    const xi = try o.slice(bx, 0, @intCast(r0), @intCast(r1));
                    parts[i] = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layer, xi, &ram_states[i], @intCast(cur_pos[i]), null, null);
                    r0 = r1;
                }
                break :blk try o.concat(&parts, 0);
            } else try step5_forward.forwardAttnJoinedGroups(&o, testing.allocator, &cfg, &layer, bx, &ram_ptrs, &row_lens, &positions);
            const got = try step5_forward.forwardAttnJoinedGroups(&o, testing.allocator, &cfg, &layer, bx, &off_ptrs, &row_lens, &positions);
            try expectBitExactBf16(got, want);
            if (tight) {
                try testing.expect(rt.next_seq >= before + 3);
            } else try testing.expectEqual(before + 1, rt.next_seq);
            for (0..3) |i| cur_pos[i] += row_lens[i];
        }

        try rt.flushEpoch(s);
        try testing.expectEqual(@as(u64, 0), rt.counters().worker_errors);
    }
}

// ── Test 3: MTP-3 Rollback (0 SSD Writes for Rejected Drafts + Deep Boundary Hydration) ─────────

test "step5 offload: MTP-3 rollback writes 0 SSD bytes for rejected drafts and maintains bit-exact parity" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    try step5_index.probeTopkChecked(s);

    const cfg = miniConfig(2, 3); // 2 sparse layers to exercise multi-layer rollback coordination!
    const kv_cfg = kv_quant.KVQuantConfig.affine(8);
    var wo: Ops = .{ .s = s };
    defer wo.deinit();
    const layers = [_]step5_forward.Layer{
        try buildSparseLayer(&wo, &cfg, 0, 0x57E5_0020),
        try buildSparseLayer(&wo, &cfg, 1, 0x57E5_0021),
    };

    var prng = std.Random.DefaultPrng.init(0x57E5_0022);
    const rnd = prng.random();
    const prefill_x = try randBf16(&wo, rnd, &.{ 44, @intCast(cfg.hidden_size) }, 0.35);
    const verify_x = try randBf16(&wo, rnd, &.{ 4, @intCast(cfg.hidden_size) }, 0.35); // pos 44..47 -> 48
    var post_x: [8]Arr = undefined;
    for (&post_x) |*x| x.* = try randBf16(&wo, rnd, &.{ 1, @intCast(cfg.hidden_size) }, 0.35);

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try tmpDirPath(&tmp, &dir_buf);

    var gov: governor_mod.Governor = .{};
    const geom = step5_bill.pageGeometryFor(&cfg, 8);
    const n_slabs: u32 = @intCast(geom.requiredSlabs(1, 8));
    const rt = try step5_offload.Runtime.create(testing.allocator, .{
        .cfg = cfg,
        .kv_cfg = kv_cfg,
        .geometry = geom,
        .n_slabs = n_slabs,
        .max_slots = 1,
        .max_pages = 32,
        .dir = dir,
        .lru_headroom_slabs = 8,
        .flush_watermark_percent = 50,
        .keep_unsealed_tails = 2,
        .gov = &gov,
    });
    defer rt.destroy();
    try rt.beginRequest(0, 1, null);
    defer _ = rt.endRequest(0, null) catch {};

    var ram_st = [_]step5_store.LayerState{ makeDsaState(&cfg, kv_cfg), makeDsaState(&cfg, kv_cfg) };
    var off_st = [_]step5_store.LayerState{ makeDsaState(&cfg, kv_cfg), makeDsaState(&cfg, kv_cfg) };
    defer {
        for (&ram_st) |*st| st.deinit();
        for (&off_st) |*st| st.deinit();
    }
    for (0..2) |l| step5_store.dsaAttachOffload(&off_st[l].dsa, rt, 0, @intCast(l));

    // Prefill 44 tokens across both sparse layers (pages 0..4 completed, page 5 has 4 tokens).
    for (0..2) |l| {
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const want = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layers[l], prefill_x, &ram_st[l], 0, null, null);
        const got = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layers[l], prefill_x, &off_st[l], 0, null, null);
        try expectBitExactBf16(got, want);
    }

    // Snapshot pending_k/z at pos=44 + settle pre-verify dirty writes.
    try rt.flushEpoch(s);
    _ = rt.manager.flushAll(5000);
    var snap_k: [2]Arr = undefined;
    var snap_z: [2]Arr = undefined;
    for (0..2) |l| {
        snap_k[l] = try api.copy(ram_st[l].dsa.pending_k_buf.?);
        snap_z[l] = try api.copy(ram_st[l].dsa.pending_z_buf.?);
    }
    defer for (0..2) |l| {
        api.free(snap_k[l]);
        api.free(snap_z[l]);
    };
    const pwrite_before = rt.stats().pwrite_bytes;

    // Run T=4 MTP-3 speculative verify step (44 -> 48), then reject all 4 -> rollback to 44.
    for (0..2) |l| {
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const want = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layers[l], verify_x, &ram_st[l], 44, null, null);
        const got = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layers[l], verify_x, &off_st[l], 44, null, null);
        try expectBitExactBf16(got, want);
    }
    for (0..2) |l| {
        try step5_store.dsaTruncateForRollback(&ram_st[l].dsa, 44);
        try step5_store.dsaSetPendingFromBlock(&ram_st[l].dsa, snap_k[l], snap_z[l], 4, s);
        try step5_store.dsaTruncateForRollback(&off_st[l].dsa, 44);
        try step5_store.dsaSetPendingFromBlock(&off_st[l].dsa, snap_k[l], snap_z[l], 4, s);
    }

    // Zero SSD bytes written for rejected speculative drafts!
    try testing.expectEqual(pwrite_before, rt.stats().pwrite_bytes);

    // Continue decoding 4 new tokens after shallow rollback -> bit-exact parity.
    for (0..4) |step| {
        for (0..2) |l| {
            var o: Ops = .{ .s = s };
            defer o.deinit();
            const want = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layers[l], post_x[step], &ram_st[l], 44 + step, null, null);
            const got = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layers[l], post_x[step], &off_st[l], 44 + step, null, null);
            try expectBitExactBf16(got, want);
        }
    }

    // Deep multi-layer rollback across sealed/flushed pages into an unaligned boundary (pos=19 -> page 2, rem=3)!
    try rt.flushEpoch(s);
    _ = rt.manager.flushAll(5000);
    // Capture exact pending_k/z for pos=19 from a fresh 19-token prefix run on RAM states' indexer inputs.
    var snap19_k: [2]Arr = undefined;
    var snap19_z: [2]Arr = undefined;
    {
        var so: Ops = .{ .s = s };
        defer so.deinit();
        const pref19 = try so.slice(prefill_x, 0, 0, 19);
        for (0..2) |l| {
            var tmp_st = makeDsaState(&cfg, kv_cfg);
            defer tmp_st.deinit();
            _ = try step5_forward.forwardAttn(&so, testing.allocator, &cfg, &layers[l], pref19, &tmp_st, 0, null, null);
            snap19_k[l] = try api.copy(tmp_st.dsa.pending_k_buf.?);
            snap19_z[l] = try api.copy(tmp_st.dsa.pending_z_buf.?);
        }
    }
    defer for (0..2) |l| {
        api.free(snap19_k[l]);
        api.free(snap19_z[l]);
    };

    for (0..2) |l| {
        try step5_store.dsaTruncateForRollback(&ram_st[l].dsa, 19);
        try step5_store.dsaSetPendingFromBlock(&ram_st[l].dsa, snap19_k[l], snap19_z[l], 3, s);
        try step5_store.dsaTruncateForRollback(&off_st[l].dsa, 19);
        try step5_store.dsaSetPendingFromBlock(&off_st[l].dsa, snap19_k[l], snap19_z[l], 3, s);
    }

    // Decode 4 tokens starting at pos=19 (writes rows 3..6 of hydrated page 2 across both layers!).
    for (0..4) |step| {
        for (0..2) |l| {
            var o: Ops = .{ .s = s };
            defer o.deinit();
            const want = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layers[l], post_x[4 + step], &ram_st[l], 19 + step, null, null);
            const got = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layers[l], post_x[4 + step], &off_st[l], 19 + step, null, null);
            try expectBitExactBf16(got, want);
        }
    }
    try testing.expectEqual(@as(u64, 0), rt.counters().worker_errors);
}

// ── Test 4: Two-FD `.kvp` Commit + Restore + `#640` Unaligned Prefix Truncation Parity ──────────

test "step5 offload: Two-FD .kvp commit + restore + #640 unaligned prefix truncation parity" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    try step5_index.probeTopkChecked(s);

    const cfg = miniConfig(1, 3);
    const kv_cfg = kv_quant.KVQuantConfig.affine(8);
    var wo: Ops = .{ .s = s };
    defer wo.deinit();
    const layer = try buildSparseLayer(&wo, &cfg, 0, 0x57E5_0030);

    var prng = std.Random.DefaultPrng.init(0x57E5_0031);
    const rnd = prng.random();
    const full_t: usize = 48;
    const prefix_t: usize = 29; // Unaligned #640 truncation: 3 full base pages (0..2) + 5 tokens in boundary page 3!
    const full_x = try randBf16(&wo, rnd, &.{ @intCast(full_t), @intCast(cfg.hidden_size) }, 0.35);
    var cont_x: [12]Arr = undefined;
    for (&cont_x) |*x| x.* = try randBf16(&wo, rnd, &.{ 1, @intCast(cfg.hidden_size) }, 0.35);

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var base_buf: [std.fs.max_path_bytes]u8 = undefined;
    const base_dir = try tmpDirPath(&tmp, &base_buf);

    var tier = try kv_disk_cache.DiskTier.init(testing.allocator, testing.io, base_dir, "step5-kvp-e2e", 0, 128);
    defer tier.deinit();

    var gov: governor_mod.Governor = .{};
    const geom = step5_bill.pageGeometryFor(&cfg, 8);
    const n_slabs: u32 = @intCast(geom.requiredSlabs(2, 8));
    const rt = try step5_offload.Runtime.create(testing.allocator, .{
        .cfg = cfg,
        .kv_cfg = kv_cfg,
        .geometry = geom,
        .n_slabs = n_slabs,
        .max_slots = 2,
        .max_pages = 32,
        .dir = tier.root,
        .lru_headroom_slabs = 8,
        .gov = &gov,
    });
    defer rt.destroy();

    // 1. Run request 0 to pos=48 and commit zero-double-write `.kvp` sidecar as entry 1.
    try rt.beginRequest(0, 1, null);
    var states_a = [_]step5_store.LayerState{makeDsaState(&cfg, kv_cfg)};
    defer states_a[0].deinit();
    step5_store.dsaAttachOffload(&states_a[0].dsa, rt, 0, 0);
    {
        var o: Ops = .{ .s = s };
        defer o.deinit();
        _ = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layer, full_x, &states_a[0], 0, null, null);
    }
    // A live checkpoint uses a separate prefix directory and leaves its source slot intact.
    var other = try kv_disk_cache.DiskTier.init(testing.allocator, testing.io, base_dir, "step5-kvp-snapshot", 0, 128);
    defer other.deinit();
    try addTestDiskEntry(&other, 2, full_t);
    const m = try testing.allocator.create(step5_model.Model);
    defer testing.allocator.destroy(m);
    m.* = .{ .gpa = testing.allocator, .config = cfg, .s = s };
    m.own.initServedInPlace(testing.allocator, cfg, kv_cfg);
    defer m.own.deinit();
    m.own.pos = full_t;
    try step5_offload.registerForModel(m, rt);
    defer _ = step5_offload.unregisterForModel(m);
    var xfm: trunk.Trunk = undefined;
    xfm.arch_state = .{};
    step5_state.of(&xfm).model = m;
    step5_prefix.commitKvOffloadSidecar(&xfm, &xfm.cache, null, 0, &other, 2, full_t, s);
    try testing.expect(other.kvp_live_bytes > 0 and rt.slot_active[0]);
    try addTestDiskEntry(&tier, 1, full_t);
    const sealed_bytes = try step5_prefix.commitOffloadKvp(&tier, rt, &states_a, &cfg, 0, 1, s);
    try testing.expect(sealed_bytes > 0);
    try testing.expect(tier.kvp_live_bytes > 0);
    try testing.expect(tier.budgetBytes() >= tier.kvp_live_bytes);

    try m.restoreBegin(kv_cfg, prefix_t);
    const ids: [prefix_t]u32 = @splat(0);
    const rows = [_][step5_model.point_arrays]usize{.{ 0, 0, 0, 0, 0, 0, prefix_t / 8, prefix_t % 8, prefix_t % 8 }};
    try m.restoreEnd(prefix_t, &ids, &rows);
    try testing.expect(try step5_prefix.restoreKvOffloadSidecar(&xfm, &xfm.cache, null, null, &other, 2, prefix_t, 0, s));
    try testing.expect(other.isKvpPinned(2));
    try testing.expect(m.own.state[0].dsa.offload.?.tails.find(3) != null);
    try testing.expect(!try step5_prefix.restoreKvOffloadSidecar(&xfm, &xfm.cache, null, null, &other, 2, prefix_t, 0, s));

    // 2. Build all-RAM reference truncated at prefix_t=29 (also provides exact summary + pending_k/z for restore).
    var ram_ref = makeDsaState(&cfg, kv_cfg);
    defer ram_ref.deinit();
    {
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const pref_slice = try o.slice(full_x, 0, 0, @intCast(prefix_t));
        _ = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layer, pref_slice, &ram_ref, 0, null, null);
    }

    // 3. Two-FD restore on request slot 1 at unaligned prefix_t=29 (pins entry 1 + hydrates boundary page 3).
    var states_b = [_]step5_store.LayerState{makeDsaState(&cfg, kv_cfg)};
    defer states_b[0].deinit();
    var restored = try step5_prefix.restoreOffloadKvp(&tier, rt, &states_b, &cfg, 1, 2, 1, prefix_t);
    try testing.expect(tier.isKvpPinned(1));
    try testing.expectEqual(@as(u32, 1), restored.boundary_hydrated_layers);
    try testing.expectEqual(@as(u32, 3), restored.prefix_pages);

    const restored_tail = states_b[0].dsa.offload.?.tails.frames[0].slab;
    const snapshot_tail = m.own.state[0].dsa.offload.?.tails.frames[0].slab;
    try testing.expectEqualSlices(u8, rt.manager.poolPtr().slabBytes(restored_tail), rt.manager.poolPtr().slabBytes(snapshot_tail));
    m.own.state[0].dsa.detachOffload();
    _ = try rt.endRequest(0, null);
    try testing.expect(!other.isKvpPinned(2));

    // Populate restored summary ([0..3]) & pending_k/z (5 rows) matching prefix_t=29.
    {
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const sum_fp8 = try step5_store.dsaReadSummariesFp8(&ram_ref.dsa, &o);
        try states_b[0].dsa.summary.reserveRows(ram_ref.dsa.completeRegions(), s);
        try states_b[0].dsa.summary.appendN(&.{sum_fp8}, ram_ref.dsa.completeRegions(), s);
        try step5_store.dsaSetPendingFromBlock(&states_b[0].dsa, ram_ref.dsa.pending_k_buf, ram_ref.dsa.pending_z_buf, prefix_t % 8, s);
    }

    // 4. Decode 12 new tokens starting at pos=29 (fills rows 5..7 of hydrated page 3 + appends delta pages 4..5
    // while reading base pages 0..2 directly from the RO `.kvp` base FD!).
    for (0..cont_x.len) |step| {
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const want = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layer, cont_x[step], &ram_ref, prefix_t + step, null, null);
        const got = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layer, cont_x[step], &states_b[0], prefix_t + step, null, null);
        try expectBitExactBf16(got, want);
    }

    // 5. Cleanup & verify unpin.
    states_b[0].deinit();
    _ = try rt.endRequest(1, null);
    restored.close();
    try testing.expect(!tier.isKvpPinned(1));
    try testing.expectEqual(@as(u64, 0), rt.counters().worker_errors);
}

// ── Test 5: `reconfigSeats` Static `N_SLABS` Pin-Headroom Admission Gate ────────────────────────

test "step5 offload: reconfigSeats admits concurrency within N_SLABS headroom and refuses overflow" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    try step5_index.probeTopkChecked(s);

    const cfg = miniConfig(2, 3);
    const kv_cfg = kv_quant.KVQuantConfig.affine(8);
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try tmpDirPath(&tmp, &dir_buf);

    var gov: governor_mod.Governor = .{};
    const geom = step5_bill.pageGeometryFor(&cfg, 8);
    const slabs_c2: u32 = @intCast(geom.requiredSlabs(2, 4));
    const slabs_c4: u32 = @intCast(geom.requiredSlabs(4, 4));
    try testing.expect(slabs_c4 > slabs_c2);

    const rt = try step5_offload.Runtime.create(testing.allocator, .{
        .cfg = cfg,
        .kv_cfg = kv_cfg,
        .geometry = geom,
        .n_slabs = slabs_c2,
        .max_slots = 2,
        .max_pages = 32,
        .dir = dir,
        .lru_headroom_slabs = 4,
        .gov = &gov,
        .register_cooler_hooks = false,
    });
    defer rt.destroy();

    var m: step5_model.Model = .{
        .gpa = testing.allocator,
        .config = cfg,
        .s = s,
    };
    defer {
        for (m.seats) |*seat| seat.req.deinit();
        testing.allocator.free(m.seats);
    }

    try step5_offload.registerForModel(&m, rt);
    defer _ = step5_offload.unregisterForModel(&m);

    var xfm: trunk.Trunk = undefined;
    xfm.arch_state = .{};
    step5_state.of(&xfm).model = &m;

    xfm.cache = try trunk.KVCache.init(testing.allocator, 0);
    defer xfm.cache.deinit();
    m.own.initServedInPlace(testing.allocator, cfg, kv_cfg);
    defer m.own.deinit();
    try step5_arch.attachRequestOffload(&m.own, rt, 0);
    try step5_arch.resetCache(&xfm);
    try testing.expectEqual(@as(u32, 2), rt.slot_gen[0]);
    try testing.expect(rt.slot_active[0] and m.own.state[0].dsa.offload != null);
    m.own.reset();
    _ = try rt.endRequest(0, null);

    // c=2 fits within fixed `slabs_c2` -> admitted cleanly and sparse layers attached!
    try testing.expect(step5_arch.reconfigSeats(&xfm, 2));
    try testing.expectEqual(@as(usize, 2), m.seats.len);
    try testing.expect(m.seats[0].req.state[0].dsa.offload != null);
    try testing.expect(m.seats[1].req.state[1].dsa.offload != null);

    const gens = rt.slot_gen;
    try step5_arch.resetCache(&xfm);
    try testing.expectEqual(gens, rt.slot_gen);
    try testing.expect(rt.slot_active[0] and rt.slot_active[1]);
    {
        const bound = m.lend(&m.seats[1].req);
        defer bound.end();
        try step5_arch.resetCache(&xfm);
        try testing.expectEqual(gens[0], rt.slot_gen[0]);
        try testing.expectEqual(gens[1] + 1, rt.slot_gen[1]);
        try testing.expect(rt.slot_active[0] and rt.slot_active[1]);
        try testing.expect(m.seats[1].req.state[0].dsa.offload != null);
    }

    const req = &m.seats[0].req;
    const gen = rt.slot_gen[0];
    const lent = m.lend(req);
    defer lent.end();
    try step5_arch.resetColdRequest(&m, req, kv_cfg);
    try testing.expectEqual(gen + 1, rt.slot_gen[0]);
    try testing.expect(rt.slot_active[0] and rt.layer_attached[0][0]);
    const tail = try rt.allocTail(0, 0, 0);
    rt.deferSeal(0, 0, tail, std.math.maxInt(u64));
    rt.pending_boundaries[0][0].bytes = try testing.allocator.alloc(u8, geom.page_bytes);
    rt.resetAfterAbort();
    try testing.expect(!rt.hasDeferredSeals(0));
    try testing.expect(rt.pending_boundaries[0][0].bytes == null);

    // c=4 exceeds fixed `slabs_c2` pin headroom -> refused cleanly (returns false to force reload)!
    try testing.expect(!step5_arch.reconfigSeats(&xfm, 4));
    try testing.expectEqual(@as(usize, 2), m.seats.len);
}

// ── Test 6: Strict `plan.Mode.dry` No-Op Verification ───────────────────────────────────────────

test "step5 offload: plan.Mode.dry is a strict no-op with zero signals and zero SSD I/O" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    try step5_index.probeTopkChecked(s);

    const cfg = miniConfig(1, 3);
    const kv_cfg = kv_quant.KVQuantConfig.affine(8);
    var wo: Ops = .{ .s = s };
    defer wo.deinit();
    const layer = try buildSparseLayer(&wo, &cfg, 0, 0x57E5_0040);
    var prng = std.Random.DefaultPrng.init(0x57E5_0041);
    const x = try randBf16(&wo, prng.random(), &.{ 1, @intCast(cfg.hidden_size) }, 0.35);

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try tmpDirPath(&tmp, &dir_buf);

    var gov: governor_mod.Governor = .{};
    const geom = step5_bill.pageGeometryFor(&cfg, 8);
    const rt = try step5_offload.Runtime.create(testing.allocator, .{
        .cfg = cfg,
        .kv_cfg = kv_cfg,
        .geometry = geom,
        .n_slabs = @intCast(geom.requiredSlabs(1, 4)),
        .max_slots = 1,
        .max_pages = 32,
        .dir = dir,
        .lru_headroom_slabs = 4,
        .gov = &gov,
    });
    defer rt.destroy();
    try rt.beginRequest(0, 1, null);
    defer _ = rt.endRequest(0, null) catch {};

    var st = makeDsaState(&cfg, kv_cfg);
    defer st.deinit();
    step5_store.dsaAttachOffload(&st.dsa, rt, 0, 0);
    try st.reserveFor(64, s);

    // Resolve may outlive the plan arena. Neither input store may gain a reference.
    {
        const taps = try api.zeros(&.{ @intCast(rt.g_groups), @intCast(rt.stride_out) }, .int32);
        defer api.free(taps);
        const counts = try api.zeros(&.{@intCast(rt.g_groups)}, .int32);
        defer api.free(counts);
        const ts = (try api.core_mod.ready(taps)).store;
        const cs = (try api.core_mod.ready(counts)).store;
        const refs = .{ ts.refs, cs.refs };
        var win = try rt.scheduleResolve(&.{.{ .req_slot = 0, .sparse_layer = 0, .rows = 1, .page_count = 0, .tap_arr = taps, .counts_arr = counts }});
        defer win.deinit();
        try rt.waitReady(&win);
        try testing.expectEqual(refs[0], ts.refs);
        try testing.expectEqual(refs[1], cs.refs);
        try rt.flushEpoch(s);
    }
    const resolved = rt.counters().jobs_resolved;
    var rec = plan.Recorder.begin(testing.allocator);
    defer rec.deinit();
    var drv: plan.Driver = .{ .gpa = testing.allocator };
    defer drv.deinit();
    {
        try api.core_mod.beginRecording(.{ .dry = .{ .driver = &drv, .fill = .zeros } }, &rec);
        defer api.core_mod.endRecording() catch {};
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const out = try step5_forward.forwardAttn(&o, testing.allocator, &cfg, &layer, x, &st, 0, null, null);
        const sh = api.getShape(out);
        try testing.expectEqual(@as(c_int, 1), sh[0]);
        try testing.expectEqual(@as(c_int, @intCast(cfg.hidden_size)), sh[1]);
    }
    var tr = try rec.end();
    tr.deinit();

    try testing.expectEqual(resolved, rt.counters().jobs_resolved);
    try testing.expectEqual(@as(u64, 0), rt.stats().preads);
    try testing.expectEqual(@as(u64, 0), rt.stats().pwrites);
}

test "Step-5 unload detaches offload from a request that outlives its seat" {
    const a = testing.allocator;
    const cfg = miniConfig(1, 2);
    const rt = try a.create(step5_offload.Runtime);
    defer a.destroy(rt);
    rt.max_slots = 1;
    rt.geometry = step5_bill.pageGeometryFor(&cfg, 8);
    const r = try a.create(step5_model.Request);
    defer a.destroy(r);
    r.initServedInPlace(a, cfg, .dense);
    defer r.deinit();
    const m = try a.create(step5_model.Model);
    m.* = .{ .gpa = a, .config = cfg, .s = api.stream() };
    {
        defer m.deinit();
        try m.setSeats(1);
        step5_store.dsaAttachOffload(&m.seats[0].req.state[0].dsa, rt, 0, 0);
        m.takeSeat(r, 0);
        try testing.expect(rt.layer_attached[0][0]);
    }
    try testing.expect(r.state[0].dsa.offload == null);
    try testing.expect(!rt.layer_attached[0][0]);
}
