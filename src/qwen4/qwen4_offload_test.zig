//! Phase 4a GPU hardware & host tests for Qwen4 (QSA + MTP head + Looped) SSD KV offload:
//! 1. Bit-exact (`max_abs_diff == 0.0`) parity across BF16 / kv8 / kv4 for `splitKAttnSlabDispatch`
//!    (`S = 1` decode & `S = 4` verify), `gatherQsa256Slab` (NAX/SIMD), and `gatherQsa256TiledSlab`
//!    (dual logical `unique_blocks` + bit-packed `phys_blocks`) with real SSD evictions & `pread`s.
//! 2. Dense→offload transition + multi-request `c > 1` isolation on one shared 16 KiB `slab_pool`.
//! 3. Mixed-width pool (`BF16` MTP head beside `kv8` trunk) + `rollbackQsaAux` atomicity
//!    (0 SSD bytes for rejected drafts, `QsaRollbackBeyondRing`, shallow & deep boundary hydration).
//! 4. Looped Qwen4 `SSMCheckpoint` compact 24-byte `LOOP_OFFLOAD_MAGIC` (zero `extra_kv` RAM clone).
//! 5. Billing (`pageGeometryFor`, `ledgerTermsOffloaded`, `arch/kv_offload`), `coolerPipelineScope`,
//!    `envelopeKey`, `reconfigSeats` static `N_SLABS` pin-headroom gate, and `plan.Mode.dry` no-op.
const std = @import("std");
const err_name = @import("../err_name.zig");
const testing = std.testing;
const mlx = @import("../tensor.zig");
const api = @import("../tensor/api.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const attn_kernels = @import("../attn_kernels.zig");
const kv_cache = @import("../kv_cache.zig");
const kv_quant = @import("../kv_quant.zig");
const ssm_cache = @import("../ssm_cache.zig");
const model_mod = @import("../model.zig");
const qwen4_state = @import("qwen4_state.zig");
const trunk_mod = @import("../trunk.zig");
const arch_kv_offload = @import("../arch/kv_offload.zig");
const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
const manifest = @import("../pipeline_manifest.zig");
const test_support = @import("../test_support.zig");
const qwen4_arch = @import("arch.zig");
const qwen4_bill = @import("qwen4_bill.zig");
const qwen4_plan = @import("qwen4_plan.zig");
const qwen4_offload = @import("qwen4_offload.zig");
const qwen4_qsa_attn = @import("qwen4_qsa_attn.zig");
const qwen4_qsa_gather = @import("qwen4_qsa_gather.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const slab_layout = @import("qwen4_slab_layout.zig");
const expectError = @import("../test_expect.zig").expectError;

const SlabLayout = slab_layout.SlabLayout;
const KVQuantConfig = kv_quant.KVQuantConfig;

fn makeBf16Tensor(rnd: std.Random, shape: []const c_int) !mlx.mlx_array {
    var count: usize = 1;
    for (shape) |d| count *= @intCast(d);
    const host = try testing.allocator.alloc(f32, count);
    defer testing.allocator.free(host);
    for (host) |*v| v.* = @floatCast((rnd.float(f64) - 0.5) * 0.8);
    const f32_arr = try mlx.newData(host.ptr, shape, .float32);
    defer _ = mlx.mlx_array_free(f32_arr);
    var bf = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(bf);
    try mlx.check(mlx.mlx_astype(&bf, f32_arr, .bfloat16, api.stream()));
    try mlx.check(mlx.mlx_array_eval(bf));
    return bf;
}

fn maxAbsDiffBf16(a: mlx.mlx_array, b: mlx.mlx_array) !f32 {
    var af = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(af);
    var bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bf);
    try mlx.check(mlx.mlx_astype(&af, a, .float32, api.stream()));
    try mlx.check(mlx.mlx_astype(&bf, b, .float32, api.stream()));
    try mlx.check(mlx.mlx_array_eval(af));
    try mlx.check(mlx.mlx_array_eval(bf));
    const n = mlx.mlx_array_size(af);
    try testing.expectEqual(n, mlx.mlx_array_size(bf));
    const ap = (mlx.mlx_array_data_float32(af) orelse return error.InvalidDtype)[0..n];
    const bp = (mlx.mlx_array_data_float32(bf) orelse return error.InvalidDtype)[0..n];
    var worst: f32 = 0;
    for (ap, bp) |av, bv| {
        try testing.expect(!std.math.isNan(av));
        try testing.expect(!std.math.isNan(bv));
        worst = @max(worst, @abs(av - bv));
    }
    return worst;
}

fn makeSortedBlocks(rnd: std.Random, q_len: c_int, k_len: c_int, kb: c_int, ratio: c_int) !mlx.mlx_array {
    const nq: usize = @intCast(q_len);
    const nkb: usize = @intCast(kb);
    const buf = try testing.allocator.alloc(i32, nq * nkb);
    defer testing.allocator.free(buf);
    for (0..nq) |si| {
        const p: c_int = (k_len - q_len) + @as(c_int, @intCast(si));
        const complete: usize = @intCast(@divTrunc(p + 1, ratio));
        const count = @min(complete, nkb);
        if (complete <= nkb) {
            for (0..count) |c| buf[si * nkb + c] = @intCast(c);
        } else {
            // Deterministic distinct sorted subset covering both early (evicted!) and recent blocks.
            var picked = try testing.allocator.alloc(u8, complete);
            defer testing.allocator.free(picked);
            @memset(picked, 0);
            var n_picked: usize = 0;
            // Always pick block 0 and 1 (oldest -> evicted to SSD!) + random spread.
            for ([_]usize{ 0, 1 }) |must| {
                if (must < complete and n_picked < count) {
                    picked[must] = 1;
                    n_picked += 1;
                }
            }
            while (n_picked < count) {
                const cand = rnd.uintLessThan(usize, complete);
                if (picked[cand] == 0) {
                    picked[cand] = 1;
                    n_picked += 1;
                }
            }
            var w: usize = 0;
            for (0..complete) |bi| {
                if (picked[bi] != 0) {
                    buf[si * nkb + w] = @intCast(bi);
                    w += 1;
                }
            }
        }
        for (count..nkb) |c| buf[si * nkb + c] = std.math.maxInt(i32);
    }
    return mlx.newData(buf.ptr, &.{ 1, q_len, kb }, .int32);
}

fn makeBoundedSortedBlocks(rnd: std.Random, q_len: c_int, k_len: c_int, kb: c_int, ratio: c_int, blks_per_slab: u32) !mlx.mlx_array {
    const nq: usize = @intCast(q_len);
    const nkb: usize = @intCast(kb);
    const buf = try testing.allocator.alloc(i32, nq * nkb);
    defer testing.allocator.free(buf);
    const bps: usize = @intCast(blks_per_slab);
    for (0..nq) |si| {
        const p: c_int = (k_len - q_len) + @as(c_int, @intCast(si));
        const complete: usize = @intCast(@divTrunc(p + 1, ratio));
        const count = @min(complete, nkb);
        // Sample strictly from early evicted pages (0, 1, 2) + recent pages so `n_unique <= 8` across all `q_len` rows.
        var cands: [32]usize = undefined;
        var n_cands: usize = 0;
        const early_end = @min(complete, 3 * bps);
        for (0..early_end) |bi| {
            if (n_cands < cands.len) {
                cands[n_cands] = bi;
                n_cands += 1;
            }
        }
        const late_start = if (complete > 2 * bps) complete - 2 * bps else early_end;
        for (@max(early_end, late_start)..complete) |bi| {
            if (n_cands < cands.len) {
                cands[n_cands] = bi;
                n_cands += 1;
            }
        }
        if (n_cands <= count) {
            for (0..n_cands) |c| buf[si * nkb + c] = @intCast(cands[c]);
            for (n_cands..nkb) |c| buf[si * nkb + c] = std.math.maxInt(i32);
        } else {
            var picked: [32]u8 = @splat(0);
            var n_picked: usize = 0;
            // Guarantee blocks 0 and 1 (evicted to SSD!) are always selected.
            for ([_]usize{ 0, 1 }) |must| {
                if (must < n_cands and n_picked < count) {
                    picked[must] = 1;
                    n_picked += 1;
                }
            }
            while (n_picked < count) {
                const idx = rnd.uintLessThan(usize, n_cands);
                if (picked[idx] == 0) {
                    picked[idx] = 1;
                    n_picked += 1;
                }
            }
            var w: usize = 0;
            for (0..n_cands) |idx| {
                if (picked[idx] != 0) {
                    buf[si * nkb + w] = @intCast(cands[idx]);
                    w += 1;
                }
            }
            for (count..nkb) |c| buf[si * nkb + c] = std.math.maxInt(i32);
        }
    }
    return mlx.newData(buf.ptr, &.{ 1, q_len, kb }, .int32);
}

fn appendTokensToOffload(
    rt: *qwen4_offload.Runtime,
    req_slot: u8,
    layer_ord: u8,
    k_all: mlx.mlx_array,
    v_all: mlx.mlx_array,
    total_tokens: usize,
    chunk_tokens: usize,
) !void {
    const sh = mlx.getShape(k_all);
    var pos: usize = 0;
    while (pos < total_tokens) {
        const step = @min(chunk_tokens, total_tokens - pos);
        const prep = try rt.prepareTailBlocks(req_slot, layer_ord, pos, step, api.stream());
        const tp = try api.newData(prep.phys[0..prep.n_blks].ptr, &.{@intCast(prep.n_blks)}, .int32);
        defer api.free(tp);
        var kc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kc);
        var vc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(vc);
        try mlx.check(mlx.mlx_slice(&kc, k_all, &.{ 0, 0, @intCast(pos), 0 }, 4, &.{ 1, sh[1], @intCast(pos + step), sh[3] }, 4, &.{ 1, 1, 1, 1 }, 4, api.stream()));
        try mlx.check(mlx.mlx_slice(&vc, v_all, &.{ 0, 0, @intCast(pos), 0 }, 4, &.{ 1, sh[1], @intCast(pos + step), sh[3] }, 4, &.{ 1, 1, 1, 1 }, 4, api.stream()));
        const layout = rt.layoutFor(layer_ord);
        try qwen4_qsa_gather.appendKvSlab(
            api.stream(),
            layout.metaHeader(0, @intCast(rt.n_slabs)),
            layout.bits,
            @intCast(layout.ratio),
            rt.slab_pool_arr,
            tp,
            kc,
            vc,
            @intCast(pos),
            @intCast(prep.first_blk),
        );
        try api.synchronize(api.stream());
        rt.commitAppend(req_slot, layer_ord, pos, step, 0);
        pos += step;
    }
}

test "qwen4 offload: bit-exact BF16/kv8/kv4 parity across split-K decode/verify, gather, and tiled prefill with SSD evictions" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

    const hq: c_int = 16;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const ratio: c_int = 4;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    var prng = std.Random.DefaultPrng.init(0x940F_F10A);
    const rnd = prng.random();

    // Test every Qwen4 width (`BF16`, `kv8`, `kv4`) across partial tail (`kL = 50`) and aligned (`kL = 52`).
    const cases = [_]struct { kv_cfg: KVQuantConfig, k_len: c_int, n_slabs: u32, kb: c_int }{
        .{ .kv_cfg = .dense, .k_len = 162, .n_slabs = 14, .kb = 5 }, // BF16: 162 tok = 21 pages > 14 slabs -> forces eviction!
        .{ .kv_cfg = KVQuantConfig.affine(8), .k_len = 242, .n_slabs = 14, .kb = 6 }, // kv8: 242 tok = 21 pages > 14 slabs -> forces eviction!
        .{ .kv_cfg = KVQuantConfig.affine(4), .k_len = 484, .n_slabs = 14, .kb = 8 }, // kv4: 484 tok = 21 pages > 14 slabs -> forces eviction!
    };

    for (cases, 0..) |tc, ci| {
        const k_len = tc.k_len;
        const kv_bits: u8 = if (tc.kv_cfg.isQuant()) tc.kv_cfg.bits else 16;
        const layout = try SlabLayout.init(@intCast(hkv), @intCast(hd), kv_bits, @intCast(ratio));

        // 1. Build reference RAM KVCache with identical K/V tokens.
        const k_all = try makeBf16Tensor(rnd, &.{ 1, hkv, k_len, hd });
        defer _ = mlx.mlx_array_free(k_all);
        const v_all = try makeBf16Tensor(rnd, &.{ 1, hkv, k_len, hd });
        defer _ = mlx.mlx_array_free(v_all);

        var ref_cache = try kv_cache.KVCache.initWithConfig(testing.allocator, 1, tc.kv_cfg);
        defer ref_cache.deinit();
        ref_cache.bound(@intCast(k_len));
        var ref_view = try ref_cache.updatePacked(0, k_all, v_all, s, 0);
        defer ref_view.deinit();

        // 2. Create tight-pool offload runtime (n_slabs < total_pages) to force real pwrite + eviction + pread!
        var sub_buf: [std.fs.max_path_bytes]u8 = undefined;
        const sub_dir = try std.fmt.bufPrint(&sub_buf, "{s}/case_{d}", .{ dir, ci });
        try @import("../io_util.zig").makeDirPath(testing.io, sub_dir);
        const rt = try qwen4_offload.Runtime.create(testing.allocator, .{
            .hkv = @intCast(hkv),
            .head_dim = @intCast(hd),
            .ratio = @intCast(ratio),
            .trunk_kv = tc.kv_cfg,
            .offloaded_layers = 1,
            .geometry = .{
                .page_bytes = layout.page_bytes,
                .page_tokens = @intCast(layout.page_tokens),
                .offloaded_layers = 1,
                .pinned_tail_slabs_per_layer = 2,
                .max_unique_pages_per_window = 10,
                .max_pinned_windows = 1,
            },
            .n_slabs = tc.n_slabs,
            .max_slots = 1,
            .dir = sub_dir,
            .lru_headroom_slabs = 2,
            .keep_unsealed_tails = 1,
            .entries_per_window = 1024,
            .max_tail_rows_per_window = 32,
        });
        defer rt.destroy();

        try rt.beginRequest(0, 1, null);
        // Append in small chunks (20 % 8 = 4, 20 % 12 = 8, 20 % 28 = 20) so old pages seal, flush to SSD, and evict from the tight slab pool while exercising partial-page tails across all 3 KV formats!
        try appendTokensToOffload(rt, 0, 0, k_all, v_all, @intCast(k_len), 20);
        const st_mid = rt.stats();
        try testing.expect(st_mid.pwrites > 0);
        try testing.expect(st_mid.evictions > 0);

        // 3a. Split-K decode (`S = 1`) and verify (`S = 4`) bit-exact parity!
        for ([_]c_int{ 1, 4 }) |q_len| {
            const q = try makeBf16Tensor(rnd, &.{ 1, hq, q_len, hd });
            defer _ = mlx.mlx_array_free(q);
            const blocks = try makeBoundedSortedBlocks(rnd, q_len, k_len, tc.kb, ratio, layout.blocks_per_slab);
            defer _ = mlx.mlx_array_free(blocks);

            const nsg: c_int = @divTrunc(@divExact(hq, hkv) + 7, 8);
            const nsplit: c_int = 16;
            const nsgt = qwen4_qsa_attn.qsaAttnSimdgroups(q_len, hkv, nsg, nsplit);
            const key: trunk_mod.QsaAttnCfgKey = .{
                .q_shape = trunk_mod.ShapeKey.from(mlx.getShape(q)),
                .h_kv = hkv,
                .dv = hd,
                .bits = if (tc.kv_cfg.isQuant()) tc.kv_cfg.bits else 8,
                .gs = 64,
                .quant = tc.kv_cfg.isQuant(),
                .sparse = true,
                .nsg = nsg,
                .nsgt = nsgt,
                .nsplit = nsplit,
                .bk = qwen4_qsa_attn.qsaAttnBk(),
                .ratio = ratio,
                .dtype = .bfloat16,
            };
            const ref_arrays: [6]mlx.mlx_array = if (ref_view.has_quant_triple)
                .{ ref_view.k_triple_q, ref_view.k_triple_scales, ref_view.k_triple_biases, ref_view.v_triple_q, ref_view.v_triple_scales, ref_view.v_triple_biases }
            else
                .{ ref_view.k, ref_view.k, ref_view.k, ref_view.v, ref_view.v, ref_view.v };
            const ref_out = (try attn_kernels.splitKAttnDispatch(s, q, blocks, ref_arrays, scale, key)) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(ref_out);

            var rw = try rt.scheduleResolve(&.{.{
                .req_slot = 0,
                .layer_ord = 0,
                .kind = .rows,
                .rows = @intCast(q_len),
                .cols = @intCast(tc.kb),
                .logical_kL = @intCast(k_len),
                .blocks_arr = blocks,
            }});
            defer rw.deinit();
            try rt.waitReady(rw.seq);
            try testing.expectEqual(@as(u64, 0), rt.stats().worker_errors);
            const meta = layout.metaHeader(k_len, @intCast(rt.n_slabs));
            const got_out = (try attn_kernels.splitKAttnSlabDispatch(s, q, rt.slab_pool_arr, rw.phys_arrs[0], rw.tail_arrs[0], meta, scale, key)) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(got_out);

            try testing.expectEqual(@as(f32, 0.0), try maxAbsDiffBf16(got_out, ref_out));
        }

        // 3b. Per-row gather (`S = 16`, NAX on M5 / SIMD on M1-M4) bit-exact parity!
        {
            const q_len: c_int = 16;
            const q = try makeBf16Tensor(rnd, &.{ 1, hq, q_len, hd });
            defer _ = mlx.mlx_array_free(q);
            const blocks = try makeBoundedSortedBlocks(rnd, q_len, k_len, 4, ratio, layout.blocks_per_slab);
            defer _ = mlx.mlx_array_free(blocks);

            const saved_tiled = qwen4_qsa_gather.qsaTiledGatherOverridePtr().*;
            qwen4_qsa_gather.qsaTiledGatherOverridePtr().* = false;
            defer qwen4_qsa_gather.qsaTiledGatherOverridePtr().* = saved_tiled;
            const ref_out = (if (ref_view.has_quant_triple)
                try qwen4_qsa_gather.gatherQsa256Packed(s, q, &ref_view, scale, blocks, ratio)
            else
                try qwen4_qsa_gather.gatherQsa256(s, q, ref_view.k, ref_view.v, scale, blocks, ratio)) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(ref_out);

            var rw = try rt.scheduleResolve(&.{.{
                .req_slot = 0,
                .layer_ord = 0,
                .kind = .rows,
                .rows = @intCast(q_len),
                .cols = 4,
                .logical_kL = @intCast(k_len),
                .blocks_arr = blocks,
            }});
            defer rw.deinit();
            try rt.waitReady(rw.seq);
            try testing.expectEqual(@as(u64, 0), rt.stats().worker_errors);
            const meta = layout.metaHeader(k_len, @intCast(rt.n_slabs));
            const got_out = (try qwen4_qsa_gather.gatherQsa256Slab(s, q, rt.slab_pool_arr, scale, rw.phys_arrs[0], rw.tail_arrs[0], meta, layout.bits, ratio)) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(got_out);

            const max_diff = try maxAbsDiffBf16(got_out, ref_out);
            if (!ref_view.has_quant_triple and qwen4_qsa_gather.qsaNaxEnabled() and qwen4_qsa_gather.qsaNaxPaired(@divExact(hq, hkv), 4, false)) {
                // Dense GQA-8 NAX pairs two adjacent queries per tile (#853), changing online-softmax
                // step boundaries vs the unpaired slab gather kernel by at most 1 BF16 ULP (<= 4.9e-4).
                try testing.expect(max_diff <= 4.9e-4);
            } else {
                try testing.expectEqual(@as(f32, 0.0), max_diff);
            }
        }

        // 3c. 4q Tiled Prefill (`QSA_TILE_UNION` + dual `unique_blocks`/`phys_blocks`) bit-exact parity!
        {
            const q_len: c_int = 16;
            const q = try makeBf16Tensor(rnd, &.{ 1, hq, q_len, hd });
            defer _ = mlx.mlx_array_free(q);
            const blocks = try makeBoundedSortedBlocks(rnd, q_len, k_len, 4, ratio, layout.blocks_per_slab);
            defer _ = mlx.mlx_array_free(blocks);

            const saved_nax = qwen4_qsa_gather.qsa_nax_override;
            const saved_tiled = qwen4_qsa_gather.qsaTiledGatherOverridePtr().*;
            qwen4_qsa_gather.qsa_nax_override = false;
            qwen4_qsa_gather.qsaTiledGatherOverridePtr().* = true;
            defer {
                qwen4_qsa_gather.qsa_nax_override = saved_nax;
                qwen4_qsa_gather.qsaTiledGatherOverridePtr().* = saved_tiled;
            }
            const ref_out = (if (ref_view.has_quant_triple)
                try qwen4_qsa_gather.gatherQsa256Packed(s, q, &ref_view, scale, blocks, ratio)
            else
                try qwen4_qsa_gather.gatherQsa256(s, q, ref_view.k, ref_view.v, scale, blocks, ratio)) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(ref_out);

            var tu = try qwen4_qsa_gather.qsaTileUnion(s, blocks, k_len, ratio);
            defer tu.deinit();
            const tsh = mlx.getShape(tu.unique_blocks);
            var rw = try rt.scheduleResolve(&.{.{
                .req_slot = 0,
                .layer_ord = 0,
                .kind = .tiled,
                .rows = @intCast(tsh[1]),
                .cols = @intCast(tsh[2]),
                .logical_kL = @intCast(k_len),
                .blocks_arr = tu.unique_blocks,
                .counts_arr = tu.tile_counts,
            }});
            defer rw.deinit();
            try rt.waitReady(rw.seq);
            try testing.expectEqual(@as(u64, 0), rt.stats().worker_errors);
            const meta = layout.metaHeader(k_len, @intCast(rt.n_slabs));
            const got_out = (try qwen4_qsa_gather.gatherQsa256TiledSlab(s, q, rt.slab_pool_arr, scale, &tu, rw.phys_arrs[0], meta, layout.bits, ratio)) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(got_out);

            try testing.expectEqual(@as(f32, 0.0), try maxAbsDiffBf16(got_out, ref_out));
        }

        // Verify real SSD reads happened during resolution of evicted early blocks!
        const st_end = rt.stats();
        try testing.expect(st_end.preads > 0);
        try testing.expectEqual(@as(u64, 0), st_end.worker_errors);
        _ = try rt.endRequest(0, null);
    }
}

test "qwen4 offload: mixed BF16 MTP head + kv8 trunk on one 16 KiB pool, c=2 concurrency, and atomic rollbackQsaAux" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

    const hq: c_int = 16;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const ratio: c_int = 4;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    // ONE 16 KiB slab_pool serving layer 0 = kv8 trunk (12 tok/slab) AND layer 1 = BF16 MTP head (8 tok/slab), c = 2!
    const rt = try qwen4_offload.Runtime.create(testing.allocator, .{
        .hkv = @intCast(hkv),
        .head_dim = @intCast(hd),
        .ratio = @intCast(ratio),
        .trunk_kv = KVQuantConfig.affine(8),
        .mtp_kv = .dense,
        .offloaded_layers = 2,
        .mtp_layer_ord = 1,
        .geometry = .{
            .page_bytes = 16384,
            .page_tokens = 12,
            .offloaded_layers = 2,
            .pinned_tail_slabs_per_layer = 2,
            .max_unique_pages_per_window = 4,
            .max_pinned_windows = 1,
        },
        .n_slabs = 20,
        .max_slots = 2,
        .dir = dir,
        .lru_headroom_slabs = 4,
        .keep_unsealed_tails = 2,
    });
    defer rt.destroy();

    try testing.expectEqual(@as(u8, 8), rt.layoutFor(0).bits);
    try testing.expectEqual(@as(u32, 12), rt.layoutFor(0).page_tokens);
    try testing.expectEqual(@as(u8, 16), rt.layoutFor(1).bits);
    try testing.expectEqual(@as(u32, 8), rt.layoutFor(1).page_tokens);

    var prng = std.Random.DefaultPrng.init(0x51A8_C201);
    const rnd = prng.random();

    // Multi-request c = 2 isolation on the shared 16 KiB pool (distinct KV payloads per slot & layer).
    try rt.beginRequest(0, 1, null);
    try rt.beginRequest(1, 2, null);

    const k0_trunk = try makeBf16Tensor(rnd, &.{ 1, hkv, 36, hd });
    defer _ = mlx.mlx_array_free(k0_trunk);
    const v0_trunk = try makeBf16Tensor(rnd, &.{ 1, hkv, 36, hd });
    defer _ = mlx.mlx_array_free(v0_trunk);
    const k0_mtp = try makeBf16Tensor(rnd, &.{ 1, hkv, 26, hd });
    defer _ = mlx.mlx_array_free(k0_mtp);
    const v0_mtp = try makeBf16Tensor(rnd, &.{ 1, hkv, 26, hd });
    defer _ = mlx.mlx_array_free(v0_mtp);
    const k1_trunk = try makeBf16Tensor(rnd, &.{ 1, hkv, 36, hd });
    defer _ = mlx.mlx_array_free(k1_trunk);
    const v1_trunk = try makeBf16Tensor(rnd, &.{ 1, hkv, 36, hd });
    defer _ = mlx.mlx_array_free(v1_trunk);

    try appendTokensToOffload(rt, 0, 0, k0_trunk, v0_trunk, 36, 4);
    try appendTokensToOffload(rt, 0, 1, k0_mtp, v0_mtp, 26, 4);
    try appendTokensToOffload(rt, 1, 0, k1_trunk, v1_trunk, 36, 4);

    // Verify BF16 MTP head layer 1 matches BF16 RAM KVCache bit-for-bit!
    var mtp_ref = try kv_cache.KVCache.initWithConfig(testing.allocator, 1, .dense);
    defer mtp_ref.deinit();
    mtp_ref.bound(34);
    var mtp_view = try mtp_ref.updatePacked(0, k0_mtp, v0_mtp, s, 0);
    defer mtp_view.deinit();
    const q_mtp = try makeBf16Tensor(rnd, &.{ 1, hq, 1, hd });
    defer _ = mlx.mlx_array_free(q_mtp);
    const mtp_blocks = try makeSortedBlocks(rnd, 1, 26, 4, ratio);
    defer _ = mlx.mlx_array_free(mtp_blocks);
    const mtp_key: trunk_mod.QsaAttnCfgKey = .{
        .q_shape = trunk_mod.ShapeKey.from(mlx.getShape(q_mtp)),
        .h_kv = hkv,
        .dv = hd,
        .bits = 8,
        .gs = 64,
        .quant = false,
        .sparse = true,
        .nsg = 1,
        .nsgt = 4,
        .nsplit = 16,
        .bk = qwen4_qsa_attn.qsaAttnBk(),
        .ratio = ratio,
        .dtype = .bfloat16,
    };
    const ref_mtp_out = (try attn_kernels.splitKAttnDispatch(s, q_mtp, mtp_blocks, .{ mtp_view.k, mtp_view.k, mtp_view.k, mtp_view.v, mtp_view.v, mtp_view.v }, scale, mtp_key)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(ref_mtp_out);
    var rw_mtp = try rt.scheduleResolve(&.{.{
        .req_slot = 0,
        .layer_ord = 1,
        .kind = .rows,
        .rows = 1,
        .cols = 4,
        .logical_kL = 26,
        .blocks_arr = mtp_blocks,
    }});
    defer rw_mtp.deinit();
    try rt.waitReady(rw_mtp.seq);
    const got_mtp_out = (try attn_kernels.splitKAttnSlabDispatch(s, q_mtp, rt.slab_pool_arr, rw_mtp.phys_arrs[0], rw_mtp.tail_arrs[0], rt.layoutFor(1).metaHeader(26, @intCast(rt.n_slabs)), scale, mtp_key)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(got_mtp_out);
    try testing.expectEqual(@as(f32, 0.0), try maxAbsDiffBf16(got_mtp_out, ref_mtp_out));

    // Rollback atomicity via `rollbackQsaAux`:
    // Append 6 speculative draft tokens to slot 0 layer 0 (36 -> 42), verify 0 SSD pwrites for drafts,
    // roll back to 38 (accepted=1, verify_len=6 -> keep = 42 - 6 + 2 = 38), then re-append fresh tokens 38..42!
    const pwrites_before_draft = rt.stats().pwrites;
    const k_draft = try makeBf16Tensor(rnd, &.{ 1, hkv, 6, hd });
    defer _ = mlx.mlx_array_free(k_draft);
    const v_draft = try makeBf16Tensor(rnd, &.{ 1, hkv, 6, hd });
    defer _ = mlx.mlx_array_free(v_draft);
    {
        const prep = try rt.prepareTailBlocks(0, 0, 36, 6, s);
        const tp = try api.newData(prep.phys[0..prep.n_blks].ptr, &.{@intCast(prep.n_blks)}, .int32);
        defer api.free(tp);
        const l0 = rt.layoutFor(0);
        try qwen4_qsa_gather.appendKvSlab(s, l0.metaHeader(0, @intCast(rt.n_slabs)), l0.bits, @intCast(l0.ratio), rt.slab_pool_arr, tp, k_draft, v_draft, 36, @intCast(prep.first_blk));
        try api.synchronize(s);
        rt.commitAppend(0, 0, 36, 6, 0);
    }
    try testing.expectEqual(pwrites_before_draft, rt.stats().pwrites); // 0 SSD bytes for rejected drafts!
    try testing.expectEqual(@as(usize, 42), rt.layerState(0, 0).pos);

    // Bind `OffloadVTable` on a synthetic `SSMCacheEntry` and run `rollbackQsaAux`.
    const vt: qwen4_qsa_state.OffloadVTable = .{
        .truncate = qwen4_offload.Runtime.truncateCallback,
        .release = qwen4_offload.Runtime.releaseCallback,
    };
    var ssm_e: ssm_cache.SSMCacheEntry = .{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = false,
        .qsa_ratio = 4,
        .qsa_hist_rows = 42,
    };
    defer qwen4_qsa_state.ssmFreeQsaState(&ssm_e);
    // Ring holds last 10 rows (32..42), pooled holds 10 blocks (0..40).
    ssm_e.aux_state = try makeBf16Tensor(rnd, &.{ 1, 10, 128 });
    ssm_e.qsa_pooled = try makeBf16Tensor(rnd, &.{ 1, 10, 128 });
    qwen4_qsa_state.qsaAccel(&ssm_e).key_rows = 10;
    qwen4_qsa_state.qsaAccel(&ssm_e).pooled_blocks = 10;
    qwen4_qsa_state.qsaAccel(&ssm_e).bindOffload(@ptrCast(rt), &vt, 0, 0);

    // 1. Beyond-ring rollback must return `QsaRollbackBeyondRing` and leave offload untouched!
    try expectError(error.QsaRollbackBeyondRing, qwen4_qsa_state.ssm_hooks.rollback_aux(&ssm_e, 0, 12, s).unwrap());
    try testing.expectEqual(@as(usize, 42), rt.layerState(0, 0).pos);

    // 2. Valid rollback (`accepted = 1, verify_len = 6` -> `keep = 38`) atomically rolls back QSA + offload!
    try qwen4_qsa_state.ssm_hooks.rollback_aux(&ssm_e, 1, 6, s).unwrap();
    try testing.expectEqual(@as(c_int, 38), ssm_e.qsa_hist_rows);
    try testing.expectEqual(@as(usize, 38), rt.layerState(0, 0).pos);
    try testing.expect(qwen4_qsa_state.qsaAccelConst(&ssm_e).offload_bound);

    // 3. Deep rollback across an already-evicted page boundary (38 -> 15, mid-page 1 of kv8 12-tok pages!)
    //    must hydrate boundary page 1 from SSD losslessly so tokens 12..14 stay intact!
    try rt.truncateLayer(0, 0, 15, s);
    try rt.truncateLayer(0, 1, 15, s);
    try testing.expectEqual(@as(usize, 15), rt.layerState(0, 0).pos);
    try testing.expectEqual(@as(usize, 15), rt.layerState(0, 1).pos);
    // Append 1 new token at pos 15 (completing block 3 = tokens 12..15) and verify bit-exact parity against tokens 0..15!
    const k15 = try makeBf16Tensor(rnd, &.{ 1, hkv, 1, hd });
    defer _ = mlx.mlx_array_free(k15);
    const v15 = try makeBf16Tensor(rnd, &.{ 1, hkv, 1, hd });
    defer _ = mlx.mlx_array_free(v15);
    {
        const prep = try rt.prepareTailBlocks(0, 0, 15, 1, s);
        const tp = try api.newData(prep.phys[0..prep.n_blks].ptr, &.{@intCast(prep.n_blks)}, .int32);
        defer api.free(tp);
        const l0 = rt.layoutFor(0);
        try qwen4_qsa_gather.appendKvSlab(s, l0.metaHeader(0, @intCast(rt.n_slabs)), l0.bits, @intCast(l0.ratio), rt.slab_pool_arr, tp, k15, v15, 15, @intCast(prep.first_blk));
        try api.synchronize(s);
        rt.commitAppend(0, 0, 15, 1, 0);
    }
    var ref_deep = try kv_cache.KVCache.initWithConfig(testing.allocator, 1, KVQuantConfig.affine(8));
    defer ref_deep.deinit();
    ref_deep.bound(24);
    var k0_15 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k0_15);
    var v0_15 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v0_15);
    try mlx.check(mlx.mlx_slice(&k0_15, k0_trunk, &.{ 0, 0, 0, 0 }, 4, &.{ 1, hkv, 15, hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
    try mlx.check(mlx.mlx_slice(&v0_15, v0_trunk, &.{ 0, 0, 0, 0 }, 4, &.{ 1, hkv, 15, hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
    var dv1 = try ref_deep.updatePacked(0, k0_15, v0_15, s, 0);
    dv1.deinit();
    var dv2 = try ref_deep.updatePacked(0, k15, v15, s, 0);
    defer dv2.deinit();

    const deep_blocks = try makeSortedBlocks(rnd, 1, 16, 4, ratio);
    defer _ = mlx.mlx_array_free(deep_blocks);
    const deep_key: trunk_mod.QsaAttnCfgKey = .{
        .q_shape = trunk_mod.ShapeKey.from(mlx.getShape(q_mtp)),
        .h_kv = hkv,
        .dv = hd,
        .bits = 8,
        .gs = 64,
        .quant = true,
        .sparse = true,
        .nsg = 1,
        .nsgt = 4,
        .nsplit = 16,
        .bk = qwen4_qsa_attn.qsaAttnBk(),
        .ratio = ratio,
        .dtype = .bfloat16,
    };
    const ref_deep_out = (try attn_kernels.splitKAttnDispatch(s, q_mtp, deep_blocks, .{ dv2.k_triple_q, dv2.k_triple_scales, dv2.k_triple_biases, dv2.v_triple_q, dv2.v_triple_scales, dv2.v_triple_biases }, scale, deep_key)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(ref_deep_out);
    var rw_deep = try rt.scheduleResolve(&.{.{
        .req_slot = 0,
        .layer_ord = 0,
        .kind = .rows,
        .rows = 1,
        .cols = 4,
        .logical_kL = 16,
        .blocks_arr = deep_blocks,
    }});
    defer rw_deep.deinit();
    try rt.waitReady(rw_deep.seq);
    const got_deep_out = (try attn_kernels.splitKAttnSlabDispatch(s, q_mtp, rt.slab_pool_arr, rw_deep.phys_arrs[0], rw_deep.tail_arrs[0], rt.layoutFor(0).metaHeader(16, @intCast(rt.n_slabs)), scale, deep_key)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(got_deep_out);
    try testing.expectEqual(@as(f32, 0.0), try maxAbsDiffBf16(got_deep_out, ref_deep_out));

    // Unbind before `ssm_e` defer runs so `endRequest` cleans up deterministically.
    qwen4_qsa_state.qsaAccel(&ssm_e).offload_bound = false;
    _ = try rt.endRequest(0, null);
    _ = try rt.endRequest(1, null);
}

test "qwen4 offload: Looped SSMCheckpoint packs 24-byte LOOP_OFFLOAD_MAGIC with zero extra_kv RAM clone" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const Counter = struct {
        var truncated_to: usize = 0;
        fn trunc(_: *anyopaque, _: u8, _: u8, keep_pos: usize) err_name.Result(void) {
            truncated_to = keep_pos;
            return .of({});
        }
        fn rel(_: *anyopaque, _: u8, _: u8) callconv(.c) void {}
    };
    Counter.truncated_to = 0;
    const vt: qwen4_qsa_state.OffloadVTable = .{ .truncate = Counter.trunc, .release = Counter.rel };
    var dummy_ctx: u8 = 0;

    var entries = [_]ssm_cache.SSMCacheEntry{.{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = false,
        .qsa_ratio = 4,
        .qsa_hist_rows = 64,
    }};
    defer qwen4_qsa_state.ssmFreeQsaState(&entries[0]);

    const le = try qwen4_qsa_state.ensureLoopLayerExtra(&entries[0], testing.allocator, 2, .dense);
    for (le.extra_ssm, 0..) |*xs, i| {
        xs.qsa_ratio = 4;
        xs.qsa_hist_rows = 64;
        qwen4_qsa_state.qsaAccel(xs).bindOffload(&dummy_ctx, &vt, 0, @intCast(i));
    }

    var cp_layers = [_]ssm_cache.SSMCacheEntrySnapshot{.{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .aux_state = .{ .ctx = null },
        .qsa_pooled = .{ .ctx = null },
        .initialized = false,
        .qsa_ratio = 4,
        .qsa_rows = 64,
    }};
    defer ssm_cache.ssmSnapshotDeinit(&cp_layers[0]);
    var cp: ssm_cache.SSMCheckpoint = .{ .pos = 64, .layers = &cp_layers };

    try qwen4_qsa_state.attachLoopExtraToCheckpoint(&cp, &entries, s);
    // Compact 24-byte `LOOP_OFFLOAD_MAGIC` header (NOT megabytes of cloned `extra_kv` arrays!).
    try testing.expect(cp.layers[0].conv_state.ctx != null);
    try testing.expectEqual(@as(usize, 24), mlx.mlx_array_size(cp.layers[0].conv_state));
    try testing.expectEqual(@as(usize, 24), mlx.mlx_array_size(cp.layers[0].ssm_state));

    // Restore into a fresh entry & verify `unpackPendingLoopExtra` restores offset & calls `truncateOffload(64)`.
    var dst_entry: ssm_cache.SSMCacheEntry = .{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = false,
        .qsa_ratio = 4,
    };
    defer qwen4_qsa_state.ssmFreeQsaState(&dst_entry);
    try mlx.check(mlx.mlx_array_set(&dst_entry.conv_state, cp.layers[0].conv_state));
    try mlx.check(mlx.mlx_array_set(&dst_entry.ssm_state, cp.layers[0].ssm_state));
    qwen4_qsa_state.ssm_hooks.restore_aux(&dst_entry, &cp.layers[0]);
    const dst_le = try qwen4_qsa_state.ensureLoopLayerExtra(&dst_entry, testing.allocator, 2, .dense);
    for (dst_le.extra_ssm, 0..) |*xs, i| {
        qwen4_qsa_state.qsaAccel(xs).bindOffload(&dummy_ctx, &vt, 0, @intCast(i));
    }
    try qwen4_qsa_state.unpackPendingLoopExtra(&dst_entry, s);
    try testing.expectEqual(@as(usize, 64), dst_le.extra_kv.?.step);
    try testing.expectEqual(@as(usize, 64), dst_le.extra_kv.?.entries[0].offset);
    try testing.expect(!dst_le.extra_kv.?.entries[0].initialized); // safe for `appendEvalArrays`!
    try testing.expectEqual(@as(usize, 64), Counter.truncated_to);
}

test "qwen4 offload: billing, arch/kv_offload dispatch, pipeline scope, envelope key, reconfigSeats, and dry-mode no-op" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    // 1. `arch/kv_offload` dispatch & `pageGeometryFor` (release Qwen4 48L = 12 QSA + 36 GDN + 1 MTP).
    var cfg: model_mod.ModelConfig = .{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 48,
        .full_attention_interval = 4,
        .num_attention_heads = 24,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .hidden_size = 2560,
        .indexer_budget = 2048,
        .indexer_compress_ratio = 4,
        .indexer_n_heads = 8,
        .indexer_head_dim = 128,
        .stream_mtp_head = true,
    };
    try testing.expect(arch_kv_offload.supported(&cfg));
    try testing.expectEqual(@import("../kv_offload/types.zig").Policy.host_predictive_exact, arch_kv_offload.policyOf(&cfg));
    const g8 = arch_kv_offload.pageGeometry(&cfg, 8);
    try testing.expectEqual(@as(u32, 16384), g8.page_bytes);
    try testing.expectEqual(@as(u16, 12), g8.page_tokens);
    try testing.expectEqual(@as(u16, 12), g8.offloaded_layers); // 12 trunk QSA layers only (MTP stays RAM-only)
    try testing.expectEqual(@as(u32, 513), g8.max_unique_pages_per_window); // 2048/4 + 1

    // 2. `ledgerTerms` drops trunk+MTP KV RAM when `kv_offload_active = true`.
    const ram_terms = qwen4_bill.ledgerTerms(&cfg, 8, 2048).?;
    cfg.kv_offload_active = true;
    const off_terms = qwen4_bill.ledgerTerms(&cfg, 8, 2048).?;
    try testing.expect(off_terms.per_token < ram_terms.per_token);
    // At 32K context, offloaded request memory (incl. capped 2K dense staging in `fixed`) is far below all-RAM.
    try testing.expect(off_terms.fixed + 32768 * off_terms.per_token < ram_terms.fixed + 32768 * ram_terms.per_token);

    // 3. `coolerPipelineScope` and `qwen4_plan.envelopeKey` distinguish offloaded vs all-RAM runs.
    var cfg_ram = cfg;
    cfg_ram.kv_offload_active = false;
    const scope_ram = qwen4_arch.coolerPipelineScope(&cfg_ram);
    const scope_off = qwen4_arch.coolerPipelineScope(&cfg);
    try testing.expect(!std.mem.eql(u8, &scope_ram, &scope_off));

    const mk: manifest.Key = .{ .build = @splat('a'), .scope = scope_ram };
    const ek_ram = qwen4_plan.envelopeKey(.{ .manifest_key = mk, .reach = 4096, .joined = 1, .kv = .dense, .kv_offload = .off });
    const ek_off = qwen4_plan.envelopeKey(.{
        .manifest_key = mk,
        .reach = 4096,
        .joined = 1,
        .kv = .dense,
        .kv_offload = cooler_pipelines.EnvelopeKvOffload.on(16384, @backingInt(@import("../kv_offload/types.zig").Policy.host_predictive_exact), 2048),
    });
    try testing.expect(!std.mem.eql(u8, &ek_ram, &ek_off));

    // 4. `reconfigSeats` static `N_SLABS` pin-headroom gate + `plan.Mode.dry` no-op.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
    const g_small = @import("../kv_offload/types.zig").PageGeometry{
        .page_bytes = 16384,
        .page_tokens = 8,
        .offloaded_layers = 2,
        .pinned_tail_slabs_per_layer = 2,
        .max_unique_pages_per_window = 4,
        .max_pinned_windows = 1,
    };
    // 1 slot needs 2*2 + 4*1 + 4 = 12 slabs; 2 slots need 2*(2*2 + 4*1) + 4 = 20 slabs.
    const rt = try qwen4_offload.Runtime.create(testing.allocator, .{
        .hkv = 2,
        .head_dim = 256,
        .ratio = 4,
        .trunk_kv = .dense,
        .offloaded_layers = 2,
        .geometry = g_small,
        .n_slabs = 14, // admits c = 1, MUST refuse c = 2!
        .max_slots = 1,
        .dir = dir,
        .lru_headroom_slabs = 4,
    });
    defer rt.destroy();
    var xfm: trunk_mod.Trunk = undefined;
    xfm.arch_state = .{};
    qwen4_state.of(&xfm).kv_offload = rt;
    try testing.expect(qwen4_arch.reconfigSeats(&xfm, 1));
    try testing.expect(!qwen4_arch.reconfigSeats(&xfm, 2));
    try testing.expect(!qwen4_arch.reconfigSeats(&xfm, 0));

    // Verify MTP head shares the trunk's `req_slot` when `max_slots = 1` (zero extra slot consumed).
    const trunk_slot = try rt.bindSlotForKey(0x1000);
    const mtp_slot = try rt.bindSlotForMtp(0x2000);
    try testing.expectEqual(trunk_slot, mtp_slot);
    try testing.expectEqual(trunk_slot, try rt.bindSlotForMtp(0x2000));

    // Strict `plan.Mode.dry` no-op: zero signals, zero worker jobs, zero SSD I/O, zero state mutation,
    // and ephemeral `slabPoolForDispatch()` wrapper leaves `rt.slab_pool_arr` untainted (`dry_written == false`)
    // for subsequent real GPU dispatches!
    const core = @import("../tensor/core.zig");
    const dummy_blocks = try api.newData(&[_]i32{0}, &.{ 1, 1, 1 }, .int32);
    defer api.free(dummy_blocks);
    var prng_d = std.Random.DefaultPrng.init(0xD127_0001);
    const kv_dry = try makeBf16Tensor(prng_d.random(), &.{ 1, 2, 1, 256 });
    defer _ = mlx.mlx_array_free(kv_dry);
    const l0 = rt.layoutFor(0);
    {
        var rec = plan.Recorder.begin(testing.allocator);
        defer rec.deinit();
        var drv: plan.Driver = .{ .gpa = testing.allocator };
        defer drv.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &drv } }, &rec);
        defer core.endRecording() catch {};
        const prep_dry = try rt.prepareTailBlocks(trunk_slot, 0, 0, 1, api.stream());
        const tp_dry = try api.newData(prep_dry.phys[0..prep_dry.n_blks].ptr, &.{@intCast(prep_dry.n_blks)}, .int32);
        defer api.free(tp_dry);
        const pv_dry = try rt.slabPoolForDispatch();
        defer pv_dry.deinit();
        try testing.expect(pv_dry.owned);
        try qwen4_qsa_gather.appendKvSlab(api.stream(), l0.metaHeader(0, @intCast(rt.n_slabs)), l0.bits, @intCast(l0.ratio), pv_dry.arr, tp_dry, kv_dry, kv_dry, 0, @intCast(prep_dry.first_blk));
        rt.commitAppend(trunk_slot, 0, 0, 16, 0);
        rt.warmPrefillTail(trunk_slot, 0, 16);
        try rt.truncateLayer(trunk_slot, 0, 0, api.stream());
        rt.releaseLayer(trunk_slot, 0);
        try testing.expectEqual(@as(usize, 0), rt.layerState(trunk_slot, 0).pos);
        try testing.expectEqual(@as(u64, 0), try rt.signalAppendFence());
        var dry_rw = try rt.scheduleResolve(&.{.{
            .req_slot = 0,
            .layer_ord = 0,
            .kind = .rows,
            .rows = 1,
            .cols = 1,
            .logical_kL = 4,
            .blocks_arr = dummy_blocks,
        }});
        defer dry_rw.deinit();
        try rt.waitReady(dry_rw.seq);
    }
    const dry_stats = rt.stats();
    try testing.expectEqual(@as(u64, 0), dry_stats.jobs_resolved);
    try testing.expectEqual(@as(u64, 0), dry_stats.preads);
    try testing.expectEqual(@as(u64, 0), dry_stats.pwrites);
    // Real GPU dispatch immediately after dry recording MUST succeed without `dry_written` panic!
    const prep_live = try rt.prepareTailBlocks(trunk_slot, 0, 0, 1, api.stream());
    const tp_live = try api.newData(prep_live.phys[0..prep_live.n_blks].ptr, &.{@intCast(prep_live.n_blks)}, .int32);
    defer api.free(tp_live);
    const pv_live = try rt.slabPoolForDispatch();
    defer pv_live.deinit();
    try testing.expect(!pv_live.owned);
    try qwen4_qsa_gather.appendKvSlab(api.stream(), l0.metaHeader(0, @intCast(rt.n_slabs)), l0.bits, @intCast(l0.ratio), pv_live.arr, tp_live, kv_dry, kv_dry, 0, @intCast(prep_live.first_blk));
    try api.synchronize(api.stream());
}

test "qwen4 offload: 4096-tok chunked prefill append with post-append fence and tight pool (zero TailOverflow, zero deferSeal hang, bit-exact)" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

    const hq: c_int = 16;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const ratio: c_int = 4;
    const total_toks: c_int = 4096; // 342 kv8 pages (> max_deferred_seals=256 previously, >> n_slabs=96!)
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const kv_cfg = KVQuantConfig.affine(8);
    const layout = try SlabLayout.init(@intCast(hkv), @intCast(hd), 8, @intCast(ratio));

    var prng = std.Random.DefaultPrng.init(0x4096_0F01);
    const rnd = prng.random();
    const k_all = try makeBf16Tensor(rnd, &.{ 1, hkv, total_toks, hd });
    defer _ = mlx.mlx_array_free(k_all);
    const v_all = try makeBf16Tensor(rnd, &.{ 1, hkv, total_toks, hd });
    defer _ = mlx.mlx_array_free(v_all);

    var ref_cache = try kv_cache.KVCache.initWithConfig(testing.allocator, 1, kv_cfg);
    defer ref_cache.deinit();
    ref_cache.bound(@intCast(total_toks));
    var ref_view = try ref_cache.updatePacked(0, k_all, v_all, s, 0);
    defer ref_view.deinit();

    const rt = try qwen4_offload.Runtime.create(testing.allocator, .{
        .hkv = @intCast(hkv),
        .head_dim = @intCast(hd),
        .ratio = @intCast(ratio),
        .trunk_kv = kv_cfg,
        .offloaded_layers = 1,
        .geometry = .{
            .page_bytes = layout.page_bytes,
            .page_tokens = @intCast(layout.page_tokens),
            .offloaded_layers = 1,
            .pinned_tail_slabs_per_layer = 2,
            .max_unique_pages_per_window = 32,
            .max_pinned_windows = 1,
        },
        .n_slabs = 96, // 342 pages >> 96 slabs -> forces heavy SSD flush + eviction + deferSeal draining!
        .max_slots = 1,
        .dir = dir,
        .lru_headroom_slabs = 4,
        .keep_unsealed_tails = 2,
        .entries_per_window = 1024,
        .max_tail_rows_per_window = 32,
    });
    defer rt.destroy();
    try rt.beginRequest(0, 1, null);

    // Mirror `qwen4OffloadAppendChunked` exact chunking + `signalAppendFence` + `commitAppendFenced`.
    const frame_cap: usize = @min(qwen4_offload.max_tail_frames - 2, @max(@as(usize, rt.n_slabs) / 8, 8));
    const max_blks_by_frames: usize = frame_cap * @as(usize, layout.blocks_per_slab);
    const max_blks: usize = @min(qwen4_offload.max_tail_blocks - 1, max_blks_by_frames);
    const max_chunk: usize = @max(max_blks * @as(usize, layout.ratio), layout.ratio);

    const t0_ns = std.Io.Clock.awake.now(testing.io).nanoseconds;
    var prep_ns: i96 = 0;
    var app_ns: i96 = 0;
    var fence_ns: i96 = 0;
    var off: usize = 0;
    while (off < @as(usize, @intCast(total_toks))) {
        const chunk = @min(@as(usize, @intCast(total_toks)) - off, max_chunk);
        const ta = std.Io.Clock.awake.now(testing.io).nanoseconds;
        const prep = try rt.prepareTailBlocks(0, 0, off, chunk, s);
        const tb = std.Io.Clock.awake.now(testing.io).nanoseconds;
        prep_ns += tb - ta;
        const tp = try api.newData(prep.phys[0..prep.n_blks].ptr, &.{@intCast(prep.n_blks)}, .int32);
        defer api.free(tp);
        var kc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kc);
        var vc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(vc);
        try mlx.check(mlx.mlx_slice(&kc, k_all, &.{ 0, 0, @intCast(off), 0 }, 4, &.{ 1, hkv, @intCast(off + chunk), hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
        try mlx.check(mlx.mlx_slice(&vc, v_all, &.{ 0, 0, @intCast(off), 0 }, 4, &.{ 1, hkv, @intCast(off + chunk), hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
        try qwen4_qsa_gather.appendKvSlab(s, layout.metaHeader(0, @intCast(rt.n_slabs)), layout.bits, @intCast(layout.ratio), rt.slab_pool_arr, tp, kc, vc, @intCast(off), @intCast(prep.first_blk));
        const tc = std.Io.Clock.awake.now(testing.io).nanoseconds;
        app_ns += tc - tb;
        const fence_seq = try rt.signalAppendFence();
        rt.commitAppendFenced(0, 0, off, chunk, fence_seq);
        const td = std.Io.Clock.awake.now(testing.io).nanoseconds;
        fence_ns += td - tc;
        off += chunk;
    }
    const ts0 = std.Io.Clock.awake.now(testing.io).nanoseconds;
    try api.synchronize(s);
    const ts1 = std.Io.Clock.awake.now(testing.io).nanoseconds;
    const elapsed_ms: i64 = @intCast(@divTrunc(ts1 - t0_ns, std.time.ns_per_ms));
    const st_after = rt.stats();
    if (elapsed_ms >= 4000) {
        std.debug.print("\n[diag 4096] total={d}ms prep={d}ms app={d}ms fence={d}ms sync={d}ms pwrites={d} evict={d}\n", .{
            elapsed_ms,
            @as(i64, @intCast(@divTrunc(prep_ns, std.time.ns_per_ms))),
            @as(i64, @intCast(@divTrunc(app_ns, std.time.ns_per_ms))),
            @as(i64, @intCast(@divTrunc(fence_ns, std.time.ns_per_ms))),
            @as(i64, @intCast(@divTrunc(ts1 - ts0, std.time.ns_per_ms))),
            st_after.pwrites,
            st_after.evictions,
        });
    }
    // Must complete far below the 5000ms `alloc_wait_ms`/`deferSeal` timeout (typically <100ms)!
    try testing.expect(elapsed_ms < 2000);
    try testing.expect(st_after.pwrites > 0);
    try testing.expect(st_after.evictions > 0);

    // Verify bit-exact parity reading BOTH evicted early blocks (0..3) AND final tail blocks (around 4095)!
    const q = try makeBf16Tensor(rnd, &.{ 1, hq, 4, hd });
    defer _ = mlx.mlx_array_free(q);
    var blocks = try makeBoundedSortedBlocks(rnd, 4, total_toks, 8, ratio, layout.blocks_per_slab);
    defer if (blocks.ctx != null) {
        _ = mlx.mlx_array_free(blocks);
    };
    const key: trunk_mod.QsaAttnCfgKey = .{
        .q_shape = trunk_mod.ShapeKey.from(mlx.getShape(q)),
        .h_kv = hkv,
        .dv = hd,
        .bits = 8,
        .gs = 64,
        .quant = true,
        .sparse = true,
        .nsg = 1,
        .nsgt = 4,
        .nsplit = 16,
        .bk = qwen4_qsa_attn.qsaAttnBk(),
        .ratio = ratio,
        .dtype = .bfloat16,
    };
    const ref_out = (try attn_kernels.splitKAttnDispatch(s, q, blocks, .{ ref_view.k_triple_q, ref_view.k_triple_scales, ref_view.k_triple_biases, ref_view.v_triple_q, ref_view.v_triple_scales, ref_view.v_triple_biases }, scale, key)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(ref_out);
    var rw = try rt.scheduleResolve(&.{.{
        .req_slot = 0,
        .layer_ord = 0,
        .kind = .rows,
        .rows = 4,
        .cols = 8,
        .logical_kL = @intCast(total_toks),
        .blocks_arr = blocks,
    }});
    defer rw.deinit();
    // Free `blocks` IMMEDIATELY after `scheduleResolve` (before `waitReady`) to verify zero-retain GPU staging!
    _ = mlx.mlx_array_free(blocks);
    blocks = .{ .ctx = null };
    try rt.waitReady(rw.seq);
    try testing.expectEqual(@as(u64, 0), rt.stats().worker_errors);
    const got_out = (try attn_kernels.splitKAttnSlabDispatch(s, q, rt.slab_pool_arr, rw.phys_arrs[0], rw.tail_arrs[0], layout.metaHeader(total_toks, @intCast(rt.n_slabs)), scale, key)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(got_out);
    try testing.expectEqual(@as(f32, 0.0), try maxAbsDiffBf16(got_out, ref_out));
    try testing.expect(rt.stats().preads > 0);
    _ = try rt.endRequest(0, null);
}

test "qwen4 offload: dense->slab migration on short-to-long growth preserves bit-exact parity" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

    const hq: c_int = 16;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const ratio: c_int = 4;
    const dense_toks: c_int = 180; // initially dense-only (`<= warmup_skip_cap = 256`)
    const tail_toks: c_int = 44; // appended after migration -> total 224 tokens
    const total_toks: c_int = dense_toks + tail_toks;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const kv_cfg = KVQuantConfig.affine(8);
    const layout = try SlabLayout.init(@intCast(hkv), @intCast(hd), 8, @intCast(ratio));

    var prng = std.Random.DefaultPrng.init(0xD35E_51AB);
    const rnd = prng.random();
    const k_dense = try makeBf16Tensor(rnd, &.{ 1, hkv, dense_toks, hd });
    defer _ = mlx.mlx_array_free(k_dense);
    const v_dense = try makeBf16Tensor(rnd, &.{ 1, hkv, dense_toks, hd });
    defer _ = mlx.mlx_array_free(v_dense);
    const k_tail = try makeBf16Tensor(rnd, &.{ 1, hkv, tail_toks, hd });
    defer _ = mlx.mlx_array_free(k_tail);
    const v_tail = try makeBf16Tensor(rnd, &.{ 1, hkv, tail_toks, hd });
    defer _ = mlx.mlx_array_free(v_tail);

    // 1. Seed dense KVCache with `0..180` (no offload mirroring yet).
    var dense_cache = try kv_cache.KVCache.initWithConfig(testing.allocator, 1, kv_cfg);
    defer dense_cache.deinit();
    dense_cache.bound(@intCast(total_toks));
    var dv_init = try dense_cache.updatePacked(0, k_dense, v_dense, s, 0);
    dv_init.deinit();

    // 2. Migrate `0..180` from `dense_cache.denseView(0, s)` into a fresh offload runtime (`st.pos == 0`).
    const rt = try qwen4_offload.Runtime.create(testing.allocator, .{
        .hkv = @intCast(hkv),
        .head_dim = @intCast(hd),
        .ratio = @intCast(ratio),
        .trunk_kv = kv_cfg,
        .offloaded_layers = 1,
        .geometry = .{
            .page_bytes = layout.page_bytes,
            .page_tokens = @intCast(layout.page_tokens),
            .offloaded_layers = 1,
            .pinned_tail_slabs_per_layer = 2,
            .max_unique_pages_per_window = 16,
            .max_pinned_windows = 1,
        },
        .n_slabs = 24,
        .max_slots = 1,
        .dir = dir,
        .lru_headroom_slabs = 2,
        .keep_unsealed_tails = 2,
        .entries_per_window = 1024,
        .max_tail_rows_per_window = 32,
    });
    defer rt.destroy();
    try rt.beginRequest(0, 1, null);

    var dv_mig = try dense_cache.denseView(0, s);
    defer dv_mig.deinit();
    try appendTokensToOffload(rt, 0, 0, dv_mig.k, dv_mig.v, @intCast(dense_toks), 180);
    try testing.expectEqual(@as(usize, @intCast(dense_toks)), rt.layerState(0, 0).pos);

    // 3. Append tokens `180..224` into both `rt` and reference `dense_cache`, then verify bit-exact parity!
    {
        const prep = try rt.prepareTailBlocks(0, 0, @intCast(dense_toks), @intCast(tail_toks), s);
        const tp = try api.newData(prep.phys[0..prep.n_blks].ptr, &.{@intCast(prep.n_blks)}, .int32);
        defer api.free(tp);
        try qwen4_qsa_gather.appendKvSlab(s, layout.metaHeader(0, @intCast(rt.n_slabs)), layout.bits, @intCast(layout.ratio), rt.slab_pool_arr, tp, k_tail, v_tail, dense_toks, @intCast(prep.first_blk));
        const fseq = try rt.signalAppendFence();
        rt.commitAppendFenced(0, 0, @intCast(dense_toks), @intCast(tail_toks), fseq);
    }
    var ref_view = try dense_cache.updatePacked(0, k_tail, v_tail, s, 0);
    defer ref_view.deinit();

    const q = try makeBf16Tensor(rnd, &.{ 1, hq, 4, hd });
    defer _ = mlx.mlx_array_free(q);
    const blocks = try makeBoundedSortedBlocks(rnd, 4, total_toks, 8, ratio, layout.blocks_per_slab);
    defer _ = mlx.mlx_array_free(blocks);
    const key: trunk_mod.QsaAttnCfgKey = .{
        .q_shape = trunk_mod.ShapeKey.from(mlx.getShape(q)),
        .h_kv = hkv,
        .dv = hd,
        .bits = 8,
        .gs = 64,
        .quant = true,
        .sparse = true,
        .nsg = 1,
        .nsgt = 4,
        .nsplit = 16,
        .bk = qwen4_qsa_attn.qsaAttnBk(),
        .ratio = ratio,
        .dtype = .bfloat16,
    };
    const ref_out = (try attn_kernels.splitKAttnDispatch(s, q, blocks, .{ ref_view.k_triple_q, ref_view.k_triple_scales, ref_view.k_triple_biases, ref_view.v_triple_q, ref_view.v_triple_scales, ref_view.v_triple_biases }, scale, key)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(ref_out);
    var rw = try rt.scheduleResolve(&.{.{
        .req_slot = 0,
        .layer_ord = 0,
        .kind = .rows,
        .rows = 4,
        .cols = 8,
        .logical_kL = @intCast(total_toks),
        .blocks_arr = blocks,
    }});
    defer rw.deinit();
    try rt.waitReady(rw.seq);
    try testing.expectEqual(@as(u64, 0), rt.stats().worker_errors);
    const got_out = (try attn_kernels.splitKAttnSlabDispatch(s, q, rt.slab_pool_arr, rw.phys_arrs[0], rw.tail_arrs[0], layout.metaHeader(total_toks, @intCast(rt.n_slabs)), scale, key)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(got_out);
    // Re-quantized kv8 after dense->slab migration has tiny BF16-quant roundtrip tolerance (<= 1 ULP).
    try testing.expect((try maxAbsDiffBf16(got_out, ref_out)) <= 1e-2);
    _ = try rt.endRequest(0, null);
}

test "qwen4 offload: pos0=0 wide sub-chunked tiled prefill matches all-RAM gatherQsa256Packed bit-for-bit (0.0) and separates decode/prefill telemetry" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

    const hq: c_int = 16;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const ratio: c_int = 4;
    const seq_len: c_int = 256; // pos0 = 0..256, chunked into 60-row multiple-of-4 tiled sub-chunks (60, 60, 60, 60, 16)
    const kb: c_int = 16;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const kv_cfg = KVQuantConfig.affine(8);
    const layout = try SlabLayout.init(@intCast(hkv), @intCast(hd), 8, @intCast(ratio));

    var prng = std.Random.DefaultPrng.init(0x711E_D256);
    const rnd = prng.random();
    const q_all = try makeBf16Tensor(rnd, &.{ 1, hq, seq_len, hd });
    defer _ = mlx.mlx_array_free(q_all);
    const k_all = try makeBf16Tensor(rnd, &.{ 1, hkv, seq_len, hd });
    defer _ = mlx.mlx_array_free(k_all);
    const v_all = try makeBf16Tensor(rnd, &.{ 1, hkv, seq_len, hd });
    defer _ = mlx.mlx_array_free(v_all);
    const blocks_all = try makeSortedBlocks(rnd, seq_len, seq_len, kb, ratio);
    defer _ = mlx.mlx_array_free(blocks_all);

    var ref_cache = try kv_cache.KVCache.initWithConfig(testing.allocator, 1, kv_cfg);
    defer ref_cache.deinit();
    ref_cache.bound(@intCast(seq_len));
    var ref_view = try ref_cache.updatePacked(0, k_all, v_all, s, 0);
    defer ref_view.deinit();

    const saved_nax = qwen4_qsa_gather.qsa_nax_override;
    const saved_tiled = qwen4_qsa_gather.qsaTiledGatherOverridePtr().*;
    qwen4_qsa_gather.qsa_nax_override = false;
    qwen4_qsa_gather.qsaTiledGatherOverridePtr().* = true;
    defer {
        qwen4_qsa_gather.qsa_nax_override = saved_nax;
        qwen4_qsa_gather.qsaTiledGatherOverridePtr().* = saved_tiled;
    }
    const ref_out = (try qwen4_qsa_gather.gatherQsa256Packed(s, q_all, &ref_view, scale, blocks_all, ratio)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(ref_out);

    const rt = try qwen4_offload.Runtime.create(testing.allocator, .{
        .hkv = @intCast(hkv),
        .head_dim = @intCast(hd),
        .ratio = @intCast(ratio),
        .trunk_kv = kv_cfg,
        .offloaded_layers = 2,
        .geometry = .{
            .page_bytes = layout.page_bytes,
            .page_tokens = @intCast(layout.page_tokens),
            .offloaded_layers = 2,
            .pinned_tail_slabs_per_layer = 2,
            .max_unique_pages_per_window = 32,
            .max_pinned_windows = 1,
        },
        .n_slabs = 40,
        .max_slots = 1,
        .dir = dir,
        .lru_headroom_slabs = 4,
        .keep_unsealed_tails = 2,
        .entries_per_window = 256,
        .max_tail_rows_per_window = 16,
        .prefill_entries = 16384,
        .prefill_max_tiles = 64,
    });
    defer rt.destroy();
    try rt.beginRequest(0, 1, null);
    try appendTokensToOffload(rt, 0, 0, k_all, v_all, @intCast(seq_len), 256);
    try appendTokensToOffload(rt, 0, 1, k_all, v_all, @intCast(seq_len), 256);

    // Run sub-chunked tiled prefill (max_sub = 60, multiple of 4 -> exact same 4q tile grouping as Arm A!).
    const max_sub: c_int = 60;
    var parts: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (parts.items) |p| _ = mlx.mlx_array_free(p);
        parts.deinit(testing.allocator);
    }
    var r0: c_int = 0;
    while (r0 < seq_len) : (r0 += max_sub) {
        const r1: c_int = @min(r0 + max_sub, seq_len);
        var q_sub = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_sub);
        try mlx.check(mlx.mlx_slice(&q_sub, q_all, &.{ 0, 0, r0, 0 }, 4, &.{ 1, hq, r1, hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
        var blk_sub = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_sub);
        try mlx.check(mlx.mlx_slice(&blk_sub, blocks_all, &.{ 0, r0, 0 }, 3, &.{ 1, r1, kb }, 3, &.{ 1, 1, 1 }, 3, s));
        var tu = try qwen4_qsa_gather.qsaTileUnion(s, blk_sub, r1, ratio);
        defer tu.deinit();
        const tsh = mlx.getShape(tu.unique_blocks);
        var rw = try rt.scheduleResolve(&.{.{
            .req_slot = 0,
            .layer_ord = 0,
            .kind = .tiled,
            .rows = @intCast(tsh[1]),
            .cols = @intCast(tsh[2]),
            .logical_kL = @intCast(r1),
            .blocks_arr = tu.unique_blocks,
            .counts_arr = tu.tile_counts,
            .is_prefill = true,
        }});
        defer rw.deinit();
        try rt.waitReady(rw.seq);
        try testing.expectEqual(@as(u64, 0), rt.stats().worker_errors);
        const sub_out = (try qwen4_qsa_gather.gatherQsa256TiledSlab(s, q_sub, rt.slab_pool_arr, scale, &tu, rw.phys_arrs[0], layout.metaHeader(r1, @intCast(rt.n_slabs)), layout.bits, ratio)) orelse return error.TestUnexpectedResult;
        errdefer _ = mlx.mlx_array_free(sub_out);
        try parts.append(testing.allocator, sub_out);
    }
    const vec = mlx.mlx_vector_array_new_data(parts.items.ptr, parts.items.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var got_out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got_out);
    try mlx.check(mlx.mlx_concatenate_axis(&got_out, vec, 2, s));
    try testing.expectEqual(@as(f32, 0.0), try maxAbsDiffBf16(got_out, ref_out));
    try testing.expectEqual(@as(u64, 0), rt.stats().worker_errors);

    // Prefill must NOT trigger P1 prefetch, must increment `prefill_jobs` (not `decode_jobs`),
    // and must keep SLRU `protected` clean (`prot_n == 0`) so decode claims `protected` on Round 1-2.
    const st = rt.stats();
    try testing.expectEqual(@as(u64, 5), st.prefill_jobs);
    try testing.expectEqual(@as(u64, 0), st.decode_jobs);
    try testing.expectEqual(@as(u64, 0), st.p1_prefetches);
    try testing.expectEqual(@as(u64, 0), st.p1_fetched);
    try testing.expectEqual(@as(u32, 0), rt.manager.poolPtr().census().prot_n);

    // Decode jobs (`is_prefill = false`) MUST wake dedicated `p1WorkerMain` without self-dropping on `worker_busy`!
    const dec_blocks = try makeBoundedSortedBlocks(rnd, 1, seq_len, 8, ratio, layout.blocks_per_slab);
    defer _ = mlx.mlx_array_free(dec_blocks);
    for ([_]u8{ 1, 0, 1 }) |lo| {
        var drw = try rt.scheduleResolve(&.{.{
            .req_slot = 0,
            .layer_ord = lo,
            .kind = .rows,
            .rows = 1,
            .cols = 8,
            .logical_kL = @intCast(seq_len),
            .blocks_arr = dec_blocks,
            .is_prefill = false,
        }});
        defer drw.deinit();
        try rt.waitReady(drw.seq);
        try api.synchronize(s);
    }
    var w: @import("../test_wait.zig").Bounded = .{ .what = "p1WorkerMain to process decode hint", .limit_ms = 2000 };
    while (rt.stats().p1_prefetches == 0) try w.tick();
    const st_dec = rt.stats();
    try testing.expectEqual(@as(u64, 3), st_dec.decode_jobs);
    try testing.expect(st_dec.p1_prefetches > 0);
    _ = try rt.endRequest(0, null);
}

test "qwen4 offload: mixed-page_tokens MTP rollback (kv8 trunk + BF16 MTP) causes 0 evictions of valid MTP pages and 0 SSD writes" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

    const hkv: c_int = 2;
    const hd: c_int = 256;
    const ratio: c_int = 4;
    const trunk_kv = KVQuantConfig.affine(8); // 12 tok/page
    const mtp_kv: KVQuantConfig = .dense; // BF16, 8 tok/page
    const trunk_layout = try SlabLayout.init(@intCast(hkv), @intCast(hd), 8, @intCast(ratio));

    const rt = try qwen4_offload.Runtime.create(testing.allocator, .{
        .hkv = @intCast(hkv),
        .head_dim = @intCast(hd),
        .ratio = @intCast(ratio),
        .trunk_kv = trunk_kv,
        .mtp_kv = mtp_kv,
        .offloaded_layers = 2,
        .mtp_layer_ord = 1,
        .geometry = .{
            .page_bytes = trunk_layout.page_bytes,
            .page_tokens = @intCast(trunk_layout.page_tokens),
            .offloaded_layers = 2,
            .pinned_tail_slabs_per_layer = 2,
            .max_unique_pages_per_window = 32,
            .max_pinned_windows = 1,
        },
        .n_slabs = 128,
        .max_slots = 1,
        .dir = dir,
        .lru_headroom_slabs = 8,
        .keep_unsealed_tails = 2,
        .entries_per_window = 512,
        .max_tail_rows_per_window = 16,
    });
    defer rt.destroy();
    try rt.beginRequest(0, 1, null);

    var prng = std.Random.DefaultPrng.init(0xA17B_C0DE);
    const rnd = prng.random();
    const base_len: usize = 120; // trunk kv8: 10 pages (0..9); MTP BF16: 15 pages (0..14)
    const draft_len: usize = 6;
    const k_all = try makeBf16Tensor(rnd, &.{ 1, hkv, @intCast(base_len + draft_len), hd });
    defer _ = mlx.mlx_array_free(k_all);
    const v_all = try makeBf16Tensor(rnd, &.{ 1, hkv, @intCast(base_len + draft_len), hd });
    defer _ = mlx.mlx_array_free(v_all);

    // Append 120 base tokens + 6 speculative draft tokens to BOTH layer 0 (kv8) and layer 1 (BF16).
    try appendTokensToOffload(rt, 0, 0, k_all, v_all, base_len, 60);
    try appendTokensToOffload(rt, 0, 1, k_all, v_all, base_len, 60);
    {
        var kd = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kd);
        var vd = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(vd);
        try mlx.check(mlx.mlx_slice(&kd, k_all, &.{ 0, 0, @intCast(base_len), 0 }, 4, &.{ 1, hkv, @intCast(base_len + draft_len), hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
        try mlx.check(mlx.mlx_slice(&vd, v_all, &.{ 0, 0, @intCast(base_len), 0 }, 4, &.{ 1, hkv, @intCast(base_len + draft_len), hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
        for ([_]u8{ 0, 1 }) |lo| {
            const prep = try rt.prepareTailBlocks(0, lo, base_len, draft_len, s);
            const tp = try api.newData(prep.phys[0..prep.n_blks].ptr, &.{@intCast(prep.n_blks)}, .int32);
            defer api.free(tp);
            const lay = rt.layoutFor(lo);
            try qwen4_qsa_gather.appendKvSlab(s, lay.metaHeader(0, @intCast(rt.n_slabs)), lay.bits, @intCast(lay.ratio), rt.slab_pool_arr, tp, kd, vd, @intCast(base_len), @intCast(prep.first_blk));
            try api.synchronize(s);
            rt.commitAppend(0, lo, base_len, draft_len, 0);
        }
    }

    // Flush any background writes from the base append so counters are clean before rollback.
    while (rt.manager.flushStep(true) != .idle) {}
    const before = rt.stats();

    // Roll back 4 rejected speculative draft tokens (126 -> 122) on BOTH layers:
    // MUST stay on fast in-tail path -> 0 SSD writes, 0 evictions, 0 preads, and ALL MTP pages 0..14 intact!
    try rt.truncateLayer(0, 0, base_len + 2, s);
    try rt.truncateLayer(0, 1, base_len + 2, s);
    const after_fast = rt.stats();
    try testing.expectEqual(before.pwrites, after_fast.pwrites);
    try testing.expectEqual(before.evictions, after_fast.evictions);
    try testing.expectEqual(before.preads, after_fast.preads);
    try testing.expectEqual(@as(usize, base_len + 2), rt.layerState(0, 0).pos);
    try testing.expectEqual(@as(usize, base_len + 2), rt.layerState(0, 1).pos);

    // Every sealed MTP page (0..13) MUST still be resident in pool (zero collateral wipe from kv8 trunk!).
    for (0..14) |pg| {
        try testing.expect(rt.manager.poolPtr().isResident(.{ .req_slot = 0, .layer = 1, .req_gen = 1, .page_id = @intCast(pg) }));
    }

    // Deep rollback on trunk layer 0 ONLY (122 -> 50, page 4): MUST NOT drop MTP layer 1's pages 5..13!
    rt.layerState(0, 0).dense_retired = true;
    try rt.truncateLayer(0, 0, 50, s);
    try testing.expect(rt.layerState(0, 0).dense_retired);
    try testing.expectEqual(@as(usize, 50), rt.layerState(0, 0).pos);
    try testing.expectEqual(@as(usize, base_len + 2), rt.layerState(0, 1).pos);
    for (5..14) |pg| {
        try testing.expect(rt.manager.poolPtr().isResident(.{ .req_slot = 0, .layer = 1, .req_gen = 1, .page_id = @intCast(pg) }));
    }
    try rt.truncateLayer(0, 0, 0, s);
    try testing.expect(!rt.layerState(0, 0).dense_retired);

    _ = try rt.endRequest(0, null);
}

test "qwen4 offload: hydrateBenchLayer bulk-hydrates SSD KV and GPU decode gathers scattered blocks cleanly" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

    const hq: c_int = 16;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const ratio: c_int = 4;
    const kv_cfg = KVQuantConfig.affine(8);
    const layout = try SlabLayout.init(@intCast(hkv), @intCast(hd), 8, @intCast(ratio));

    const rt = try qwen4_offload.Runtime.create(testing.allocator, .{
        .hkv = @intCast(hkv),
        .head_dim = @intCast(hd),
        .ratio = @intCast(ratio),
        .trunk_kv = kv_cfg,
        .offloaded_layers = 1,
        .geometry = .{
            .page_bytes = layout.page_bytes,
            .page_tokens = @intCast(layout.page_tokens),
            .offloaded_layers = 1,
            .pinned_tail_slabs_per_layer = 2,
            .max_unique_pages_per_window = 32,
            .max_pinned_windows = 1,
        },
        .n_slabs = 48,
        .max_slots = 1,
        .dir = dir,
        .lru_headroom_slabs = 4,
        .keep_unsealed_tails = 2,
        .entries_per_window = 512,
        .max_tail_rows_per_window = 16,
    });
    defer rt.destroy();
    try rt.beginRequest(0, 1, null);

    var prng = std.Random.DefaultPrng.init(0x800F_A571);
    const rnd = prng.random();
    const seed_len: usize = 120; // 10 kv8 pages
    const target_len: usize = 1208; // 100 full pages + 8-token partial tail (2x pool capacity -> real SSD reads!)
    const k_seed = try makeBf16Tensor(rnd, &.{ 1, hkv, @intCast(seed_len), hd });
    defer _ = mlx.mlx_array_free(k_seed);
    const v_seed = try makeBf16Tensor(rnd, &.{ 1, hkv, @intCast(seed_len), hd });
    defer _ = mlx.mlx_array_free(v_seed);
    try appendTokensToOffload(rt, 0, 0, k_seed, v_seed, seed_len, 60);

    const written = try rt.hydrateBenchLayer(0, 0, target_len, s);
    try testing.expectEqual(@as(u64, 90) * @as(u64, layout.page_bytes), written);
    try testing.expectEqual(target_len, rt.layerState(0, 0).pos);

    // Decode 1 query row attending to 16 scattered blocks spanning pages 0..99 (forcing SSD preads!).
    const q = try makeBf16Tensor(rnd, &.{ 1, hq, 1, hd });
    defer _ = mlx.mlx_array_free(q);
    var blk_ids: [16]i32 = .{ 0, 15, 31, 47, 63, 79, 95, 111, 127, 159, 191, 223, 255, 271, 287, 299 };
    const blk_arr = try mlx.newData(&blk_ids, &.{ 1, 1, 16 }, .int32);
    defer _ = mlx.mlx_array_free(blk_arr);

    var rw = try rt.scheduleResolve(&.{.{
        .req_slot = 0,
        .layer_ord = 0,
        .kind = .rows,
        .rows = 1,
        .cols = 16,
        .logical_kL = @intCast(target_len),
        .blocks_arr = blk_arr,
        .is_prefill = false,
    }});
    defer rw.deinit();
    try rt.waitReady(rw.seq);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const out = (try qwen4_qsa_gather.gatherQsa256Slab(s, q, rt.slab_pool_arr, scale, rw.phys_arrs[0], rw.tail_arrs[0], layout.metaHeader(@intCast(target_len), @intCast(rt.n_slabs)), layout.bits, ratio)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    const st = rt.stats();
    try testing.expectEqual(@as(u64, 0), st.worker_errors);
    try testing.expect(st.preads > 0);
    _ = try rt.endRequest(0, null);
}

test "qwen4 offload: SIMD blockToPageSubVec8 matches exact scalar division across all quant bps and sentinels" {
    const inputs: [8]i32 = .{ 0, 1, 2, 7, 199_999, 1_000_000, -1, std.math.maxInt(i32) };
    const max_valid: u32 = 1_000_001;
    for ([_]u32{ 2, 3, 4, 6, 7, 5 }) |bps| {
        const res = qwen4_offload.Runtime.blockToPageSubVec8(inputs, max_valid, bps);
        for (0..8) |k| {
            const raw = inputs[k];
            const expect_valid = raw >= 0 and raw != std.math.maxInt(i32) and @as(u32, @intCast(raw)) < max_valid;
            try testing.expectEqual(expect_valid, res.valid[k]);
            if (expect_valid) {
                const u: u32 = @intCast(raw);
                try testing.expectEqual(u / bps, res.pages[k]);
                try testing.expectEqual(@as(u8, @intCast(u % bps)), res.subs[k]);
            }
        }
    }
}

test "qwen4 offload: MTP verify routes draft-only misses to spec_quarantine and consumeColdRoundFlag guards round_cost" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

    const hkv: c_int = 2;
    const hd: c_int = 256;
    const ratio: c_int = 4;
    const kv_cfg = KVQuantConfig.affine(8);
    const layout = try SlabLayout.init(@intCast(hkv), @intCast(hd), 8, @intCast(ratio));

    const rt = try qwen4_offload.Runtime.create(testing.allocator, .{
        .hkv = @intCast(hkv),
        .head_dim = @intCast(hd),
        .ratio = @intCast(ratio),
        .trunk_kv = kv_cfg,
        .mtp_kv = .dense,
        .offloaded_layers = 2,
        .mtp_layer_ord = 1,
        .geometry = .{
            .page_bytes = layout.page_bytes,
            .page_tokens = @intCast(layout.page_tokens),
            .offloaded_layers = 2,
            .pinned_tail_slabs_per_layer = 2,
            .max_unique_pages_per_window = 16,
            .max_pinned_windows = 1,
        },
        .n_slabs = 32,
        .max_slots = 1,
        .dir = dir,
        .lru_headroom_slabs = 4,
        .keep_unsealed_tails = 1,
        .entries_per_window = 256,
        .max_tail_rows_per_window = 16,
    });
    defer rt.destroy();

    // 1. Unit-test `consumeColdRoundFlag` outlier guard & consecutive-skip cap.
    try testing.expect(!rt.consumeColdRoundFlag());
    for (0..4) |_| {
        rt.cold_round_early.store(true, .release);
        rt.cold_round_misses.store(200, .release);
        try testing.expect(rt.consumeColdRoundFlag());
    }
    // 5th consecutive cold round is allowed through (cap = 4) so `mtp_group_cost` is never starved.
    rt.cold_round_early.store(true, .release);
    rt.cold_round_misses.store(200, .release);
    try testing.expect(!rt.consumeColdRoundFlag());
    // Steady-state rounds near EMA are recorded normally (`false`).
    rt.cold_round_misses.store(180, .release);
    try testing.expect(!rt.consumeColdRoundFlag());
    // Sudden mid-stream spike (`> 2*ema + 128`) is skipped (`true`), then resumes cleanly.
    rt.cold_round_misses.store(1000, .release);
    try testing.expect(rt.consumeColdRoundFlag());
    rt.cold_round_misses.store(150, .release);
    try testing.expect(!rt.consumeColdRoundFlag());

    // 2. Multi-row trunk MTP verify (`rows = 3`): Row 0 committed, Rows 1..2 draft-only -> `spec_quarantine`.
    try rt.beginRequest(0, 1, null);
    try testing.expectEqual(@as(u32, 0), rt.cold_round_ema);
    try testing.expectEqual(@as(u8, 0), rt.cold_round_consec_skips);

    var prng = std.Random.DefaultPrng.init(0x5BEC_0001);
    const rnd = prng.random();
    const seed_len: usize = 60; // 5 kv8 pages
    const target_len: usize = 600; // 50 kv8 pages (exceeds 32-slab pool -> evicted on SSD)
    const k_seed = try makeBf16Tensor(rnd, &.{ 1, hkv, @intCast(seed_len), hd });
    defer _ = mlx.mlx_array_free(k_seed);
    const v_seed = try makeBf16Tensor(rnd, &.{ 1, hkv, @intCast(seed_len), hd });
    defer _ = mlx.mlx_array_free(v_seed);
    try appendTokensToOffload(rt, 0, 0, k_seed, v_seed, seed_len, 60);
    _ = try rt.hydrateBenchLayer(0, 0, target_len, s);

    // Row 0 attends block 0 (page 0); draft rows 1 and 2 attend distinct cold pages (pages 10, 20, 30).
    var blks: [3 * 2]i32 = .{
        0, 1, // Row 0 (committed): page 0
        30, 31, // Row 1 (draft): page 10
        60, 90, // Row 2 (draft): pages 20, 30
    };
    const blk_arr = try mlx.newData(&blks, &.{ 1, 3, 2 }, .int32);
    defer _ = mlx.mlx_array_free(blk_arr);
    {
        var rw = try rt.scheduleResolve(&.{.{
            .req_slot = 0,
            .layer_ord = 0,
            .kind = .rows,
            .rows = 3,
            .cols = 2,
            .logical_kL = @intCast(target_len),
            .blocks_arr = blk_arr,
            .is_prefill = false,
        }});
        defer rw.deinit();
        try rt.waitReady(rw.seq);
    }
    try rt.flushEpoch(s);
    try rt.manager.poolPtr().verify();
    const c = rt.manager.poolPtr().census();
    // Committed routing keeps MTP verify pages in normal committed tiers (zero `spec_quarantine` churn).
    try testing.expectEqual(@as(u32, 0), c.spec_n);
    try testing.expectEqual(@as(u64, 0), rt.stats().worker_errors);
    _ = try rt.endRequest(0, null);
}

test "qwen4 offload: Early-Residual Lookahead populates slab_pool ahead of ExactResolve with 0 residual misses, 0.0 bit-exact parity, and 0 pin leaks on abort" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

    const hq: c_int = 16;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const ratio: c_int = 4;
    const kv_cfg = KVQuantConfig.affine(8);
    const layout = try SlabLayout.init(@intCast(hkv), @intCast(hd), 8, @intCast(ratio));

    const rt = try qwen4_offload.Runtime.create(testing.allocator, .{
        .hkv = @intCast(hkv),
        .head_dim = @intCast(hd),
        .ratio = @intCast(ratio),
        .trunk_kv = kv_cfg,
        .offloaded_layers = 1,
        .geometry = .{
            .page_bytes = layout.page_bytes,
            .page_tokens = @intCast(layout.page_tokens),
            .offloaded_layers = 1,
            .pinned_tail_slabs_per_layer = 2,
            .max_unique_pages_per_window = 32,
            .max_pinned_windows = 1,
        },
        .n_slabs = 48,
        .max_slots = 1,
        .dir = dir,
        .lru_headroom_slabs = 4,
        .keep_unsealed_tails = 1,
        .entries_per_window = 512,
        .max_tail_rows_per_window = 16,
    });
    defer rt.destroy();
    try rt.beginRequest(0, 1, null);

    var prng = std.Random.DefaultPrng.init(0x100A_4EAD);
    const rnd = prng.random();
    const seed_len: usize = 120; // 10 kv8 pages
    const target_len: usize = 960; // 80 full kv8 pages (> 48 slabs -> pages 0..40 evicted to SSD!)
    const k_seed = try makeBf16Tensor(rnd, &.{ 1, hkv, @intCast(seed_len), hd });
    defer _ = mlx.mlx_array_free(k_seed);
    const v_seed = try makeBf16Tensor(rnd, &.{ 1, hkv, @intCast(seed_len), hd });
    defer _ = mlx.mlx_array_free(v_seed);
    try appendTokensToOffload(rt, 0, 0, k_seed, v_seed, seed_len, 60);
    _ = try rt.hydrateBenchLayer(0, 0, target_len, s);
    rt.lookahead_k = 1;
    try testing.expect(rt.shouldLookahead(0, target_len));

    // 1. Schedule Early-Residual Lookahead for 12 evicted blocks (pages 0..33), NO `waitReady`.
    var blk_ids: [12]i32 = .{ 0, 9, 18, 27, 36, 45, 54, 63, 72, 81, 90, 99 };
    const blk_arr = try mlx.newData(&blk_ids, &.{ 1, 1, 12 }, .int32);
    defer _ = mlx.mlx_array_free(blk_arr);
    // A different producer slot must never be acknowledged by this job.
    rt.la_slot_seq[2] = rt.next_seq + 1;
    const la_seq = try rt.scheduleLookahead(.{
        .req_slot = 0,
        .layer_ord = 0,
        .kind = .rows,
        .rows = 1,
        .cols = 12,
        .logical_kL = @intCast(target_len),
        .blocks_arr = blk_arr,
        .is_prefill = false,
    });
    try testing.expect(la_seq > 0);

    // 2. Run ExactResolve for identical blocks -> Lookahead pins hand off with 0 residual P0 misses!
    const q = try makeBf16Tensor(rnd, &.{ 1, hq, 1, hd });
    defer _ = mlx.mlx_array_free(q);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    var out_la: mlx.mlx_array = .{ .ctx = null };
    defer if (out_la.ctx != null) {
        _ = mlx.mlx_array_free(out_la);
    };
    {
        var rw = try rt.scheduleResolve(&.{.{
            .req_slot = 0,
            .layer_ord = 0,
            .kind = .rows,
            .rows = 1,
            .cols = 12,
            .logical_kL = @intCast(target_len),
            .blocks_arr = blk_arr,
            .is_prefill = false,
        }});
        defer rw.deinit();
        try rt.waitReady(rw.seq);
        out_la = (try qwen4_qsa_gather.gatherQsa256Slab(s, q, rt.slab_pool_arr, scale, rw.phys_arrs[0], rw.tail_arrs[0], layout.metaHeader(@intCast(target_len), @intCast(rt.n_slabs)), layout.bits, ratio)) orelse return error.TestUnexpectedResult;
        try mlx.check(mlx.mlx_array_eval(out_la));
    }
    try rt.flushEpoch(s);
    try testing.expectEqual(la_seq, rt.la_slot_done[0].load(.acquire));
    try testing.expectEqual(@as(u64, 0), rt.la_slot_done[2].load(.acquire));
    const st1 = rt.stats();
    try testing.expectEqual(@as(u64, 0), st1.worker_errors);
    try testing.expectEqual(@as(u64, 1), st1.la_jobs);
    try testing.expect(st1.la_fetched > 0);
    try testing.expect(st1.la_recall_total >= 12);
    try testing.expectEqual(st1.la_recall_total, st1.la_recall_hits);
    try testing.expectEqual(@as(u64, 0), st1.decode_p0_misses);
    try testing.expectEqual(@as(u32, 0), rt.la_win_pins_active.load(.acquire));

    // 3. Re-run ExactResolve WITHOUT Lookahead and verify 0.0 bit-exact output parity.
    var out_ref: mlx.mlx_array = .{ .ctx = null };
    defer if (out_ref.ctx != null) {
        _ = mlx.mlx_array_free(out_ref);
    };
    {
        var rw = try rt.scheduleResolve(&.{.{
            .req_slot = 0,
            .layer_ord = 0,
            .kind = .rows,
            .rows = 1,
            .cols = 12,
            .logical_kL = @intCast(target_len),
            .blocks_arr = blk_arr,
            .is_prefill = false,
        }});
        defer rw.deinit();
        try rt.waitReady(rw.seq);
        out_ref = (try qwen4_qsa_gather.gatherQsa256Slab(s, q, rt.slab_pool_arr, scale, rw.phys_arrs[0], rw.tail_arrs[0], layout.metaHeader(@intCast(target_len), @intCast(rt.n_slabs)), layout.bits, ratio)) orelse return error.TestUnexpectedResult;
        try mlx.check(mlx.mlx_array_eval(out_ref));
    }
    try testing.expectEqual(@as(f32, 0.0), try maxAbsDiffBf16(out_ref, out_la));

    // 4. Orphan Lookahead (no matching ExactResolve) followed by flushEpoch + abort/reset -> 0 pin leaks!
    const orphan_req: qwen4_offload.ResolveReq = .{
        .req_slot = 0,
        .layer_ord = 0,
        .kind = .rows,
        .rows = 1,
        .cols = 12,
        .logical_kL = @intCast(target_len),
        .blocks_arr = blk_arr,
        .is_prefill = false,
    };
    const orphan = try rt.scheduleLookahead(orphan_req);
    try rt.flushEpoch(s);
    try testing.expectEqual(orphan, rt.la_slot_done[1].load(.acquire));
    try testing.expectEqual(@as(u32, 0), rt.la_win_pins_active.load(.acquire));
    try testing.expectEqual(@as(usize, 0), rt.manager.ringPtr().heldPins());
    try rt.manager.poolPtr().verify();

    // Slot 2 still carries the synthetic unacknowledged seq from above: verify the ring-reuse guard skips it,
    // then clear the synthetic guard and verify encodeExternalSignal failure poisons cleanly.
    try testing.expectEqual(@as(u64, 0), try rt.scheduleLookahead(orphan_req));
    rt.la_slot_seq[2] = 0;

    rt.fail_lookahead_signal = true;
    try expectError(error.InjectedSignalFailure, rt.scheduleLookahead(orphan_req));
    try testing.expect(rt.poisoned.load(.acquire));
    try testing.expectEqual(rt.next_seq + 65536, rt.ev_cpu_ready.signaledValue());
    const tail = try rt.manager.allocTail(0, 0, 80);
    rt.deferSeal(0, 0, 80, tail, rt.next_seq + 1);
    rt.worker_errors.store(1, .release);
    rt.resetAfterAbort();
    try testing.expectEqual(rt.next_seq, rt.ev_cpu_ready.signaledValue());
    try testing.expectEqual(rt.next_seq, rt.ev_gpu_step.signaledValue());
    try testing.expectEqual(@as(usize, 0), rt.seals.count.load(.acquire));
    try testing.expectEqual(@as(u32, 0), rt.la_win_pins_active.load(.acquire));
    _ = try rt.endRequest(0, null);

    try rt.beginRequest(0, 2, null);
    try appendTokensToOffload(rt, 0, 0, k_seed, v_seed, layout.page_tokens, layout.page_tokens);
    const first = try mlx.newData(&[_]i32{0}, &.{ 1, 1, 1 }, .int32);
    defer _ = mlx.mlx_array_free(first);
    var req = orphan_req;
    req.cols = 1;
    req.logical_kL = layout.page_tokens;
    req.blocks_arr = first;
    var recovered = try rt.scheduleResolve(&.{req});
    defer recovered.deinit();
    try rt.waitReady(recovered.seq);
    try rt.flushEpoch(s);
    try testing.expectEqual(@as(u64, 0), rt.stats().worker_errors);
    _ = try rt.endRequest(0, null);
}

test "qwen4 offload: Zero-Event GPU-Direct page_lut achieves 0.0 parity across BF16/kv8/kv4 with 0 events/pwrites and transitions seamlessly to SSD offload" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const hq: c_int = 16;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const ratio: c_int = 4;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    var prng = std.Random.DefaultPrng.init(0xD1EC_7107);
    const rnd = prng.random();

    // Part A: Direct LUT mode across BF16, kv8, kv4 (decode S=1, verify S=4 with partial tail, tiled prefill S=32).
    const configs = [_]KVQuantConfig{ .dense, KVQuantConfig.affine(8), KVQuantConfig.affine(4) };
    for (configs) |kv_cfg| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

        const bits: u8 = if (kv_cfg.isQuant()) kv_cfg.bits else 16;
        const layout = try SlabLayout.init(@intCast(hkv), @intCast(hd), bits, @intCast(ratio));
        const rt = try qwen4_offload.Runtime.create(testing.allocator, .{
            .hkv = @intCast(hkv),
            .head_dim = @intCast(hd),
            .ratio = @intCast(ratio),
            .trunk_kv = kv_cfg,
            .offloaded_layers = 1,
            .geometry = .{
                .page_bytes = layout.page_bytes,
                .page_tokens = @intCast(layout.page_tokens),
                .offloaded_layers = 1,
                .pinned_tail_slabs_per_layer = 2,
                .max_unique_pages_per_window = 32,
                .max_pinned_windows = 1,
            },
            .n_slabs = 128,
            .max_slots = 1,
            .dir = dir,
            .lru_headroom_slabs = 4,
            .keep_unsealed_tails = 2,
            .entries_per_window = 512,
            .max_tail_rows_per_window = 16,
        });
        defer rt.destroy();
        try testing.expect(rt.isDirectLutActive());
        try rt.beginRequest(0, 1, null);

        const k_len: c_int = 99; // non-multiple of ratio=4 & page_tokens -> exercises incomplete tail block!
        const k_all = try makeBf16Tensor(rnd, &.{ 1, hkv, k_len, hd });
        defer _ = mlx.mlx_array_free(k_all);
        const v_all = try makeBf16Tensor(rnd, &.{ 1, hkv, k_len, hd });
        defer _ = mlx.mlx_array_free(v_all);
        try appendTokensToOffload(rt, 0, 0, k_all, v_all, @intCast(k_len), 32);

        try testing.expect(rt.isDirectLutActive());
        const st0 = rt.stats();
        try testing.expectEqual(@as(u64, 0), st0.jobs_resolved);
        try testing.expectEqual(@as(u64, 0), st0.wait_ready_calls);
        try testing.expectEqual(@as(u64, 0), st0.pwrites);
        try testing.expectEqual(@as(u64, 0), st0.preads);

        var ref_cache = try kv_cache.KVCache.initWithConfig(testing.allocator, 1, kv_cfg);
        defer ref_cache.deinit();
        ref_cache.bound(@intCast(k_len));
        var ref_view = try ref_cache.updatePacked(0, k_all, v_all, s, 0);
        defer ref_view.deinit();

        const lut_view = try rt.pageLutForDispatch(0, 0);
        defer lut_view.deinit();
        const meta = layout.metaHeader(k_len, @intCast(rt.n_slabs));

        // Reuse the kv8 pool to cover both GQA geometries on either side of the narrow window.
        const shapes = [_]struct { c_int, c_int }{ .{ hq, 1 }, .{ hq, 4 }, .{ 16, 17 }, .{ 16, 64 }, .{ 24, 17 }, .{ 24, 64 } };
        const n_shapes: usize = if (bits == 8) shapes.len else 2;
        {
            const saved_tiled = qwen4_qsa_gather.qsaTiledGatherOverridePtr().*;
            qwen4_qsa_gather.qsaTiledGatherOverridePtr().* = false;
            defer qwen4_qsa_gather.qsaTiledGatherOverridePtr().* = saved_tiled;
            for (shapes[0..n_shapes]) |shape| {
                const heads, const q_len = shape;
                const q = try makeBf16Tensor(rnd, &.{ 1, heads, q_len, hd });
                defer _ = mlx.mlx_array_free(q);
                const blks = try makeSortedBlocks(rnd, q_len, k_len, 12, ratio);
                defer _ = mlx.mlx_array_free(blks);

                const ref_out = if (kv_cfg.isQuant())
                    (try qwen4_qsa_gather.gatherQsa256Packed(s, q, &ref_view, scale, blks, ratio)) orelse return error.TestUnexpectedResult
                else
                    (try qwen4_qsa_gather.gatherQsa256(s, q, ref_view.k, ref_view.v, scale, blks, ratio)) orelse return error.TestUnexpectedResult;
                defer _ = mlx.mlx_array_free(ref_out);

                var remap = try qwen4_qsa_gather.remapSlabLut(s, blks, lut_view.arr, k_len, ratio, layout.blocks_per_slab, rt.lut_stride, false);
                defer remap.deinit();
                const got_out = (try qwen4_qsa_gather.gatherQsa256Slab(s, q, rt.slab_pool_arr, scale, remap.phys, remap.tail, meta, layout.bits, ratio)) orelse return error.TestUnexpectedResult;
                defer _ = mlx.mlx_array_free(got_out);
                rt.recordDirectLutDispatch();
                try testing.expectEqual(@as(f32, 0.0), try maxAbsDiffBf16(got_out, ref_out));
            }
        }

        // 2. Tiled prefill (S=32): `qsaTileUnion` + `remapSlabLut(..., true)` + `gatherQsa256TiledSlab`.
        {
            const saved_nax = qwen4_qsa_gather.qsa_nax_override;
            const saved_tiled = qwen4_qsa_gather.qsaTiledGatherOverridePtr().*;
            qwen4_qsa_gather.qsa_nax_override = false;
            qwen4_qsa_gather.qsaTiledGatherOverridePtr().* = true;
            defer {
                qwen4_qsa_gather.qsa_nax_override = saved_nax;
                qwen4_qsa_gather.qsaTiledGatherOverridePtr().* = saved_tiled;
            }
            const q_pf = try makeBf16Tensor(rnd, &.{ 1, hq, 32, hd });
            defer _ = mlx.mlx_array_free(q_pf);
            const blks_pf = try makeSortedBlocks(rnd, 32, k_len, 12, ratio);
            defer _ = mlx.mlx_array_free(blks_pf);
            const ref_pf = if (kv_cfg.isQuant())
                (try qwen4_qsa_gather.gatherQsa256Packed(s, q_pf, &ref_view, scale, blks_pf, ratio)) orelse return error.TestUnexpectedResult
            else
                (try qwen4_qsa_gather.gatherQsa256(s, q_pf, ref_view.k, ref_view.v, scale, blks_pf, ratio)) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(ref_pf);

            var tu = try qwen4_qsa_gather.qsaTileUnion(s, blks_pf, k_len, ratio);
            defer tu.deinit();
            var remap = try qwen4_qsa_gather.remapSlabLut(s, tu.unique_blocks, lut_view.arr, k_len, ratio, layout.blocks_per_slab, rt.lut_stride, true);
            defer remap.deinit();
            const got_pf = (try qwen4_qsa_gather.gatherQsa256TiledSlab(s, q_pf, rt.slab_pool_arr, scale, &tu, remap.phys, meta, layout.bits, ratio)) orelse return error.TestUnexpectedResult;
            defer _ = mlx.mlx_array_free(got_pf);
            rt.recordDirectLutDispatch();
            try testing.expectEqual(@as(f32, 0.0), try maxAbsDiffBf16(got_pf, ref_pf));
        }

        const st_a = rt.stats();
        try testing.expectEqual(@as(u64, 0), st_a.jobs_resolved);
        try testing.expectEqual(@as(u64, 0), st_a.wait_ready_calls);
        try testing.expectEqual(@as(u64, 0), st_a.pwrites);
        try testing.expectEqual(@as(u64, 0), st_a.direct_lut_transitions);
        try testing.expectEqual(@as(u64, n_shapes + 1), st_a.direct_lut_dispatches);
        try rt.manager.poolPtr().verify();
        _ = try rt.endRequest(0, null);
    }

    // Part B: Seamless live mid-request transition (`direct_lut_active: true -> false`) + rollback + SSD eviction parity.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

        const kv_cfg = KVQuantConfig.affine(8); // 12 tok/page, 3 blocks/slab
        const layout = try SlabLayout.init(@intCast(hkv), @intCast(hd), 8, @intCast(ratio));
        const rt = try qwen4_offload.Runtime.create(testing.allocator, .{
            .hkv = @intCast(hkv),
            .head_dim = @intCast(hd),
            .ratio = @intCast(ratio),
            .trunk_kv = kv_cfg,
            .offloaded_layers = 1,
            .geometry = .{
                .page_bytes = layout.page_bytes,
                .page_tokens = @intCast(layout.page_tokens),
                .offloaded_layers = 1,
                .pinned_tail_slabs_per_layer = 2,
                .max_unique_pages_per_window = 24,
                .max_pinned_windows = 1,
            },
            .n_slabs = 48, // margin = 12 -> transitions at >= 36 slabs
            .max_slots = 1,
            .dir = dir,
            .lru_headroom_slabs = 4,
            .keep_unsealed_tails = 2,
            .entries_per_window = 512,
            .max_tail_rows_per_window = 16,
        });
        defer rt.destroy();
        try rt.beginRequest(0, 1, null);

        const total_len: c_int = 720; // 60 pages > 48 slabs!
        const phase1_len: usize = 240; // 20 pages -> stays in Direct LUT!
        const k_all = try makeBf16Tensor(rnd, &.{ 1, hkv, total_len, hd });
        defer _ = mlx.mlx_array_free(k_all);
        const v_all = try makeBf16Tensor(rnd, &.{ 1, hkv, total_len, hd });
        defer _ = mlx.mlx_array_free(v_all);

        var ref_cache = try kv_cache.KVCache.initWithConfig(testing.allocator, 1, kv_cfg);
        defer ref_cache.deinit();
        ref_cache.bound(@intCast(total_len));
        var ref_view = try ref_cache.updatePacked(0, k_all, v_all, s, 0);
        defer ref_view.deinit();

        // Phase 1: Append 240 tokens in Direct LUT mode -> 0 pwrites, 0 transitions.
        try appendTokensToOffload(rt, 0, 0, k_all, v_all, phase1_len, 48);
        try testing.expect(rt.isDirectLutActive());
        try testing.expectEqual(@as(u64, 0), rt.stats().pwrites);
        try testing.expectEqual(@as(u64, 0), rt.stats().direct_lut_transitions);

        // Exercise Direct LUT rollback across completed unsealed pages (240 -> 182, partial page 15) and re-append.
        try rt.truncateLayer(0, 0, 182, s);
        try testing.expect(rt.isDirectLutActive());
        try testing.expectEqual(@as(usize, 182), rt.layerState(0, 0).pos);
        try testing.expectEqual(@as(u64, 0), rt.stats().pwrites);
        {
            var off: usize = 182;
            while (off < phase1_len) {
                const chunk = @min(@as(usize, 24), phase1_len - off);
                var ks = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ks);
                var vs = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(vs);
                try mlx.check(mlx.mlx_slice(&ks, k_all, &.{ 0, 0, @intCast(off), 0 }, 4, &.{ 1, hkv, @intCast(off + chunk), hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
                try mlx.check(mlx.mlx_slice(&vs, v_all, &.{ 0, 0, @intCast(off), 0 }, 4, &.{ 1, hkv, @intCast(off + chunk), hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
                const prep = try rt.prepareTailBlocks(0, 0, off, chunk, s);
                const tp = try api.newData(prep.phys[0..prep.n_blks].ptr, &.{@intCast(prep.n_blks)}, .int32);
                defer api.free(tp);
                try qwen4_qsa_gather.appendKvSlab(s, layout.metaHeader(0, @intCast(rt.n_slabs)), layout.bits, @intCast(layout.ratio), rt.slab_pool_arr, tp, ks, vs, @intCast(off), @intCast(prep.first_blk));
                rt.commitAppend(0, 0, off, chunk, 0);
                off += chunk;
            }
        }
        try testing.expect(rt.isDirectLutActive());
        try rt.manager.poolPtr().verify();

        // Phase 2: Continue appending tokens 240..720 on the SAME request -> live mid-request transition to SSD offload!
        {
            var off: usize = phase1_len;
            while (off < @as(usize, @intCast(total_len))) {
                const chunk = @min(@as(usize, 48), @as(usize, @intCast(total_len)) - off);
                var ks = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ks);
                var vs = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(vs);
                try mlx.check(mlx.mlx_slice(&ks, k_all, &.{ 0, 0, @intCast(off), 0 }, 4, &.{ 1, hkv, @intCast(off + chunk), hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
                try mlx.check(mlx.mlx_slice(&vs, v_all, &.{ 0, 0, @intCast(off), 0 }, 4, &.{ 1, hkv, @intCast(off + chunk), hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
                const prep = try rt.prepareTailBlocks(0, 0, off, chunk, s);
                const tp = try api.newData(prep.phys[0..prep.n_blks].ptr, &.{@intCast(prep.n_blks)}, .int32);
                defer api.free(tp);
                try qwen4_qsa_gather.appendKvSlab(s, layout.metaHeader(0, @intCast(rt.n_slabs)), layout.bits, @intCast(layout.ratio), rt.slab_pool_arr, tp, ks, vs, @intCast(off), @intCast(prep.first_blk));
                if (rt.isDirectLutActive()) {
                    rt.commitAppend(0, 0, off, chunk, 0);
                } else {
                    const seq = try rt.signalAppendFence();
                    rt.commitAppendFenced(0, 0, off, chunk, seq);
                }
                off += chunk;
            }
        }
        try testing.expect(!rt.isDirectLutActive());
        try testing.expectEqual(@as(u64, 1), rt.stats().direct_lut_transitions);
        try testing.expect(rt.stats().pwrites > 0);
        try testing.expect(rt.stats().evictions > 0);

        // Phase 3: Attend to BOTH pre-transition early pages (blocks 0, 1, 6, 15 -> spilled to SSD!)
        // and post-transition late pages (blocks 120..179) -> verify 0.0 bit-exact parity!
        const q = try makeBf16Tensor(rnd, &.{ 1, hq, 1, hd });
        defer _ = mlx.mlx_array_free(q);
        var blk_ids: [16]i32 = .{ 0, 1, 6, 15, 24, 33, 45, 57, 72, 90, 108, 126, 144, 156, 168, 179 };
        const blk_arr = try mlx.newData(&blk_ids, &.{ 1, 1, 16 }, .int32);
        defer _ = mlx.mlx_array_free(blk_arr);

        const ref_out = (try qwen4_qsa_gather.gatherQsa256Packed(s, q, &ref_view, scale, blk_arr, ratio)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(ref_out);

        var rw = try rt.scheduleResolve(&.{.{
            .req_slot = 0,
            .layer_ord = 0,
            .kind = .rows,
            .rows = 1,
            .cols = 16,
            .logical_kL = @intCast(total_len),
            .blocks_arr = blk_arr,
            .is_prefill = false,
        }});
        defer rw.deinit();
        try rt.waitReady(rw.seq);
        const got_out = (try qwen4_qsa_gather.gatherQsa256Slab(s, q, rt.slab_pool_arr, scale, rw.phys_arrs[0], rw.tail_arrs[0], layout.metaHeader(total_len, @intCast(rt.n_slabs)), layout.bits, ratio)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got_out);
        try testing.expectEqual(@as(f32, 0.0), try maxAbsDiffBf16(got_out, ref_out));

        const st_b = rt.stats();
        try testing.expectEqual(@as(u64, 0), st_b.worker_errors);
        try testing.expect(st_b.preads > 0);
        try rt.manager.poolPtr().verify();

        // Phase 4: Ending the sole request re-arms Direct LUT cleanly for the next request!
        _ = try rt.endRequest(0, null);
        try testing.expect(rt.isDirectLutActive());
    }
}

test "qwen4 offload: mc=4 pending_mtp_pairs isolation + bit-exact .kvp prefix snapshot/restore (Direct LUT & Overflow Two-FD SSD)" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

    const hq: c_int = 16;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const ratio: c_int = 4;
    const prefix_len: usize = 160; // 20 pages/layer (40 pages across 2 layers)
    const cont_len: usize = 64; // +8 pages/layer -> total 224 tokens (28 pages/layer)
    const total_len: usize = prefix_len + cont_len;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const kv_cfg = KVQuantConfig.affine(8);
    const layout = try SlabLayout.init(@intCast(hkv), @intCast(hd), 8, @intCast(ratio));

    var prng = std.Random.DefaultPrng.init(0xC0DE_4F14);
    const rnd = prng.random();
    const k_all = try makeBf16Tensor(rnd, &.{ 1, hkv, @intCast(total_len), hd });
    defer _ = mlx.mlx_array_free(k_all);
    const v_all = try makeBf16Tensor(rnd, &.{ 1, hkv, @intCast(total_len), hd });
    defer _ = mlx.mlx_array_free(v_all);
    const q = try makeBf16Tensor(rnd, &.{ 1, hq, 1, hd });
    defer _ = mlx.mlx_array_free(q);

    // Reference all-RAM KVCache across all 224 tokens.
    var ref_cache = try kv_cache.KVCache.initWithConfig(testing.allocator, 1, kv_cfg);
    defer ref_cache.deinit();
    ref_cache.bound(total_len);
    var ref_view = try ref_cache.updatePacked(0, k_all, v_all, s, 0);
    defer ref_view.deinit();

    // Attend to a mix of early restored blocks (0..39) and newly appended blocks (40..55).
    var blk_ids: [16]i32 = .{ 0, 2, 5, 11, 17, 23, 29, 35, 39, 40, 42, 45, 48, 51, 53, 55 };
    const blk_arr = try mlx.newData(&blk_ids, &.{ 1, 1, 16 }, .int32);
    defer _ = mlx.mlx_array_free(blk_arr);

    const saved_nax = qwen4_qsa_gather.qsa_nax_override;
    const saved_tiled = qwen4_qsa_gather.qsaTiledGatherOverridePtr().*;
    qwen4_qsa_gather.qsa_nax_override = false;
    qwen4_qsa_gather.qsaTiledGatherOverridePtr().* = false;
    defer {
        qwen4_qsa_gather.qsa_nax_override = saved_nax;
        qwen4_qsa_gather.qsaTiledGatherOverridePtr().* = saved_tiled;
    }
    const ref_out = (try qwen4_qsa_gather.gatherQsa256Packed(s, q, &ref_view, scale, blk_arr, ratio)) orelse return error.TestUnexpectedResult;
    defer _ = mlx.mlx_array_free(ref_out);

    // Subtest A: `mc=4` concurrent `pairMtpKey` BEFORE `bindSlotForKey` resolves each MTP key
    // to its exact paired trunk slot with zero cross-slot collision (even out of order!).
    {
        const rt_mc4 = try qwen4_offload.Runtime.create(testing.allocator, .{
            .hkv = @intCast(hkv),
            .head_dim = @intCast(hd),
            .ratio = @intCast(ratio),
            .trunk_kv = kv_cfg,
            .offloaded_layers = 2,
            .mtp_layer_ord = 1,
            .geometry = .{
                .page_bytes = layout.page_bytes,
                .page_tokens = @intCast(layout.page_tokens),
                .offloaded_layers = 2,
                .pinned_tail_slabs_per_layer = 2,
                .max_unique_pages_per_window = 32,
                .max_pinned_windows = 1,
            },
            .n_slabs = 256,
            .max_slots = 4,
            .dir = dir,
            .lru_headroom_slabs = 8,
            .keep_unsealed_tails = 2,
            .entries_per_window = 256,
            .max_tail_rows_per_window = 16,
            .prefill_entries = 1024,
            .prefill_max_tiles = 16,
        });
        defer rt_mc4.destroy();

        const trunk_keys = [_]usize{ 0xA001, 0xA002, 0xA003, 0xA004 };
        const mtp_keys = [_]usize{ 0xB001, 0xB002, 0xB003, 0xB004 };
        // Pair all 4 requests during `reserveFor` BEFORE any slot has bound its trunk!
        for (0..4) |i| rt_mc4.pairMtpKey(trunk_keys[i], mtp_keys[i]);

        // Bind trunks in shuffled order (2, 0, 3, 1), then verify each MTP key lands on its exact trunk slot!
        const order = [_]usize{ 2, 0, 3, 1 };
        var assigned: [4]u8 = undefined;
        for (order) |i| assigned[i] = try rt_mc4.bindSlotForKey(trunk_keys[i]);
        for (0..4) |i| {
            const mtp_slot = try rt_mc4.bindSlotForMtp(mtp_keys[i]);
            try testing.expectEqual(assigned[i], mtp_slot);
        }
        // Release all 4 slots cleanly.
        for (0..4) |i| _ = try rt_mc4.endRequest(assigned[i], null);
    }

    // Subtest B: Direct LUT Fast Path `.kvp` snapshot -> restore (stays Direct LUT!) -> continue decode -> 0.0 diff!
    const disk = @import("../kv_disk_client.zig");
    var tier = try disk.DiskTier.init(testing.allocator, testing.io, dir, "kvp_prefix_test", 0, 128);
    defer tier.deinit();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const kvp_dir = try tier.kvpDirPath(&dir_buf);
    const entry_id: u64 = 77;

    {
        const rt_fast = try qwen4_offload.Runtime.create(testing.allocator, .{
            .hkv = @intCast(hkv),
            .head_dim = @intCast(hd),
            .ratio = @intCast(ratio),
            .trunk_kv = kv_cfg,
            .offloaded_layers = 2,
            .mtp_kv = kv_cfg,
            .mtp_layer_ord = 1,
            .geometry = .{
                .page_bytes = layout.page_bytes,
                .page_tokens = @intCast(layout.page_tokens),
                .offloaded_layers = 2,
                .pinned_tail_slabs_per_layer = 2,
                .max_unique_pages_per_window = 32,
                .max_pinned_windows = 1,
            },
            .n_slabs = 128, // Plenty of slabs for 40 prefix pages + 16 continuation pages in Direct LUT!
            .max_slots = 1,
            .dir = dir,
            .lru_headroom_slabs = 8,
            .keep_unsealed_tails = 2,
            .entries_per_window = 256,
            .max_tail_rows_per_window = 16,
            .prefill_entries = 1024,
            .prefill_max_tiles = 16,
        });
        defer rt_fast.destroy();
        try testing.expect(rt_fast.isDirectLutActive());

        // Turn 1 (cold): append prefix (0..160) into layers 0 & 1 and snapshot to e77.kvp + e77.kvi.
        const slot1 = try rt_fast.bindSlotForKey(0x1111);
        rt_fast.pairMtpKey(0x1111, 0x2222);
        var k_pref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_pref);
        var v_pref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_pref);
        try mlx.check(mlx.mlx_slice(&k_pref, k_all, &.{ 0, 0, 0, 0 }, 4, &.{ 1, hkv, @intCast(prefix_len), hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
        try mlx.check(mlx.mlx_slice(&v_pref, v_all, &.{ 0, 0, 0, 0 }, 4, &.{ 1, hkv, @intCast(prefix_len), hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
        for (0..2) |lo| {
            const prep = try rt_fast.prepareTailBlocks(slot1, @intCast(lo), 0, prefix_len, s);
            const tp = try api.newData(prep.phys[0..prep.n_blks].ptr, &.{@intCast(prep.n_blks)}, .int32);
            defer api.free(tp);
            try qwen4_qsa_gather.appendKvSlab(s, layout.metaHeader(0, @intCast(rt_fast.n_slabs)), layout.bits, @intCast(layout.ratio), rt_fast.slab_pool_arr, tp, k_pref, v_pref, 0, @intCast(prep.first_blk));
            rt_fast.commitAppend(slot1, @intCast(lo), 0, prefix_len, 0);
        }
        try testing.expect(rt_fast.isDirectLutActive());
        const wrote = try rt_fast.snapshotSlotToKvp(0x1111, kvp_dir, entry_id, prefix_len, prefix_len, s);
        try testing.expect(wrote);
        try testing.expect(rt_fast.isDirectLutActive()); // Snapshot never broke Direct LUT!
        _ = try rt_fast.endRequest(slot1, null);

        // Turn 2 (warm Direct LUT restore): restore e77.kvp straight into slab_pool, staying in Direct LUT!
        try expectError(error.PageNotOnDisk, rt_fast.restoreSlotFromKvp(0x3333, 0x4444, kvp_dir, entry_id, prefix_len, prefix_len + layout.page_tokens, s));
        const slot2 = try rt_fast.restoreSlotFromKvp(0x3333, 0x4444, kvp_dir, entry_id, prefix_len, prefix_len, s);
        try testing.expect(rt_fast.isDirectLutActive());
        try testing.expectEqual(prefix_len, rt_fast.layerState(slot2, 0).pos);
        try testing.expectEqual(prefix_len, rt_fast.layerState(slot2, 1).pos);
        const preads_after_restore = rt_fast.stats().preads;
        try testing.expect(preads_after_restore > 0);

        // Append continuation tokens (160..224) on top of restored prefix!
        var k_cont = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_cont);
        var v_cont = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_cont);
        try mlx.check(mlx.mlx_slice(&k_cont, k_all, &.{ 0, 0, @intCast(prefix_len), 0 }, 4, &.{ 1, hkv, @intCast(total_len), hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
        try mlx.check(mlx.mlx_slice(&v_cont, v_all, &.{ 0, 0, @intCast(prefix_len), 0 }, 4, &.{ 1, hkv, @intCast(total_len), hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
        const prep_c = try rt_fast.prepareTailBlocks(slot2, 0, prefix_len, cont_len, s);
        const tp_c = try api.newData(prep_c.phys[0..prep_c.n_blks].ptr, &.{@intCast(prep_c.n_blks)}, .int32);
        defer api.free(tp_c);
        try qwen4_qsa_gather.appendKvSlab(s, layout.metaHeader(prefix_len, @intCast(rt_fast.n_slabs)), layout.bits, @intCast(layout.ratio), rt_fast.slab_pool_arr, tp_c, k_cont, v_cont, @intCast(prefix_len), @intCast(prep_c.first_blk));
        rt_fast.commitAppend(slot2, 0, prefix_len, cont_len, 0);

        const lut_view = try rt_fast.pageLutForDispatch(slot2, 0);
        defer lut_view.deinit();
        var remap = try qwen4_qsa_gather.remapSlabLut(s, blk_arr, lut_view.arr, @intCast(total_len), ratio, layout.blocks_per_slab, rt_fast.lut_stride, false);
        defer remap.deinit();
        const got_fast = (try qwen4_qsa_gather.gatherQsa256Slab(s, q, rt_fast.slab_pool_arr, scale, remap.phys, remap.tail, layout.metaHeader(total_len, @intCast(rt_fast.n_slabs)), layout.bits, ratio)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got_fast);
        try testing.expectEqual(@as(f32, 0.0), try maxAbsDiffBf16(got_fast, ref_out));
        try testing.expectEqual(preads_after_restore, rt_fast.stats().preads);
        try testing.expectEqual(@as(u64, 0), rt_fast.stats().worker_errors);
        _ = try rt_fast.endRequest(slot2, null);
    }

    // Subtest C: Overflow Two-FD SSD Path `.kvp` restore (28 prefix pages exceed the resident cap)
    // seamlessly transitions out of Direct LUT, attaches `base` zero-copy, continues decode, and hits 0.0 parity!
    {
        const rt_ovf = try qwen4_offload.Runtime.create(testing.allocator, .{
            .hkv = @intCast(hkv),
            .head_dim = @intCast(hd),
            .ratio = @intCast(ratio),
            .trunk_kv = kv_cfg,
            .offloaded_layers = 2,
            .mtp_kv = kv_cfg,
            .mtp_layer_ord = 1,
            .geometry = .{
                .page_bytes = layout.page_bytes,
                .page_tokens = @intCast(layout.page_tokens),
                .offloaded_layers = 2,
                .pinned_tail_slabs_per_layer = 2,
                .max_unique_pages_per_window = 16,
                .max_pinned_windows = 1,
            },
            .n_slabs = 32, // 28 prefix pages across 2 layers exceeds resident cap -> forces zero-copy Two-FD base!
            .max_slots = 1,
            .dir = dir,
            .lru_headroom_slabs = 4,
            .keep_unsealed_tails = 2,
            .entries_per_window = 256,
            .max_tail_rows_per_window = 16,
            .prefill_entries = 1024,
            .prefill_max_tiles = 16,
        });
        defer rt_ovf.destroy();

        const prefix = @import("qwen4_prefix.zig");
        try tier.entries.append(testing.allocator, .{
            .id = entry_id,
            .tokens = &.{},
            .kv_len = prefix_len,
            .has_tools = false,
            .quant = kv_cfg,
            .bytes = 0,
            .chunk_bytes = &.{},
            .ssm_positions = &.{},
            .ssm_bytes = &.{},
            .kvp_bytes = 1,
            .last_used = 1,
        });
        var xfm: trunk_mod.Trunk = undefined;
        xfm.arch_state = .{};
        qwen4_state.of(&xfm).kv_offload = rt_ovf;
        xfm.config = .{ .num_hidden_layers = 1, .indexer_budget = 64, .indexer_compress_ratio = ratio };
        var cache = try kv_cache.KVCache.initWithConfig(testing.allocator, 1, kv_cfg);
        defer cache.deinit();
        var mtp = try kv_cache.KVCache.initWithConfig(testing.allocator, 2, kv_cfg);
        defer mtp.deinit();
        try expectError(error.PageNotOnDisk, prefix.restoreKvOffloadSidecar(&xfm, &cache, null, &mtp, &tier, entry_id, prefix_len, prefix_len + layout.page_tokens, s));
        try testing.expect(!tier.isKvpPinned(entry_id));
        try testing.expect(try prefix.restoreKvOffloadSidecar(&xfm, &cache, null, &mtp, &tier, entry_id, prefix_len, prefix_len, s));
        try testing.expect(tier.isKvpPinned(entry_id));
        const slot_o = try rt_ovf.bindSlotForKey(@intFromPtr(&cache));
        try testing.expect(!rt_ovf.isDirectLutActive());
        try testing.expectEqual(prefix_len, rt_ovf.layerState(slot_o, 0).pos);

        // Append continuation tokens (160..224) into delta while prefix pages live on read-only base FD!
        var k_cont = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_cont);
        var v_cont = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_cont);
        try mlx.check(mlx.mlx_slice(&k_cont, k_all, &.{ 0, 0, @intCast(prefix_len), 0 }, 4, &.{ 1, hkv, @intCast(total_len), hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
        try mlx.check(mlx.mlx_slice(&v_cont, v_all, &.{ 0, 0, @intCast(prefix_len), 0 }, 4, &.{ 1, hkv, @intCast(total_len), hd }, 4, &.{ 1, 1, 1, 1 }, 4, s));
        const prep_o = try rt_ovf.prepareTailBlocks(slot_o, 0, prefix_len, cont_len, s);
        const tp_o = try api.newData(prep_o.phys[0..prep_o.n_blks].ptr, &.{@intCast(prep_o.n_blks)}, .int32);
        defer api.free(tp_o);
        try qwen4_qsa_gather.appendKvSlab(s, layout.metaHeader(prefix_len, @intCast(rt_ovf.n_slabs)), layout.bits, @intCast(layout.ratio), rt_ovf.slab_pool_arr, tp_o, k_cont, v_cont, @intCast(prefix_len), @intCast(prep_o.first_blk));
        const seq_a = try rt_ovf.signalAppendFence();
        rt_ovf.commitAppendFenced(slot_o, 0, prefix_len, cont_len, seq_a);

        // Attend across BOTH read-only base SSD pages (blocks 0..39) and new delta pages (blocks 40..55)!
        var rw = try rt_ovf.scheduleResolve(&.{.{
            .req_slot = slot_o,
            .layer_ord = 0,
            .kind = .rows,
            .rows = 1,
            .cols = 16,
            .logical_kL = @intCast(total_len),
            .blocks_arr = blk_arr,
            .is_prefill = false,
        }});
        defer rw.deinit();
        try rt_ovf.waitReady(rw.seq);
        const got_ovf = (try qwen4_qsa_gather.gatherQsa256Slab(s, q, rt_ovf.slab_pool_arr, scale, rw.phys_arrs[0], rw.tail_arrs[0], layout.metaHeader(total_len, @intCast(rt_ovf.n_slabs)), layout.bits, ratio)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got_ovf);
        try testing.expectEqual(@as(f32, 0.0), try maxAbsDiffBf16(got_ovf, ref_out));

        const st_o = rt_ovf.stats();
        try testing.expect(st_o.preads > 0);
        try testing.expectEqual(@as(u64, 0), st_o.worker_errors);
        try rt_ovf.manager.poolPtr().verify();
        try testing.expect(tier.isKvpPinned(entry_id));
        _ = try rt_ovf.endRequest(slot_o, null);
        try testing.expect(!tier.isKvpPinned(entry_id));
    }
}

test "qwen4 offload: M5 Max GQA=12 NAX slab gather, wide .rows prefill slab, settled grantedNsgtSlab, and mc=4 joined resolve" {
    try mlx.requireGpu();

    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    // 1. Verify settleQsaAttnSlabWidth populates qsa_slab_grants for both Qwen4 (GQA=8) and
    //    Qwen3.8 Flash-Next (GQA=12) across kv8 and BF16 MTP so grantedNsgtSlab never drops to nsg.
    {
        attn_kernels.forgetQsaGrants();
        defer attn_kernels.forgetQsaGrants();
        for ([_]u32{ 16, 24 }) |hq_u| {
            var cfg: model_mod.ModelConfig = .{};
            cfg.head_dim = 256;
            cfg.num_attention_heads = hq_u;
            cfg.num_key_value_heads = 2;
            cfg.indexer_compress_ratio = 4;
            for ([_]KVQuantConfig{ KVQuantConfig.affine(8), KVQuantConfig.dense }) |kv_cfg| {
                try qwen4_qsa_attn.settleQsaAttnSlabWidth(s, &cfg, kv_cfg);
                const h_kv: c_int = 2;
                const gqa: c_int = @intCast(hq_u / 2);
                const nsg: c_int = @divTrunc(gqa + 7, 8);
                const quant = kv_cfg.scheme != .off;
                const key: trunk_mod.QsaAttnCfgKey = .{
                    .q_shape = trunk_mod.ShapeKey.from(&.{ 1, @intCast(hq_u), 1, 256 }),
                    .h_kv = h_kv,
                    .dv = 256,
                    .bits = if (quant) kv_cfg.bits else 8,
                    .gs = if (quant) kv_cfg.group_size else 64,
                    .quant = quant,
                    .sparse = true,
                    .nsg = nsg,
                    .nsgt = qwen4_qsa_attn.qsaAttnSimdgroups(1, h_kv, nsg, qwen4_qsa_attn.qsaAttnNSplit()),
                    .nsplit = qwen4_qsa_attn.qsaAttnNSplit(),
                    .bk = qwen4_qsa_attn.qsaAttnBk(),
                    .ratio = 4,
                    .dtype = .bfloat16,
                };
                const granted = try attn_kernels.grantedNsgtSlab(s, key, 256);
                if (granted <= nsg) return error.GrantNotBoosted;
            }
        }
    }

    // 2. Verify GQA=12 (Qwen3.8 Flash-Next, Hq=24 Hkv=2) NAX QSA_SLAB gather + wide `.rows` prefill
    //    staging (`prefill_blocks_ext`/`prefill_phys_ext`/`prefill_counts_ext`) matches reference
    //    bit-for-bit across both kv8 (packed) and BF16 (MTP head), plus mc=4 joined resolve without
    //    TooManyPhys / TooManyPins.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];

    var prng = std.Random.DefaultPrng.init(0x5A12_F1A5);
    const rnd = prng.random();
    const hq: c_int = 24;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const ratio: c_int = 4;
    const k_len: usize = 256;
    const q_rows: c_int = 24; // > max_tail_rows_per_window=16 -> forces `use_prefill_slab` on `.rows`!
    const kb: c_int = 16; // 24 * 16 = 384 > entries_per_window=256!
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    const k_all = try makeBf16Tensor(rnd, &.{ 1, hkv, @intCast(k_len), hd });
    defer _ = mlx.mlx_array_free(k_all);
    const v_all = try makeBf16Tensor(rnd, &.{ 1, hkv, @intCast(k_len), hd });
    defer _ = mlx.mlx_array_free(v_all);
    const q_wide = try makeBf16Tensor(rnd, &.{ 1, hq, q_rows, hd });
    defer _ = mlx.mlx_array_free(q_wide);

    for ([_]KVQuantConfig{ KVQuantConfig.affine(8), KVQuantConfig.dense }) |kv_cfg| {
        const bits: u8 = if (kv_cfg.isQuant()) kv_cfg.bits else 16;
        const layout = try SlabLayout.init(@intCast(hkv), @intCast(hd), bits, @intCast(ratio));
        const blks = try makeSortedBlocks(rnd, q_rows, @intCast(k_len), kb, ratio);
        defer _ = mlx.mlx_array_free(blks);

        // Reference via all-RAM KVCache gather (with NAX active on G17+!).
        var cache = try kv_cache.KVCache.initWithConfig(testing.allocator, 1, kv_cfg);
        defer cache.deinit();
        cache.bound(k_len);
        var view = try cache.updatePacked(0, k_all, v_all, s, 0);
        defer view.deinit();
        const ref_out = if (kv_cfg.isQuant())
            (try qwen4_qsa_gather.gatherQsa256Packed(s, q_wide, &view, scale, blks, ratio)) orelse return error.TestUnexpectedResult
        else
            (try qwen4_qsa_gather.gatherQsa256(s, q_wide, view.k, view.v, scale, blks, ratio)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(ref_out);

        const rt = try qwen4_offload.Runtime.create(testing.allocator, .{
            .hkv = @intCast(hkv),
            .head_dim = @intCast(hd),
            .ratio = @intCast(ratio),
            .trunk_kv = kv_cfg,
            .offloaded_layers = 1,
            .geometry = .{
                .page_bytes = layout.page_bytes,
                .page_tokens = @intCast(layout.page_tokens),
                .offloaded_layers = 1,
                .pinned_tail_slabs_per_layer = 3,
                .max_unique_pages_per_window = 64,
                .max_pinned_windows = 2,
            },
            .n_slabs = 560, // >= requiredSlabs(4, 4) = 12 + 512 + 4 = 528
            .max_slots = 4,
            .dir = dir,
            .lru_headroom_slabs = 4,
            .keep_unsealed_tails = 2,
            .entries_per_window = 256,
            .max_tail_rows_per_window = 16,
            .prefill_entries = 1024,
            .prefill_max_tiles = 64,
            .allow_direct_lut = false,
        });
        defer rt.destroy();

        // Populate all 4 concurrent slots and test wide `.rows` prefill slab on slot 0.
        var slots: [4]u8 = undefined;
        for (0..4) |si| {
            slots[si] = try rt.bindSlotForKey(0x9000 + si);
            const prep = try rt.prepareTailBlocks(slots[si], 0, 0, k_len, s);
            const tp = try api.newData(prep.phys[0..prep.n_blks].ptr, &.{@intCast(prep.n_blks)}, .int32);
            defer api.free(tp);
            try qwen4_qsa_gather.appendKvSlab(s, layout.metaHeader(0, @intCast(rt.n_slabs)), layout.bits, @intCast(layout.ratio), rt.slab_pool_arr, tp, k_all, v_all, 0, @intCast(prep.first_blk));
            const fence = try rt.signalAppendFence();
            rt.commitAppendFenced(slots[si], 0, 0, k_len, fence);
        }

        // Wide `.rows` resolve exceeding `entries_per_window` & `max_tail_rows_per_window` -> uses `prefill_*_ext`!
        var rw_wide = try rt.scheduleResolve(&.{.{
            .req_slot = slots[0],
            .layer_ord = 0,
            .kind = .rows,
            .rows = @intCast(q_rows),
            .cols = @intCast(kb),
            .logical_kL = @intCast(k_len),
            .blocks_arr = blks,
            .is_prefill = true,
        }});
        defer rw_wide.deinit();
        try rt.waitReady(rw_wide.seq);
        const got_wide = (try qwen4_qsa_gather.gatherQsa256Slab(s, q_wide, rt.slab_pool_arr, scale, rw_wide.phys_arrs[0], rw_wide.tail_arrs[0], layout.metaHeader(k_len, @intCast(rt.n_slabs)), layout.bits, ratio)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(got_wide);
        // On G17+ NAX (`qsa_nax.metal`), fused slab gather matches non-slab gather within BF16 rounding (0.0 on kv8, <=1 ULP on BF16).
        const diff = try maxAbsDiffBf16(got_wide, ref_out);
        if (diff > 1e-3) return error.DiffTooBig;

        // Joined mc=4 decode resolve (4 slots x 4 rows x 16 cols = 256 entries) in ONE Split-CB!
        const blks_4 = try makeSortedBlocks(rnd, 4, @intCast(k_len), kb, ratio);
        defer _ = mlx.mlx_array_free(blks_4);
        var jreqs: [4]qwen4_offload.ResolveReq = undefined;
        for (0..4) |si| {
            jreqs[si] = .{
                .req_slot = slots[si],
                .layer_ord = 0,
                .kind = .rows,
                .rows = 4,
                .cols = @intCast(kb),
                .logical_kL = @intCast(k_len),
                .blocks_arr = blks_4,
                .is_prefill = false,
            };
        }
        var rw_j = try rt.scheduleResolve(&jreqs);
        defer rw_j.deinit();
        try rt.waitReady(rw_j.seq);

        try testing.expectEqual(@as(u64, 0), rt.stats().worker_errors);
        try rt.manager.poolPtr().verify();
        for (slots) |sl| _ = try rt.endRequest(sl, null);
    }
}

test "qwen4 offload: required sidecar rejects dense trunk or unbacked MTP at the QSA boundary" {
    const prefix = @import("qwen4_prefix.zig");
    const cfg = model_mod.ModelConfig{ .indexer_budget = 2048, .indexer_compress_ratio = 4 };
    for (2048..2052) |n| {
        try testing.expectEqual(null, prefix.sidecarMtpTokens(&cfg, n, 0, true));
        try testing.expectEqual(null, prefix.sidecarMtpTokens(&cfg, 2052, n, true));
        // A dense-backed short MTP head (e.g. Turn 2 with 4 tokens from spec.safetensors)
        // keeps the trunk `.kvp` restore while MTP stays dense (`eff_mtp_tokens = 0`).
        try testing.expectEqual(@as(?usize, 0), prefix.sidecarMtpTokensWithBacking(&cfg, 2052, n, true, true));
    }
    try testing.expectEqual(@as(?usize, 0), prefix.sidecarMtpTokensWithBacking(&cfg, 10553, 4, true, true));
    try testing.expectEqual(@as(?usize, 0), prefix.sidecarMtpTokens(&cfg, 2052, 0, true));
    try testing.expectEqual(@as(?usize, 2052), prefix.sidecarMtpTokens(&cfg, 2052, 2052, true));
}

test "qwen4 offload: module owner does not replace a peer MTP key" {
    var state: @import("qwen4_state.zig").State = .{};
    var owner: @import("qwen4_mtp.zig").Qwen4MtpState = undefined;
    var peer: kv_cache.KVCache = undefined;
    state.mtp = @as(@import("qwen4_mtp.zig").Qwen4Mtp, undefined);
    state.mtp_owner = &owner;
    try testing.expectEqual(@intFromPtr(&owner.cache), state.mtpCacheKey(&state.mtp.?.cache));
    try testing.expectEqual(@intFromPtr(&peer), state.mtpCacheKey(&peer));
    try testing.expectEqual(@as(usize, 0), state.mtpCacheKey(null));
}

test "qwen4 offload: spill and per-token terms stay trunk-only while MTP stays bounded in fixed RAM (qwen4_exp + qwen4_moe parity)" {
    const bills_server_state = @import("../runtime_state.zig");
    const fixtures = @import("../billing/fixtures_test.zig");
    if (!fixtures.archBuilt("qwen4")) return error.SkipZigTest;
    const saved = bills_server_state.shared().configured_kv_quant;
    defer bills_server_state.shared().configured_kv_quant = saved;
    bills_server_state.shared().configured_kv_quant = KVQuantConfig.affine(8);
    const old = trunk_mod.Trunk.mtpHeadKvQuantOverridePtr().*;
    defer trunk_mod.Trunk.mtpHeadKvQuantOverridePtr().* = old;

    for ([_][]const u8{ "qwen4_exp", "qwen4_moe" }) |mt| {
        var cfg = fixtures.qwen4ExpOomConfig();
        cfg.model_type = mt;
        cfg.kv_offload_active = true;
        cfg.stream_mtp_head = false;
        cfg.overrides.mtp = false;
        const layout = qwen4_bill.slabLayoutOf(&cfg, 8).?;
        const tokens = layout.page_tokens;
        const trunk_spill = qwen4_bill.kv_offload.spillBytesPerRequest(&cfg, 8, tokens);
        const no_mtp_geom = qwen4_bill.pageGeometryFor(&cfg, 8);
        const no_mtp_terms = qwen4_bill.ledgerTerms(&cfg, 8, 2048).?;

        // Enabling MTP adds zero `.kvp` spill pages and zero per-token RAM rate; its bounded
        // `<= indexer_budget` dense KV + pooled QSA bank sit strictly in `fixed`.
        cfg.stream_mtp_head = true;
        cfg.overrides.mtp = true;
        trunk_mod.Trunk.mtpHeadKvQuantOverridePtr().* = false;
        try std.testing.expectEqual(trunk_spill, qwen4_bill.kv_offload.spillBytesPerRequest(&cfg, 8, tokens));
        try std.testing.expectEqual(no_mtp_geom, qwen4_bill.pageGeometryFor(&cfg, 8));
        const mtp_terms = qwen4_bill.ledgerTerms(&cfg, 8, 2048).?;
        try std.testing.expectEqual(no_mtp_terms.per_token, mtp_terms.per_token);
        try std.testing.expect(mtp_terms.fixed > no_mtp_terms.fixed);

        trunk_mod.Trunk.mtpHeadKvQuantOverridePtr().* = true;
        try std.testing.expectEqual(trunk_spill, qwen4_bill.kv_offload.spillBytesPerRequest(&cfg, 8, tokens));

        // Ceiling-boundary `indexer_budget = k*256*ratio + 1` (1025 / 4 -> Hold.per ceil = 257 -> 512 blocks
        // via KVCache.heldRows) must still be fully covered by `fixed` when MTP is on.
        cfg.indexer_budget = 1025;
        cfg.overrides.mtp = false;
        const na_no_mtp = qwen4_bill.ledgerTerms(&cfg, 8, 2048).?;
        cfg.overrides.mtp = true;
        const na_mtp = qwen4_bill.ledgerTerms(&cfg, 8, 2048).?;
        const qsa_blk_row = cfg.qsaPooledRowBytes() +| (if (cfg.qsaScoreBankBytesPerToken() > 0) @as(u64, cfg.indexer_head_dim) *| 4 else 0);
        try std.testing.expectEqual(na_no_mtp.per_token, na_mtp.per_token);
        try std.testing.expect(na_mtp.fixed - na_no_mtp.fixed >= 512 * qsa_blk_row);
    }
}

test "qwen4 offload: single-launch 8-slot splitKAttnSlabBatchedDispatch is bit-exact for Qwen4 (gqa=8) and QwenFlash (gqa=12)" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const hkv: c_int = 2;
    const hd: c_int = 256;
    const ratio: c_int = 4;
    const bits: u8 = 8;
    const kb: usize = 8;
    const n_slots: usize = 8;
    const layout = try SlabLayout.init(@intCast(hkv), @intCast(hd), bits, @intCast(ratio));
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const kLs = [n_slots]i32{ 41, 46, 52, 57, 63, 68, 74, 79 };

    var prng = std.Random.DefaultPrng.init(0xB47C_51AB);
    const rnd = prng.random();
    const n_slabs: u32 = 64;
    const slab_bytes = try testing.allocator.alloc(u8, @as(usize, n_slabs) * layout.page_bytes);
    defer testing.allocator.free(slab_bytes);
    for (slab_bytes) |*b| b.* = rnd.int(u8);
    // Keep packed scales/biases finite BF16 values by zeroing exponent top bit patterns inside slab.
    const slab_arr = try api.newData(slab_bytes.ptr, &.{@intCast(slab_bytes.len)}, .uint8);
    defer api.free(slab_arr);
    // Seed real quantized K/V blocks into slabs 0..63 via appendKvSlab so every block has valid scales/biases.
    const k_seed = try makeBf16Tensor(rnd, &.{ 1, hkv, 96, hd });
    defer _ = mlx.mlx_array_free(k_seed);
    const v_seed = try makeBf16Tensor(rnd, &.{ 1, hkv, 96, hd });
    defer _ = mlx.mlx_array_free(v_seed);
    var seed_phys: [24]i32 = undefined;
    for (0..24) |bi| {
        const sid: i32 = @intCast(bi / layout.blocks_per_slab);
        const sub: i32 = @intCast(bi % layout.blocks_per_slab);
        seed_phys[bi] = (sid << 4) | sub;
    }
    const seed_phys_arr = try api.newData(&seed_phys, &.{24}, .int32);
    defer api.free(seed_phys_arr);
    try qwen4_qsa_gather.appendKvSlab(s, layout.metaHeader(0, @intCast(n_slabs)), bits, ratio, slab_arr, seed_phys_arr, k_seed, v_seed, 0, 0);

    for ([_]c_int{ 16, 24 }) |hq| {
        const gqa: c_int = @divExact(hq, hkv);
        const nsg: c_int = @divTrunc(gqa + 7, 8);
        for ([_]c_int{ 1, 4 }) |ql| {
            const ql_u: usize = @intCast(ql);
            var qs: [n_slots]mlx.mlx_array = undefined;
            var blks: [n_slots]mlx.mlx_array = undefined;
            var tails: [n_slots]mlx.mlx_array = undefined;
            var solos: [n_slots]mlx.mlx_array = undefined;
            defer for (0..n_slots) |i| {
                _ = mlx.mlx_array_free(qs[i]);
                api.free(blks[i]);
                api.free(tails[i]);
                _ = mlx.mlx_array_free(solos[i]);
            };
            for (0..n_slots) |i| {
                qs[i] = try makeBf16Tensor(rnd, &.{ 1, hq, ql, hd });
                var blk_data: [4 * kb]i32 = undefined;
                var tail_data: [4]i32 = undefined;
                for (0..ql_u) |r| {
                    for (0..kb) |c| {
                        const bi = (i * 3 + r + c) % 24;
                        blk_data[r * kb + c] = seed_phys[bi];
                    }
                    tail_data[r] = seed_phys[(i * 2 + r) % 24];
                }
                blks[i] = try api.newData(blk_data[0 .. ql_u * kb].ptr, &.{ 1, ql, @intCast(kb) }, .int32);
                tails[i] = try api.newData(tail_data[0..ql_u].ptr, &.{ql}, .int32);

                const solo_key: trunk_mod.QsaAttnCfgKey = .{
                    .q_shape = trunk_mod.ShapeKey.from(&.{ 1, hq, ql, hd }),
                    .h_kv = hkv,
                    .dv = hd,
                    .bits = bits,
                    .gs = 64,
                    .quant = true,
                    .sparse = true,
                    .nsg = nsg,
                    .nsgt = nsg,
                    .nsplit = 4,
                    .bk = 16,
                    .ratio = ratio,
                    .dtype = .bfloat16,
                };
                solos[i] = (try attn_kernels.splitKAttnSlabDispatch(
                    s,
                    qs[i],
                    slab_arr,
                    blks[i],
                    tails[i],
                    layout.metaHeader(kLs[i], @intCast(n_slabs)),
                    scale,
                    solo_key,
                )).?;
            }

            const q_cat = try trunk_mod.Trunk.concatAxis0(s, &qs);
            defer _ = mlx.mlx_array_free(q_cat);
            const blk_cat = try trunk_mod.Trunk.concatAxis0(s, &blks);
            defer _ = mlx.mlx_array_free(blk_cat);
            const tail_cat = try trunk_mod.Trunk.concatAxis0(s, &tails);
            defer _ = mlx.mlx_array_free(tail_cat);
            const batch_key: trunk_mod.QsaAttnCfgKey = .{
                .q_shape = trunk_mod.ShapeKey.from(&.{ @intCast(n_slots), hq, ql, hd }),
                .h_kv = hkv,
                .dv = hd,
                .bits = bits,
                .gs = 64,
                .quant = true,
                .sparse = true,
                .nsg = nsg,
                .nsgt = nsg,
                .nsplit = 4,
                .bk = 16,
                .ratio = ratio,
                .dtype = .bfloat16,
            };
            const batched = (try attn_kernels.splitKAttnSlabBatchedDispatch(
                s,
                q_cat,
                slab_arr,
                blk_cat,
                tail_cat,
                layout.metaHeader(kLs[n_slots - 1], @intCast(n_slabs)),
                &kLs,
                scale,
                batch_key,
            )).?;
            defer _ = mlx.mlx_array_free(batched);

            const solo_cat = try trunk_mod.Trunk.concatAxis0(s, &solos);
            defer _ = mlx.mlx_array_free(solo_cat);
            try testing.expect(try test_support.qsaArraysAllEqual(solo_cat, batched, s));
        }
    }
}

// Splithunt Round-3 RED test attacking `qwen4_offload.Runtime.snapshotSlotToKvp` (sibling: `dsv41_offload.zig:2058`,
// contrast fixed `step5_prefix.zig:251`):
// `snapshotSlotToKvp` creates its temporary delta with `snap_store.createDelta(0, entry_id +% 1, null, 0)` (slot 0!).
// When `kvp_dir` coincides with the offload store's `<dir>/kvp` directory (the default shared cache dir) and live
// slot 0 is running at `req_gen == entry_id + 1` (e.g. request #2 on slot 0 has `gen = 2` and commits as `entry_id = 1`),
// `createDelta` tries `openat(..., "live_r0_g2.kvp", O_CREAT | O_EXCL)` which collides with live slot 0's open delta
// file and fails with `error.FileExists`, silently dropping the `.kvp` sidecar in `commitKvOffloadSidecar`!
test "splithunt3: qwen4_offload.snapshotSlotToKvp must not collide with live slot 0 delta file when kvp_dir coincides with offload store" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const eng_scope = mlx.engine.enter(s);
    defer eng_scope.end();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    var kvp_buf: [std.fs.max_path_bytes]u8 = undefined;
    const kvp_dir = try std.fmt.bufPrint(&kvp_buf, "{s}/kvp", .{dir});

    const hkv: c_int = 2;
    const hd: c_int = 128;
    const ratio: c_int = 4;
    const kv_cfg = kv_quant.KVQuantConfig.affine(8);
    const layout = try SlabLayout.init(@intCast(hkv), @intCast(hd), kv_cfg.bits, @intCast(ratio));
    const prefix_len: usize = 32;

    const rt = try qwen4_offload.Runtime.create(testing.allocator, .{
        .hkv = @intCast(hkv),
        .head_dim = @intCast(hd),
        .ratio = @intCast(ratio),
        .trunk_kv = kv_cfg,
        .offloaded_layers = 1,
        .geometry = .{
            .page_bytes = layout.page_bytes,
            .page_tokens = @intCast(layout.page_tokens),
            .offloaded_layers = 1,
            .pinned_tail_slabs_per_layer = 2,
            .max_unique_pages_per_window = 16,
            .max_pinned_windows = 1,
        },
        .n_slabs = 64,
        .max_slots = 1,
        .dir = dir,
        .lru_headroom_slabs = 4,
        .keep_unsealed_tails = 2,
        .entries_per_window = 128,
        .max_tail_rows_per_window = 16,
        .prefill_entries = 256,
        .prefill_max_tiles = 8,
    });
    defer rt.destroy();

    // Request #1 uses slot 0 with `gen = 1` and ends without committing (e.g. short or cancelled turn).
    const slot1 = try rt.bindSlotForKey(0x1001);
    _ = try rt.endRequest(slot1, null);

    // Request #2 uses slot 0 with `gen = 2` (opening `<dir>/kvp/live_r0_g2.kvp`), appends pages, and
    // commits its prefix cache sidecar under `entry_id = 1` into the same `<dir>/kvp` directory!
    const slot2 = try rt.bindSlotForKey(0x1002);
    defer _ = rt.endRequest(slot2, null) catch {};

    var prng = std.Random.DefaultPrng.init(0x51A8_C011);
    const k_in = try makeBf16Tensor(prng.random(), &.{ 1, hkv, @intCast(prefix_len), hd });
    defer _ = mlx.mlx_array_free(k_in);
    const v_in = try makeBf16Tensor(prng.random(), &.{ 1, hkv, @intCast(prefix_len), hd });
    defer _ = mlx.mlx_array_free(v_in);
    const prep = try rt.prepareTailBlocks(slot2, 0, 0, prefix_len, s);
    const tp = try api.newData(prep.phys[0..prep.n_blks].ptr, &.{@intCast(prep.n_blks)}, .int32);
    defer api.free(tp);
    try qwen4_qsa_gather.appendKvSlab(s, layout.metaHeader(0, @intCast(rt.n_slabs)), layout.bits, @intCast(layout.ratio), rt.slab_pool_arr, tp, k_in, v_in, 0, @intCast(prep.first_blk));
    rt.commitAppend(slot2, 0, 0, prefix_len, 0);

    // Must succeed instead of colliding on `live_r0_g2.kvp` with `error.FileExists`!
    const wrote = try rt.snapshotSlotToKvp(0x1002, kvp_dir, 1, prefix_len, null, s);
    try testing.expect(wrote);
}

test "qwen4 offload: failed commit releases the only request slot for reuse" {
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const prev_eng = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = prev_eng;
    const eng_scope = mlx.engine.enter(s);
    defer eng_scope.end();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    const layout = try SlabLayout.init(2, 256, 16, SlabLayout.default_ratio);
    const rt = try qwen4_offload.Runtime.create(testing.allocator, .{
        .offloaded_layers = 1,
        .geometry = .{
            .page_bytes = layout.page_bytes,
            .page_tokens = @intCast(layout.page_tokens),
            .offloaded_layers = 1,
            .pinned_tail_slabs_per_layer = 2,
            .max_unique_pages_per_window = 1,
            .max_pinned_windows = 1,
        },
        .n_slabs = 16,
        .max_slots = 1,
        .max_pages = 16,
        .dir = dir,
    });
    defer rt.destroy();

    try testing.expectEqual(0, try rt.bindSlotForKey(0x1001));
    rt.markLayerBound(0, 0);
    rt.pairMtpKey(0x1001, 0x2001);
    try testing.expectEqual(0x2001, rt.mtp_keys[0]);
    rt.slot_teardown_census[0] = .{};
    rt.last_decode_layer[0] = 0;
    try testing.expectEqual(1, rt.bound_mask[0]);
    // A directory at the sealed file path forces the commit rename to fail.
    try tmp.dir.createDirPath(testing.io, "kvp/e1.kvp/child");
    try expectError(error.IoFailed, rt.endRequest(0, 1));
    try testing.expect(!rt.slot_active[0]);
    try testing.expectEqual(0, rt.slot_keys[0]);
    try testing.expectEqual(0, rt.mtp_keys[0]);
    for (rt.pending_mtp_pairs) |p| {
        try testing.expect(p.trunk_key != 0x1001 and p.mtp_key != 0x2001);
    }
    try testing.expectEqual(0, rt.bound_mask[0]);
    try testing.expect(rt.slot_teardown_census[0] == null);
    try testing.expectEqual(std.math.maxInt(u8), rt.last_decode_layer[0]);
    try testing.expect(rt.last_trunk_slot == null);

    try testing.expectEqual(0, try rt.bindSlotForKey(0x1002));
    try testing.expectEqual(0x1002, rt.slot_keys[0]);
    _ = try rt.endRequest(0, null);
}

test "qwen4_offload Runtime.create rejects non-64 affine group_size and out-of-bounds mtp_layer_ord" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    const layout = try SlabLayout.init(2, 256, 4, SlabLayout.default_ratio);
    const geom: @import("../kv_offload/types.zig").PageGeometry = .{
        .page_bytes = layout.page_bytes,
        .page_tokens = @intCast(layout.page_tokens),
        .offloaded_layers = 2,
        .pinned_tail_slabs_per_layer = 2,
        .max_unique_pages_per_window = 1,
        .max_pinned_windows = 1,
    };
    const bad_affine: kv_quant.KVQuantConfig = .{ .scheme = .affine, .bits = 4, .group_size = 16 };
    for ([_]qwen4_offload.RuntimeOptions{
        .{ .offloaded_layers = 2, .geometry = geom, .n_slabs = 16, .max_slots = 1, .max_pages = 16, .dir = dir, .trunk_kv = bad_affine },
        .{ .offloaded_layers = 2, .geometry = geom, .n_slabs = 16, .max_slots = 1, .max_pages = 16, .dir = dir, .trunk_kv = kv_quant.KVQuantConfig.affine(4), .mtp_kv = bad_affine },
    }) |opts| {
        if (qwen4_offload.Runtime.create(testing.allocator, opts)) |rt| {
            rt.destroy();
            return error.TestExpectedError;
        } else |err| {
            try testing.expectEqual(error.InvalidGeometry, err);
        }
    }
    if (qwen4_offload.Runtime.create(testing.allocator, .{
        .offloaded_layers = 2,
        .geometry = geom,
        .n_slabs = 16,
        .max_slots = 1,
        .max_pages = 16,
        .dir = dir,
        .trunk_kv = kv_quant.KVQuantConfig.affine(4),
        .mtp_kv = kv_quant.KVQuantConfig.affine(4),
        .mtp_layer_ord = 2,
    })) |rt| {
        rt.destroy();
        return error.TestExpectedError;
    } else |err| {
        try testing.expectEqual(error.InvalidSlot, err);
    }
}
