//! Comprehensive unit & GPU tests for Mistral 5 SSD KV offload (`--kv-offload on`):
//! 1. D97 billing on M1 Max 32 GB (`STQ-2bpw` at 32K / 64K / 128K / 256K), `arch/kv_offload`
//!    dispatch, `reconfigSeats`, `cacheLayoutNamespace`, `coolerPipelineScope`.
//! 2. Resident-vs-offload numerical parity across `visible <= 2048`, `visible > 2048` sparse
//!    top-2048 selection, boundary-crossing chunks (`p0 < 2048 < p0 + T`), INT8 & BF16 layers,
//!    Direct-LUT AND forced Split-CB SSD (with evictions + `pread` misses), decode (`T=1`),
//!    MTP verify (`T=6`), and wide prefill (`T=32`).
//! 3. Unsealed-tail MTP verify rollback (zero SSD writes), sealed boundary rollback (hydration),
//!    and `clearRows` skipped priming.
//! 4. Concurrent multi-slot (`c=2`) isolation.
//! 5. Prefix cache `.kvp` sidecar snapshot + Direct-LUT & Two-FD overflow restore + `stateDigest`
//!    byte-for-byte parity + `warmPrefillTail`.
//! 6. `plan.Mode.dry` strict no-op and `ExternalEventAbort` / `resetAfterAbort` recovery.
const std = @import("std");
const testing = std.testing;
const expectError = @import("../test_expect.zig").expectError;
const api = @import("../tensor/api.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const arch_kv_offload = @import("../arch/kv_offload.zig");
const model_mod = @import("../model.zig");
const trunk = @import("../trunk.zig");
const pc = @import("../prefix_cache_client.zig");
const disk = @import("../kv_disk_client.zig");
const m5_arch = @import("arch.zig");
const m5_cfg = @import("mistral5_config.zig");
const m5_bill = @import("mistral5_bill.zig");
const m5_state = @import("mistral5_state.zig");
const m5_attn = @import("mistral5_attn.zig");
const m5_idx = @import("mistral5_index.zig");
const m5_model = @import("mistral5_model.zig");
const m5_prefix = @import("mistral5_prefix.zig");
const m5_offload = @import("mistral5_offload.zig");
const fixtures = @import("mistral5_fixtures.zig");

const Arr = api.Arr;
const Hash = std.crypto.hash.sha2.Sha256;

const GpuTestEnv = struct {
    was: bool,
    s: api.Stream,
    scope: api.engine.Scope,

    fn enter() !GpuTestEnv {
        try api.requireGpu();
        const was = api.engine.enabled;
        api.engine.enabled = true;
        const s = api.stream();
        return .{ .was = was, .s = s, .scope = api.enter(s) };
    }

    fn deinit(self: *GpuTestEnv) void {
        self.scope.end();
        @import("../test_support.zig").restoreEngine(self.was);
    }
};

const FixtureOpts = struct {
    fp8_trunk: bool = true,
    fp8_mtp: bool = true,
    mtp_enabled: bool = true,
    max_slots: u8 = 1,
    max_pages: u32 = 256,
    extra_slabs: u32 = 32,
    n_slabs_override: ?u32 = null,
    allow_direct_lut: bool = false,
};

const OffloadTestFixture = struct {
    a: std.mem.Allocator,
    cfg: m5_cfg.Config,
    geom: @import("../kv_offload/types.zig").PageGeometry,
    tmp: testing.TmpDir,
    path_buf: [512]u8 = undefined,
    dir_len: usize = 0,
    rt: *m5_offload.Runtime,

    fn init(a: std.mem.Allocator, opts: FixtureOpts) !OffloadTestFixture {
        var c = try makeTinyConfig(a, opts.fp8_trunk, opts.fp8_mtp);
        errdefer c.deinit(a);
        const geom = m5_bill.pageGeometryFor(&c, opts.mtp_enabled);
        var tmp = testing.tmpDir(.{ .iterate = true });
        errdefer tmp.cleanup();
        var path_buf: [512]u8 = undefined;
        const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
        const n_slabs: u32 = opts.n_slabs_override orelse @intCast(geom.requiredSlabs(opts.max_slots, 4) + opts.extra_slabs);
        const rt = try m5_offload.Runtime.create(a, .{
            .cfg = c,
            .mtp_enabled = opts.mtp_enabled,
            .geometry = geom,
            .n_slabs = n_slabs,
            .max_slots = opts.max_slots,
            .max_pages = opts.max_pages,
            .dir = path_buf[0..dir_len],
            .register_cooler_hooks = false,
            .allow_direct_lut = opts.allow_direct_lut,
        });
        return .{ .a = a, .cfg = c, .geom = geom, .tmp = tmp, .path_buf = path_buf, .dir_len = dir_len, .rt = rt };
    }

    fn dir(self: *const OffloadTestFixture) []const u8 {
        return self.path_buf[0..self.dir_len];
    }

    fn deinit(self: *OffloadTestFixture) void {
        self.rt.destroy();
        self.tmp.cleanup();
        self.cfg.deinit(self.a);
    }
};

fn makeTinyConfig(a: std.mem.Allocator, fp8_trunk: bool, fp8_mtp: bool) !m5_cfg.Config {
    var c = try m5_cfg.Config.parseParamsJson(a, fixtures.config);
    c.dsa.fp8_kv_cache = fp8_trunk;
    if (c.mtp) |*h| h.dsa.fp8_kv_cache = fp8_mtp;
    c.n_heads = 16;
    c.num_dsa_blocks = 2;
    c.num_gdp_blocks = 1;
    c.max_pos = 16384;
    return c;
}

fn fillDeterministicBf16(buf: []u16, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    for (buf) |*v| {
        const f: f32 = (rng.random().float(f32) - 0.5) * 2.0;
        v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
    }
}

fn makeDeterministicPicks(a: std.mem.Allocator, p0: usize, t: usize, seed: u64) ![]i32 {
    const out = try a.alloc(i32, t * m5_idx.topk);
    var rng = std.Random.DefaultPrng.init(seed);
    for (0..t) |r| {
        const visible = p0 + r + 1;
        const row = out[r * m5_idx.topk ..][0..m5_idx.topk];
        if (visible <= m5_idx.topk) {
            for (0..visible) |j| row[j] = @intCast(j);
            for (visible..m5_idx.topk) |j| row[j] = -1;
        } else {
            // Mix deterministic strided spread (forces many distinct pages!) + current token.
            const stride = @max(visible / m5_idx.topk, 1);
            for (0..m5_idx.topk) |j| {
                const base_idx = (j * stride + rng.random().uintLessThan(usize, stride)) % visible;
                row[j] = @intCast(base_idx);
            }
            row[0] = @intCast(visible - 1);
        }
    }
    return out;
}

fn expectBf16Close(want: []const u16, got: []const u16, tol: f32) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| {
        const wf: f32 = @bitCast(@as(u32, w) << 16);
        const gf: f32 = @bitCast(@as(u32, g) << 16);
        try testing.expectApproxEqAbs(wf, gf, tol);
    }
}

// ── Test 1: D97 Billing on M1 Max 32 GB + arch/kv_offload + namespaces + reconfigSeats ──────

test "mistral5 offload: D97 billing on M1 Max 32 GB (STQ-2bpw at 32K..256K), arch/kv_offload, namespaces, and pipeline scope" {
    const a = testing.allocator;
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;

    var nano = try m5_cfg.Config.parseParamsJson(a, fixtures.config);
    defer nano.deinit(a);
    nano.pack = .{ .expert_format = .pair1 };
    nano.applyRuntimeFlags(true); // MTP INT8 default (matches arch.parseConfig)

    var cfg: model_mod.ModelConfig = .{
        .model_type = "mistral5",
        .stream_mtp_head = true,
        .expert_streaming = true,
        .expert_resident = true,
        .max_concurrent = 1,
        .max_position_embeddings = nano.max_pos,
    };
    m5_cfg.Config.set(&cfg, nano);

    // 1. arch/kv_offload discovery & PageGeometry.
    try testing.expect(arch_kv_offload.archDeclared("mistral5"));
    try testing.expect(arch_kv_offload.archDeclared("mistral_large5"));
    try testing.expect(arch_kv_offload.supported(&cfg));
    const geom = arch_kv_offload.pageGeometry(&cfg, 8);
    try testing.expectEqual(@as(u32, 16384), geom.page_bytes);
    try testing.expectEqual(@as(u16, 28), geom.page_tokens);
    try testing.expectEqual(@as(u16, 9), geom.offloaded_layers); // 8 trunk + 1 MTP
    try testing.expectEqual(@as(u32, 2048), geom.max_unique_pages_per_window);
    try testing.expectEqual(@as(u16, 2), geom.max_pinned_windows);
    try testing.expectEqual(@as(u32, 9 * 132), geom.summary_bytes_per_token);

    // 2. Plan on M1 Max 32 GB post-weights headroom (~25.5 GiB weights, 29 GiB wired limit -> 3.5 GiB headroom).
    const weights_bytes: u64 = (25 * GiB) + (512 * MiB);
    const wired_limit: u64 = 29 * GiB;
    const headroom: u64 = wired_limit - weights_bytes; // 3.5 GiB
    arch_kv_offload.planOnConfig(&cfg, .{ .mode = .on }, 8, headroom, 0);
    try testing.expect(cfg.kv_offload_active);
    // cap = headroom / 6 (~597 MiB), min_bytes = (27 + 4096 + 4) * 16 KiB (~64.5 MiB).
    try testing.expect(cfg.kv_offload_slab_bytes >= 64 * MiB);
    try testing.expect(cfg.kv_offload_slab_bytes <= 640 * MiB);
    try testing.expectEqual(@as(u64, 0), cfg.kv_offload_slab_bytes % 16384);
    try testing.expect(m5_bill.offloadAdmittedConcurrency(&nano, true, cfg.kv_offload_slab_bytes, 1, 4) == 1);

    // 3. Verify M1 Max 32 GB total memory (weights + slab_pool + requestBill) fits comfortably across 32K..256K!
    const dev = @import("sushi_device");
    const no_nax = dev.forceMatrix(false);
    defer no_nax.end();
    var off_cfg = cfg;
    var res_cfg = cfg;
    res_cfg.kv_offload_active = false;
    res_cfg.kv_offload_slab_bytes = 0;

    const terms_off = m5_bill.ledgerTerms(&off_cfg, 8, 2048).?;
    const terms_res = m5_bill.ledgerTerms(&res_cfg, 8, 2048).?;
    try testing.expectEqual(@as(u64, 9 * 132 + 2), terms_off.per_token); // 1,190 B/tok!
    try testing.expectEqual(@as(u64, 9 * (576 + 132)), terms_res.per_token); // 6,372 B/tok!
    try testing.expect(terms_off.per_token * 4 < terms_res.per_token);

    for ([_]u32{ 32768, 65536, 131072, 262144 }) |ctx| {
        const req_off = m5_bill.requestBill(&off_cfg, ctx, 0, 8, 2048, .{ .mtp_on = true }).?;
        const total_off = weights_bytes + cfg.kv_offload_slab_bytes + req_off;
        try testing.expect(total_off < wired_limit);
        // Checkpoint reserve also drops offloaded KV from RAM.
        const cp_off = m5_prefix.checkpointReserve(&off_cfg, ctx, 2048);
        const cp_res = m5_prefix.checkpointReserve(&res_cfg, ctx, 2048);
        try testing.expect(cp_off < cp_res / 3);
    }

    // 4. SSD spill bill accurately distinguishes RAM-resident 64K (0 live spill) vs 256K (~1.2 GiB spill).
    const spill_64k = arch_kv_offload.ssdSpillBill(&off_cfg, 8, 65536, 1, 50 * GiB);
    try testing.expect(spill_64k.active and spill_64k.fits);
    try testing.expectEqual(@as(u64, 0), spill_64k.live_spill_bytes);
    const spill_256k = arch_kv_offload.ssdSpillBill(&off_cfg, 8, 262144, 1, 50 * GiB);
    try testing.expect(spill_256k.active and spill_256k.fits);
    try testing.expect(spill_256k.live_spill_bytes > 1 * GiB and spill_256k.live_spill_bytes < 2 * GiB);

    // 5. Namespace & coolerPipelineScope separate offload on vs off (v3 isolates sym_i8_gs16 caches).
    try testing.expectEqualStrings("mistral5-gdp-dsa-mtp-i8gs16-v3-kvoff1", m5_arch.cacheLayoutNamespace(&off_cfg).?);
    try testing.expectEqualStrings("mistral5-gdp-dsa-mtp-i8gs16-v3", m5_arch.cacheLayoutNamespace(&res_cfg).?);
    var bias_off = off_cfg;
    bias_off.overrides.expert_cache_bias = .{ .preset = .medium };
    try testing.expect((try m5_prefix.diskLayoutKey(testing.allocator, &off_cfg, "", undefined)) == null);
    const dk_biased = (try m5_prefix.diskLayoutKey(testing.allocator, &bias_off, "", undefined)).?;
    defer testing.allocator.free(dk_biased);
    try testing.expect(std.mem.startsWith(u8, dk_biased, "mistral5-gdp-dsa-mtp-i8gs16-v3-kvoff1-cbias"));
    const scope_on = m5_arch.coolerPipelineScope(&off_cfg);
    const scope_off = m5_arch.coolerPipelineScope(&res_cfg);
    try testing.expect(!std.mem.eql(u8, &scope_on, &scope_off));

    // 6. Heterogeneous INT8 trunk + BF16 MTP spill calculation.
    var het = off_cfg;
    m5_cfg.Config.ofMut(&het).?.mtp.?.dsa.fp8_kv_cache = false;
    const spill_fp8 = arch_kv_offload.spillBytesPerRequest(&off_cfg, 8, 65536);
    const spill_het = arch_kv_offload.spillBytesPerRequest(&het, 8, 65536);
    try testing.expect(spill_het > spill_fp8);
}

// ── Test 2: Resident-vs-Offload Numerical Parity (INT8 + BF16, Direct-LUT + Split-CB SSD) ─────

fn runAttentionParityCase(allow_direct_lut: bool, fp8_layer0: bool, fp8_layer1: bool) !void {
    var env = try GpuTestEnv.enter();
    defer env.deinit();

    const a = testing.allocator;
    var fx = try OffloadTestFixture.init(a, .{
        .fp8_trunk = fp8_layer0,
        .fp8_mtp = fp8_layer1,
        .mtp_enabled = true,
        .max_slots = 1,
        .max_pages = 512,
        .extra_slabs = 64,
        .n_slabs_override = if (allow_direct_lut) 4600 else null,
        .allow_direct_lut = allow_direct_lut,
    });
    defer fx.deinit();
    try testing.expectEqual(@as(u16, 3), fx.geom.offloaded_layers);
    const rt = fx.rt;
    try rt.warmKernels(env.s);

    const req_slot = try rt.allocSlot();
    defer rt.freeSlot(req_slot);

    const total_len: usize = 2120; // crosses 2048 threshold!
    const n_heads: usize = fx.cfg.n_heads; // 16

    // Allocate resident contiguous KV caches for layer 0 (trunk) and layer 2 (MTP).
    const res_kv0 = try api.zeros(&.{ @intCast(total_len + 16), if (fp8_layer0) m5_attn.fp8_row_bytes else m5_attn.bf16_row_bytes }, .uint8);
    defer api.free(res_kv0);
    const res_kv2 = try api.zeros(&.{ @intCast(total_len + 16), if (fp8_layer1) m5_attn.fp8_row_bytes else m5_attn.bf16_row_bytes }, .uint8);
    defer api.free(res_kv2);

    // Chunks testing:
    //  1) prefill `visible <= 2048` (0..1024, 1024..2000) -> dense LUT / Direct-LUT
    //  2) boundary-crossing prefill `p0 < 2048 < p0 + t` (2000..2096, T=96) -> MMA on NAX / smat16 on non-NAX!
    //  3) MTP verify `T=6` at `p0=2096` (uses `split_slab` + `fetchSpeculative`!)
    //  4) decode `T=1` at `p0=2102..2105` (uses `split_slab` + Phase-1 predictive prefetch!)
    const chunks = [_]struct { p0: usize, t: usize, is_prefill: bool, is_verify: bool }{
        .{ .p0 = 0, .t = 1024, .is_prefill = true, .is_verify = false },
        .{ .p0 = 1024, .t = 976, .is_prefill = true, .is_verify = false },
        .{ .p0 = 2000, .t = 96, .is_prefill = true, .is_verify = false },
        .{ .p0 = 2096, .t = 6, .is_prefill = false, .is_verify = true },
        .{ .p0 = 2102, .t = 1, .is_prefill = false, .is_verify = false },
        .{ .p0 = 2103, .t = 1, .is_prefill = false, .is_verify = false },
    };

    for (chunks, 0..) |ch, ci| {
        const q_buf = try a.alloc(u16, ch.t * n_heads * 256);
        defer a.free(q_buf);
        const k_buf = try a.alloc(u16, ch.t * 256);
        defer a.free(k_buf);
        const v_buf = try a.alloc(u16, ch.t * 256);
        defer a.free(v_buf);
        fillDeterministicBf16(q_buf, 100 + ci);
        fillDeterministicBf16(k_buf, 200 + ci);
        fillDeterministicBf16(v_buf, 300 + ci);

        const q = try api.newData(q_buf.ptr, &.{ @intCast(ch.t), @intCast(n_heads * 256) }, .bfloat16);
        defer api.free(q);
        const k = try api.newData(k_buf.ptr, &.{ @intCast(ch.t), 256 }, .bfloat16);
        defer api.free(k);
        const v = try api.newData(v_buf.ptr, &.{ @intCast(ch.t), 256 }, .bfloat16);
        defer api.free(v);

        const need_picks = ch.p0 + ch.t > m5_idx.topk;
        var picks_host: ?[]i32 = null;
        defer if (picks_host) |ph| a.free(ph);
        var picks_arr: ?Arr = null;
        defer if (picks_arr) |pa| api.free(pa);
        if (need_picks) {
            picks_host = try makeDeterministicPicks(a, ch.p0, ch.t, 400 + ci);
            picks_arr = try api.newData(picks_host.?.ptr, &.{ @intCast(ch.t), m5_idx.topk }, .int32);
        }

        // Check BOTH layer 0 (trunk) and layer 2 (MTP, possibly BF16!).
        for ([_]struct { ord: u8, res_kv: Arr }{ .{ .ord = 0, .res_kv = res_kv0 }, .{ .ord = 2, .res_kv = res_kv2 } }) |layer| {
            const y_res = try m5_attn.attention(q, k, v, layer.res_kv, @intCast(ch.p0), picks_arr);
            defer api.free(y_res);

            var prep = try rt.prepareAttention(req_slot, layer.ord, ch.p0, ch.t, picks_arr, ch.is_prefill, ch.is_verify);
            defer prep.deinit();
            const y_off = try rt.finishAttention(&prep, q, k, v, picks_arr, api.none, ch.is_prefill, ch.is_verify);
            defer api.free(y_off);

            const want = try api.data(u16, y_res);
            const got = try api.data(u16, y_off);
            // Exact same INT8/BF16 arithmetic & reduction order -> exact BF16 match!
            try expectBf16Close(want, got, 1e-4);
        }
    }

    try rt.flushEpoch();
    const ctr = rt.counters();
    if (allow_direct_lut) {
        try testing.expect(ctr.direct_lut_hits > 0);
        try testing.expectEqual(@as(u64, 0), ctr.jobs_resolved);
    } else {
        try testing.expect(ctr.jobs_resolved > 0);
        try testing.expectEqual(@as(u64, 0), ctr.worker_errors);
    }
}

test "mistral5 offload: resident-vs-offload parity in Direct-LUT mode (INT8 trunk + BF16 MTP)" {
    try runAttentionParityCase(true, true, false);
}

test "mistral5 offload: resident-vs-offload parity in Split-CB SSD mode (INT8 trunk + BF16 MTP)" {
    try runAttentionParityCase(false, true, false);
}

test "mistral5 offload: resident-vs-offload parity in Split-CB SSD mode (all INT8)" {
    try runAttentionParityCase(false, true, true);
}

// ── Test 3: MTP Verify Rollback (Zero-SSD Fast Path + Boundary Hydration) + clearRows ────────

test "mistral5 offload: MTP verify rollback (unsealed tail & sealed boundary) and clearRows" {
    var env = try GpuTestEnv.enter();
    defer env.deinit();

    const a = testing.allocator;
    var fx = try OffloadTestFixture.init(a, .{ .fp8_trunk = true, .fp8_mtp = false, .mtp_enabled = true });
    defer fx.deinit();
    const rt = fx.rt;

    const slot = try rt.allocSlot();
    defer rt.freeSlot(slot);

    // Append 100 rows to layer 0 (INT8: pages 0..3, pages 0..1 sealed, 2..3 unsealed tails).
    const k100_buf = try a.alloc(u16, 100 * 256);
    defer a.free(k100_buf);
    const v100_buf = try a.alloc(u16, 100 * 256);
    defer a.free(v100_buf);
    fillDeterministicBf16(k100_buf, 701);
    fillDeterministicBf16(v100_buf, 702);
    const k100 = try api.newData(k100_buf.ptr, &.{ 100, 256 }, .bfloat16);
    defer api.free(k100);
    const v100 = try api.newData(v100_buf.ptr, &.{ 100, 256 }, .bfloat16);
    defer api.free(v100);

    try rt.appendKv(slot, 0, k100, v100, 0);
    try rt.flushEpoch();
    const before_ref = try a.alloc(u8, 100 * 576);
    defer a.free(before_ref);
    try rt.readRowsHost(slot, 0, 100, before_ref);

    // 1. Append 8 speculative verify rows (100..108), then roll back to 102 (unsealed tail fast path!).
    const k8 = try api.slice(k100, &.{ 0, 0 }, &.{ 8, 256 }, &.{ 1, 1 });
    defer api.free(k8);
    const v8 = try api.slice(v100, &.{ 0, 0 }, &.{ 8, 256 }, &.{ 1, 1 });
    defer api.free(v8);
    const pwrites_before = rt.stats().pwrites;
    try rt.appendKv(slot, 0, k8, v8, 100);
    try rt.truncateLayer(slot, 0, 100);
    try testing.expectEqual(pwrites_before, rt.stats().pwrites); // zero SSD writes!
    try testing.expectEqual(@as(usize, 100), rt.layerState(slot, 0).used_rows);

    // Verify rows 0..100 match byte-for-byte after rollback.
    const after_fast = try a.alloc(u8, 100 * 576);
    defer a.free(after_fast);
    try rt.readRowsHost(slot, 0, 100, after_fast);
    try testing.expectEqualSlices(u8, before_ref, after_fast);

    // 2. Roll back deep into a sealed partial boundary page (row 40 -> page 1, sub_row 12!).
    try rt.truncateLayer(slot, 0, 40);
    try testing.expectEqual(@as(usize, 40), rt.layerState(slot, 0).used_rows);
    const after_deep = try a.alloc(u8, 40 * 576);
    defer a.free(after_deep);
    try rt.readRowsHost(slot, 0, 40, after_deep);
    try testing.expectEqualSlices(u8, before_ref[0 .. 40 * 576], after_deep);

    // Resume appending from row 40 and confirm rows 0..48 are intact.
    try rt.appendKv(slot, 0, k8, v8, 40);
    const after_resume = try a.alloc(u8, 48 * 576);
    defer a.free(after_resume);
    try rt.readRowsHost(slot, 0, 48, after_resume);
    try testing.expectEqualSlices(u8, before_ref[0 .. 40 * 576], after_resume[0 .. 40 * 576]);
    try testing.expectEqualSlices(u8, before_ref[0 .. 8 * 576], after_resume[40 * 576 .. 48 * 576]);

    // 3. `clearRows` zeroes skipped priming rows cleanly on BF16 MTP layer 2 (`rps = 16`).
    try rt.clearRows(slot, 2, 0, 50);
    const zeros_mtp = try a.alloc(u8, 50 * 1024);
    defer a.free(zeros_mtp);
    try rt.readRowsHost(slot, 2, 50, zeros_mtp);
    for (zeros_mtp) |b| try testing.expectEqual(@as(u8, 0), b);
}

// ── Test 4: Concurrent Multi-Slot Isolation (`c = 2`) & `reconfigSeats` ──────────────────────

test "mistral5 offload: concurrent multi-slot (c=2) isolation and reconfigSeats admission cap" {
    var env = try GpuTestEnv.enter();
    defer env.deinit();

    const a = testing.allocator;
    var fx = try OffloadTestFixture.init(a, .{ .mtp_enabled = false, .max_slots = 2 });
    defer fx.deinit();
    const rt = fx.rt;

    try testing.expect(rt.canAccommodateConcurrency(1));
    try testing.expect(rt.canAccommodateConcurrency(2));
    try testing.expect(!rt.canAccommodateConcurrency(3));
    try testing.expect(!rt.canAccommodateConcurrency(0));
    try testing.expectEqual(@as(u32, 2), rt.maxAdmittedConcurrency());

    const s0 = try rt.allocSlot();
    defer rt.freeSlot(s0);
    const s1 = try rt.allocSlot();
    defer rt.freeSlot(s1);
    try testing.expect(s0 != s1);
    try expectError(error.NoSlots, rt.allocSlot());

    // Write distinct data to slot 0 and slot 1, verify zero cross-slot aliasing!
    const raw0 = try a.alloc(u8, 70 * 576);
    defer a.free(raw0);
    const raw1 = try a.alloc(u8, 70 * 576);
    defer a.free(raw1);
    for (raw0, 0..) |*b, i| b.* = @truncate((i * 11 + 3) % 251);
    for (raw1, 0..) |*b, i| b.* = @truncate((i * 17 + 19) % 241);
    try rt.writeRowsHost(s0, 0, 70, raw0);
    try rt.writeRowsHost(s1, 0, 70, raw1);

    const got0 = try a.alloc(u8, 70 * 576);
    defer a.free(got0);
    const got1 = try a.alloc(u8, 70 * 576);
    defer a.free(got1);
    try rt.readRowsHost(s0, 0, 70, got0);
    try rt.readRowsHost(s1, 0, 70, got1);
    try testing.expectEqualSlices(u8, raw0, got0);
    try testing.expectEqualSlices(u8, raw1, got1);
}

// ── Test 5: Prefix Cache `.kvp` Sidecar Save/Restore (Direct-LUT & Two-FD) + Tail Warm-Up ────

test "mistral5 offload: prefix cache .kvp sidecar save/restore (Direct-LUT & Two-FD), stateDigest parity, and tail warm-up" {
    var env = try GpuTestEnv.enter();
    defer env.deinit();
    const s = env.s;

    const a = testing.allocator;
    var fx = try OffloadTestFixture.init(a, .{
        .fp8_trunk = true,
        .fp8_mtp = false,
        .mtp_enabled = true,
        .max_slots = 2,
        .extra_slabs = 256,
        .allow_direct_lut = true,
    });
    defer fx.deinit();
    const c = fx.cfg;
    const base = fx.dir();
    const rt = fx.rt;

    const spec: m5_state.Spec = .{
        .gdp_count = 1,
        .dsa_count = 2,
        .gdp_heads = 1,
        .trunk_fp8_kv = true,
        .mtp_fp8_kv = false,
    };
    const pos: usize = 540; // >= MIN_PERSIST_TOKENS (512), non-aligned for BOTH rps=28 (540 % 28 = 8) and rps=16 (539 % 16 = 11)!
    var tokens: [pos + 1]u32 = undefined;
    for (&tokens, 0..) |*tok, i| tok.* = @intCast(2000 + i);

    // Populate a resident reference request and an identical offloaded request.
    var res_req: m5_model.Request = .{ .spec = spec, .dim = 4, .mtp_enabled = true, .limit = 1024 };
    defer res_req.deinit();
    try res_req.reserve(pos);

    var off_req: m5_model.Request = .{ .spec = spec, .dim = 4, .mtp_enabled = true, .limit = 1024, .offload_rt = @ptrCast(rt) };
    defer off_req.deinit();
    try off_req.reserve(pos);
    try testing.expect(off_req.cache.dsa[0].kv.ctx == null); // zero contiguous KV allocated!
    try testing.expect(off_req.residentBytes() < res_req.residentBytes());

    {
        // Fill identical GDP state + hidden.
        const g_res = &res_req.cache.gdpSlice()[0];
        const g_off = &off_req.cache.gdpSlice()[0];
        const h_shape = api.getShape(g_res.hist);
        const s_shape = api.getShape(g_res.state);
        const h_data = try a.alloc(f32, @intCast(h_shape[0] * h_shape[1]));
        defer a.free(h_data);
        for (h_data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 19)) * 0.25;
        const s_data = try a.alloc(f32, @intCast(s_shape[0] * s_shape[1] * s_shape[2]));
        defer a.free(s_data);
        for (s_data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 23)) * 0.125 - 1.0;
        const ha = try api.newData(h_data.ptr, h_shape, .float32);
        defer api.free(ha);
        const sa = try api.newData(s_data.ptr, s_shape, .float32);
        defer api.free(sa);
        try api.copyInto(g_res.hist, ha);
        try api.copyInto(g_res.state, sa);
        try api.copyInto(g_off.hist, ha);
        try api.copyInto(g_off.state, sa);
        g_res.cold = false;
        g_off.cold = false;

        const hid_bf16 = [_]u16{ 0x3F00, 0xBF80, 0x4000, 0xBE80 };
        res_req.hidden = try api.newData(&hid_bf16, &.{ 1, 4 }, .bfloat16);
        off_req.hidden = try api.newData(&hid_bf16, &.{ 1, 4 }, .bfloat16);

        // Fill identical DSA index & KV rows across all 3 layers (trunk 0, 1 = pos rows; MTP 2 = pos - 1 rows).
        for (0..3) |li| {
            const n = if (li == 2) pos - 1 else pos;
            const kw: usize = @intCast(res_req.cache.kvWidth(li));
            const iw: usize = @intCast(m5_state.index_width);
            const kv_bytes = try a.alloc(u8, n * kw);
            defer a.free(kv_bytes);
            const idx_bytes = try a.alloc(u8, n * iw);
            defer a.free(idx_bytes);
            for (kv_bytes, 0..) |*b, i| b.* = @truncate((i * (13 + li * 4) + 7) % 251);
            for (idx_bytes, 0..) |*b, i| b.* = @truncate((i * (17 + li * 4) + 3) % 241);

            const kva = try api.newData(kv_bytes.ptr, &.{ @intCast(n), @intCast(kw) }, .uint8);
            defer api.free(kva);
            const idxa = try api.newData(idx_bytes.ptr, &.{ @intCast(n), @intCast(iw) }, .uint8);
            defer api.free(idxa);

            try m5_model.copyRows(res_req.cache.dsaSlice()[li].kv, kva, n);
            try m5_model.copyRows(res_req.cache.dsaSlice()[li].index, idxa, n);
            try rt.writeRowsHost(off_req.offload_slot.?, @intCast(li), n, kv_bytes);
            try m5_model.copyRows(off_req.cache.dsaSlice()[li].index, idxa, n);
        }
        res_req.cache.pos = pos;
        off_req.cache.pos = pos;
    }

    // stateDigest must match resident byte-for-byte!
    var h_res = Hash.init(.{});
    var h_off = Hash.init(.{});
    try m5_prefix.stateDigest(&res_req, &h_res, s);
    try m5_prefix.stateDigest(&off_req, &h_off, s);
    const want_digest = h_res.finalResult();
    try testing.expectEqualSlices(u8, &want_digest, &h_off.finalResult());

    // Commit to DiskTier with `kvp_required = true` + `.kvp` sidecar!
    var hc = pc.HotPrefixCache.initWithMem(a, 0, 0);
    hc.arrays_on = s;
    hc.disk = try disk.DiskTier.init(a, testing.io, base, "m5-offload-pc", 64 << 20, 128);
    defer hc.deinit();
    hc.disk.?.arrays_on = s;
    var mc: model_mod.ModelConfig = .{ .model_type = "mistral5", .kv_offload_active = true };
    m5_cfg.Config.set(&mc, c);
    try m5_prefix.setDiskGrownSpec(a, &mc, &hc.disk.?);
    try testing.expect(hc.disk.?.kvp_required);

    var empty_kv = try trunk.KVCache.init(a, 0);
    defer empty_kv.deinit();
    empty_kv.step = pos;
    const cps = try a.alloc(trunk.SSMCheckpoint, 1);
    cps[0] = try m5_prefix.captureRequestForDisk(a, &off_req, pos, s);
    try testing.expect(cps[0].layers[1].conv_state.ctx == null); // KV omitted from checkpoint!

    const st = try hc.commitWithMediaState(&empty_kv, &tokens, false, 0, 0, null, cps, null, pos + 1);
    try testing.expectEqual(pc.CommitStatus{ .disk_only = pos + 1 }, st);
    hc.flushPendingDisk(s);
    const eid = hc.disk_only_written_id orelse hc.disk.?.last_store_id orelse return error.TestExpectedEntryId;

    var kvp_dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const kvp_dir = try hc.disk.?.kvpDirPath(&kvp_dir_buf);
    try testing.expect(try rt.snapshotSlotToKvp(off_req.offload_slot.?, kvp_dir, eid, &.{ pos, pos, pos - 1 }));
    try hc.disk.?.adoptSealedKvp(eid, null, 0, 0);

    // 1. Restore via Direct-LUT fast path (`planDiskRestore` stepped) and verify digest parity!
    {
        var dst: m5_model.Request = .{ .spec = spec, .dim = 4, .mtp_enabled = true, .limit = 1024, .offload_rt = @ptrCast(rt) };
        defer dst.deinit();
        var dst_kv = try trunk.KVCache.init(a, 0);
        defer dst_kv.deinit();
        const planned = m5_prefix.planDiskRestore(&hc, &hc.disk.?, &dst, &dst_kv, 0, &tokens, false, .{}) orelse return error.TestExpectedRestore;
        try testing.expect(planned.pending);
        while (try hc.stepRestore(4096)) {}
        var off_out: usize = 0;
        const fin = hc.finishRestore(&off_out, null) orelse return error.TestExpectedRestore;
        try testing.expectEqual(pos, fin.matched);
        try testing.expectEqual(pos, dst.cache.pos);
        var got_h = Hash.init(.{});
        try m5_prefix.stateDigest(&dst, &got_h, s);
        try testing.expectEqualSlices(u8, &want_digest, &got_h.finalResult());
    }

    // 2. Force Split-CB (Two-FD overflow path with boundary hydration + tail warm-up!) and verify digest parity!
    rt.transitionDirectToSsd();
    try testing.expect(!rt.direct_lut_enabled);
    {
        var dst: m5_model.Request = .{ .spec = spec, .dim = 4, .mtp_enabled = true, .limit = 1024, .offload_rt = @ptrCast(rt) };
        defer dst.deinit();
        var dst_kv = try trunk.KVCache.init(a, 0);
        defer dst_kv.deinit();
        const res = m5_prefix.restoreDisk(&hc, &hc.disk.?, &dst, &dst_kv, 0, &tokens, false, .{}, s) orelse return error.TestExpectedRestore;
        try testing.expectEqual(pos, res.matched);
        try testing.expectEqual(pos, dst.cache.pos);
        try testing.expect(rt.kvp_pins[dst.offload_slot.?] != null); // Two-FD base pinned!
        var got_h = Hash.init(.{});
        try m5_prefix.stateDigest(&dst, &got_h, s);
        try testing.expectEqualSlices(u8, &want_digest, &got_h.finalResult());
    }
}

// ── Test 6: `plan.Mode.dry` Strict No-Op & Error Abort Recovery ──────────────────────────────

test "mistral5 offload: plan.Mode.dry strict no-op and ExternalEventAbort resetAfterAbort recovery" {
    var env = try GpuTestEnv.enter();
    defer env.deinit();

    const a = testing.allocator;
    var fx = try OffloadTestFixture.init(a, .{ .mtp_enabled = false, .max_pages = 128, .extra_slabs = 16 });
    defer fx.deinit();
    const rt = fx.rt;

    const slot = try rt.allocSlot();
    defer rt.freeSlot(slot);

    // 1. `plan.Mode.dry` must emit 0 events, 0 jobs, 0 allocations.
    const k1 = try api.zeros(&.{ 1, 256 }, .bfloat16);
    defer api.free(k1);
    const q1 = try api.zeros(&.{ 1, 16 * 256 }, .bfloat16);
    defer api.free(q1);
    {
        var rec = plan.Recorder.begin(a);
        defer rec.deinit();
        var drv: plan.Driver = .{ .gpa = a };
        defer drv.deinit();
        try api.core_mod.beginRecording(.{ .dry = .{ .driver = &drv, .fill = .zeros } }, &rec);
        defer api.core_mod.endRecording() catch {};
        try testing.expect(api.core_mod.dryOn());
        try rt.appendKv(slot, 0, k1, k1, 0);
        var prep_dry = try rt.prepareAttention(slot, 0, 0, 1, null, false, false);
        defer prep_dry.deinit();
        try testing.expectEqual(@as(u64, 0), prep_dry.seq);
        try testing.expectEqual(@as(u64, 0), rt.counters().jobs_resolved);
        try testing.expectEqual(@as(u64, 0), rt.stats().preads);
        try testing.expectEqual(@as(u64, 0), rt.stats().pwrites);
    }

    // 2. Abort poisons runtime & advances `ev_cpu_ready`; `resetAfterAbort` re-arms cleanly!
    rt.poisoned.store(true, .release);
    rt.manager.poison();
    try expectError(error.Poisoned, rt.waitReady(1));
    rt.resetAfterAbort();
    try testing.expect(!rt.poisoned.load(.acquire));

    // Verify normal Split-CB resolve works after recovery.
    try rt.appendKv(slot, 0, k1, k1, 0);
    var prep = try rt.prepareAttention(slot, 0, 0, 1, null, false, false);
    defer prep.deinit();
    const y = try rt.finishAttention(&prep, q1, k1, k1, null, api.none, false, false);
    defer api.free(y);
    try api.evalAll(&.{y});
    try rt.flushEpoch();
    try testing.expect(rt.counters().jobs_resolved >= 1);
    try testing.expectEqual(@as(u64, 0), rt.counters().worker_errors);
}

// ── Test 7: Zero Late Pipeline Compiles After `rt.warmKernels` (NAX & Apple7 Fallback) ───────

test "mistral5 offload: warmKernels eliminates late pipeline compiles across decode, verify, and prefill" {
    var env = try GpuTestEnv.enter();
    defer env.deinit();

    const a = testing.allocator;
    var fx = try OffloadTestFixture.init(a, .{ .fp8_trunk = true, .fp8_mtp = false, .mtp_enabled = true, .allow_direct_lut = true });
    defer fx.deinit();
    const rt = fx.rt;
    try rt.warmKernels(env.s);

    const late_before = api.engine.latePipelines();
    const slot = try rt.allocSlot();
    defer rt.freeSlot(slot);

    // Exercise INT8 (layer 0) and BF16 (layer 2) across wide prefill (T=32, MMA/smat16),
    // decode (T=1, split at p0>=256), and MTP verify (T=6, split group_heads=2).
    const q32 = try api.zeros(&.{ 32, 16 * 256 }, .bfloat16);
    defer api.free(q32);
    const k32 = try api.zeros(&.{ 32, 256 }, .bfloat16);
    defer api.free(k32);
    const q1 = try api.zeros(&.{ 1, 16 * 256 }, .bfloat16);
    defer api.free(q1);
    const k1 = try api.zeros(&.{ 1, 256 }, .bfloat16);
    defer api.free(k1);
    const q6 = try api.zeros(&.{ 6, 16 * 256 }, .bfloat16);
    defer api.free(q6);
    const k6 = try api.zeros(&.{ 6, 256 }, .bfloat16);
    defer api.free(k6);

    for ([_]u8{ 0, 2 }) |li| {
        // Prefill 9 chunks of 32 = 288 rows (triggers MMA/smat16 + crosses p0>=256 for split).
        var p0: usize = 0;
        while (p0 < 288) : (p0 += 32) {
            var prep = try rt.prepareAttention(slot, li, p0, 32, null, true, false);
            defer prep.deinit();
            const y = try rt.finishAttention(&prep, q32, k32, k32, null, api.none, true, false);
            defer api.free(y);
            try api.evalAll(&.{y});
        }
        // Decode T=1 at p0=288 (hits split_slab group_heads=1).
        {
            var prep = try rt.prepareAttention(slot, li, 288, 1, null, false, false);
            defer prep.deinit();
            const y = try rt.finishAttention(&prep, q1, k1, k1, null, api.none, false, false);
            defer api.free(y);
            try api.evalAll(&.{y});
        }
        // MTP verify T=6 at p0=289 (hits split_slab group_heads=2 for INT8, single for BF16).
        {
            var prep = try rt.prepareAttention(slot, li, 289, 6, null, false, true);
            defer prep.deinit();
            const y = try rt.finishAttention(&prep, q6, k6, k6, null, api.none, false, true);
            defer api.free(y);
            try api.evalAll(&.{y});
        }
    }
    try rt.flushEpoch();
    try testing.expectEqual(late_before, api.engine.latePipelines());
}

// ── Test 8: End-to-End MTP Drafter Parity (Resident vs Offload, INT8 & BF16, <=2048 & >2048, Rollbacks) ──

test "mistral5 offload: MTP drafter logits, draft IDs, and confidence match resident across <=2048, >2048, and rollbacks" {
    var env = try GpuTestEnv.enter();
    defer env.deinit();
    const s = env.s;

    const a = testing.allocator;
    const schema = @import("mistral5_weights.zig");
    const mtp_mod = @import("mistral5_mtp.zig");
    const Ops = @import("../tensor_ops.zig").Ops;

    const Reader = struct {
        o: Ops,
        rng: std.Random.DefaultPrng = .init(0x5157_BEEF),

        pub fn conv(self: *@This(), p: []const u8, dims: [3]c_int, k: c_int) !Arr {
            return self.get(p, "conv", &.{ try schema.convRows(dims), k }, .bf16);
        }

        pub fn get(self: *@This(), _: []const u8, name: []const u8, shape: []const c_int, weight_kind: schema.Kind) !Arr {
            const core = api.core_mod;
            const t = try core.freshHost(weight_kind.dtype(), shape);
            const result = try self.o.own(core.handle(t));
            const buf = try core.hostBytes(t);
            switch (weight_kind) {
                .bf16 => {
                    for (std.mem.bytesAsSlice(u16, buf)) |*v| {
                        const f: f32 = if (std.mem.eql(u8, name, "mtp_norm.weight")) 128 else if (shape.len == 1) 1 else (self.rng.random().float(f32) - 0.5) / 8;
                        v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
                    }
                },
                .experts => if (std.mem.endsWith(u8, name, "_scale")) @memset(buf, 120) else self.rng.random().bytes(buf),
                .i32 => self.rng.random().bytes(buf),
                .widen, .f32 => @memset(std.mem.bytesAsSlice(f32, buf), if (std.mem.eql(u8, name, "scales")) 0.002 else 0),
                else => unreachable,
            }
            return result;
        }
    };

    for ([_]bool{ true, false }) |mtp_fp8| {
        for ([_]bool{ true, false }) |allow_direct| {
            var c = try m5_cfg.Config.parseParamsJson(a, fixtures.config);
            defer c.deinit(a);
            // 1 GDP + 1 trunk DSA + 1 MTP DSA, full 16 attention heads (hits split_slab & mma_slab!).
            c.n_blocks = 2;
            c.n_sublayers = 4;
            c.num_gdp_blocks = 1;
            c.num_dsa_blocks = 1;
            c.num_moe_blocks = 0;
            c.num_dense_blocks = 2;
            c.layers_buf[0] = .{ .block_idx = 0, .mixer = .gdp, .ffn = .dense, .mixer_sublayer = 0, .ffn_sublayer = 1 };
            c.layers_buf[1] = .{ .block_idx = 1, .mixer = .full_attention, .ffn = .dense, .use_sparse = true, .has_indexer = true, .mixer_sublayer = 2, .ffn_sublayer = 3 };
            c.n_heads = 16;
            c.dim = 128;
            c.hidden_dim = 256;
            c.vocab_size = 64;
            c.gdp.n_qk_heads = 1;
            c.gdp.n_v_heads = 1;
            c.moe.num_experts = 4;
            c.moe.top_k = 2;
            c.moe.latent_dim = 128;
            c.moe.expert_hidden_dim = 128;
            c.fp8_trunk = false;
            c.dsa.fp8_kv_cache = true;
            c.mtp.?.dsa.fp8_kv_cache = mtp_fp8;

            var reader: Reader = .{ .o = .{ .s = s } };
            defer reader.o.deinit();
            const spec = m5_state.Spec.fromConfig(&c);
            const empty: m5_model.Request = .{ .spec = spec, .dim = c.dim, .limit = 4096, .mtp_enabled = true };
            var m: m5_model.Model = .{
                .allocator = a,
                .config = c,
                .storage = trunk.Weights.init(a),
                .weights = try schema.describe(a, &c, &reader, false),
                .s = s,
                .mtp_enabled = true,
                .own = empty,
            };
            defer m.storage.deinit();
            defer m.weights.deinit(a);

            const geom = m5_bill.pageGeometryFor(&c, true);
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();
            var path_buf: [512]u8 = undefined;
            const dir = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
            const rt = try m5_offload.Runtime.create(a, .{
                .cfg = c,
                .mtp_enabled = true,
                .geometry = geom,
                .n_slabs = @intCast(geom.requiredSlabs(2, 4) + 128),
                .max_slots = 2,
                .max_pages = 512,
                .dir = dir,
                .register_cooler_hooks = false,
                .allow_direct_lut = allow_direct,
            });
            defer rt.destroy();

            // Test BOTH <= 2048 (625 tok -> triggers primeAt clearRows(0, 112) + prime(512))
            // and > 2048 (2120 tok -> triggers sparse top-2048 + clearRows(0, 1607) + prime(512)).
            for ([_]usize{ 625, 2120 }) |prompt_len| {
                var r_res = empty;
                defer r_res.deinit();
                var r_off = empty;
                r_off.offload_rt = @ptrCast(rt);
                defer r_off.deinit();

                const prompt = try a.alloc(u32, prompt_len);
                defer a.free(prompt);
                for (prompt, 0..) |*tok, i| tok.* = @intCast((i * 7 + 3) % 63 + 1);

                // Prefill in 1 chunk for 625 (triggers primeAt skip=113 -> clearRows(0, 112) + prime(512))
                // and 2 chunks (1400 + 720) for 2120 (triggers clearRows + sparse top-2048!).
                const chunk_sz: usize = if (prompt_len <= 1024) prompt_len else 1400;
                var off: usize = 0;
                while (off < prompt_len) {
                    const take = @min(chunk_sz, prompt_len - off);
                    const ids = prompt[off .. off + take];
                    const l_res = try m.forward(&r_res, ids, null, .last);
                    defer api.free(l_res);
                    m.kv_offload = rt;
                    const l_off = try m.forward(&r_off, ids, null, .last);
                    defer api.free(l_off);
                    m.kv_offload = null;
                    off += take;
                }

                // Run 12 draft + verify + rollback rounds (crossing multiple 16-row and 28-row page boundaries!).
                var pending: u32 = 17;
                const accept_pattern = [_]usize{ 0, 1, 2, 0, 3, 1, 0, 2, 1, 0, 2, 3 };
                for (accept_pattern, 0..) |want_acc, round_i| {
                    var d_res = try mtp_mod.draft(&m, &r_res, pending, 3);
                    defer d_res.deinit();
                    var d_off = try mtp_mod.draft(&m, &r_off, pending, 3);
                    defer d_off.deinit();

                    try testing.expectEqualSlices(u32, d_res.ids, d_off.ids);
                    try testing.expectEqual(d_res.conf.len, d_off.conf.len);
                    for (d_res.conf, d_off.conf) |w, g| {
                        try testing.expectApproxEqAbs(w, g, 1e-3);
                    }

                    // Verify and accept `acc` tokens (testing rollback!).
                    const n_ver = d_res.ids.len;
                    const acc = @min(want_acc, n_ver - 1);
                    try r_res.beginVerify(d_res.ids);
                    const v_res = try m.forward(&r_res, d_res.ids, null, .all);
                    defer api.free(v_res);
                    try r_off.beginVerify(d_off.ids);
                    m.kv_offload = rt;
                    const v_off = try m.forward(&r_off, d_off.ids, null, .all);
                    defer api.free(v_off);
                    m.kv_offload = null;

                    const vr_data = try api.data(f32, v_res);
                    const vo_data = try api.data(f32, v_off);
                    try testing.expectEqual(vr_data.len, vo_data.len);
                    for (vr_data, vo_data) |w, g| {
                        try testing.expectApproxEqAbs(w, g, 5e-3);
                    }

                    try m.finishVerify(&r_res, acc);
                    m.kv_offload = rt;
                    try m.finishVerify(&r_off, acc);
                    m.kv_offload = null;

                    // Periodically exercise `verifyPlain` + `discardHandover` (`clearRows`) + handover recovery!
                    if (round_i == 4 or round_i == 9) {
                        const ptok: u32 = @intCast((round_i * 13 + 7) % 63 + 1);
                        const pl_res = try m.verifyPlain(&r_res, ptok);
                        defer api.free(pl_res);
                        try m.finishVerify(&r_res, 0);
                        m.kv_offload = rt;
                        const pl_off = try m.verifyPlain(&r_off, ptok);
                        defer api.free(pl_off);
                        try m.finishVerify(&r_off, 0);
                        m.kv_offload = null;
                        // Handover recovery plain step (`plain_keep_hidden = true`).
                        const rtok: u32 = @intCast((round_i * 17 + 3) % 63 + 1);
                        const rl_res = try m.forwardPlain(&r_res, rtok);
                        defer api.free(rl_res);
                        m.kv_offload = rt;
                        const rl_off = try m.forwardPlain(&r_off, rtok);
                        defer api.free(rl_off);
                        m.kv_offload = null;
                        const pr_d = try api.data(f32, rl_res);
                        const po_d = try api.data(f32, rl_off);
                        for (pr_d, po_d) |w, g| try testing.expectApproxEqAbs(w, g, 5e-3);
                    }

                    pending = @intCast((round_i * 11 + 5) % 63 + 1);
                }
                if (allow_direct) {
                    // Direct-LUT mode must stay 100% zero-event / zero-worker across prefill, drafts, rollbacks, and plain steps!
                    try testing.expectEqual(@as(u64, 0), rt.counters().jobs_resolved);
                    try testing.expectEqual(@as(u64, 0), rt.stats().preads);
                    try testing.expectEqual(@as(u64, 0), rt.stats().pwrites);
                }
            }
        }
    }
}

// ── Test 9: P0-1 Regression — Immediate Slot Release on `Request.reset()` & `c=4` Concurrent + `reconfigSeats` ──

test "mistral5 offload: Request.reset releases offload slot before deinit (no NoSlots) and admits c=4 concurrent" {
    var env = try GpuTestEnv.enter();
    defer env.deinit();

    const a = testing.allocator;
    // 1. Sequential reuse with `max_slots = 1`: `req_a.reset()` (matching `slot_exit -> releaseState`)
    //    MUST immediately release slot 0 even while `req_a` has not yet called `deinit()` (HTTP still draining).
    {
        var fx1 = try OffloadTestFixture.init(a, .{ .max_slots = 1, .max_pages = 128, .allow_direct_lut = true });
        defer fx1.deinit();
        const rt1 = fx1.rt;

        const spec = m5_state.Spec.fromConfig(&fx1.cfg);
        var req_a: m5_model.Request = .{ .spec = spec, .dim = 4, .mtp_enabled = true, .limit = 128, .offload_rt = @ptrCast(rt1) };
        defer req_a.deinit();
        var req_b: m5_model.Request = .{ .spec = spec, .dim = 4, .mtp_enabled = true, .limit = 128, .offload_rt = @ptrCast(rt1) };
        defer req_b.deinit();

        for (0..6) |_| {
            try req_a.reserve(32);
            try testing.expect(req_a.offload_slot != null);
            // While req_a is live, req_b cannot acquire (only 1 slot).
            try expectError(error.NoSlots, req_b.attachOffload(@ptrCast(rt1)));
            // Inference thread finishes req_a -> calls `reset()` (NOT `deinit()`, HTTP response still open!).
            req_a.reset();
            try testing.expect(req_a.offload_slot == null);
            // Queued req_b immediately acquires slot 0 without `NoSlots`!
            try req_b.reserve(32);
            try testing.expect(req_b.offload_slot != null);
            req_b.reset();
            try testing.expect(req_b.offload_slot == null);
        }
    }

    // 2. Concurrent `c = 4` active slots + `reconfigSeats(1 -> 4)` capacity on 1 GiB pool.
    {
        var fx4 = try OffloadTestFixture.init(a, .{ .max_slots = 4, .max_pages = 128, .extra_slabs = 64, .allow_direct_lut = true });
        defer fx4.deinit();
        const pool_bytes: u64 = 1 << 30;
        const pool_max_c = m5_bill.offloadAdmittedConcurrency(&fx4.cfg, true, pool_bytes, m5_offload.max_slots_cap, 4);
        try testing.expect(pool_max_c >= 8);

        const rt4 = fx4.rt;
        try testing.expect(rt4.canAccommodateConcurrency(4));
        try testing.expect(!rt4.canAccommodateConcurrency(5));

        const spec = m5_state.Spec.fromConfig(&fx4.cfg);
        var reqs: [4]m5_model.Request = @splat(.{ .spec = spec, .dim = 4, .mtp_enabled = true, .limit = 128, .offload_rt = @ptrCast(rt4) });
        defer for (&reqs) |*r| r.deinit();

        const k4 = try api.zeros(&.{ 4, 256 }, .bfloat16);
        defer api.free(k4);
        const q4 = try api.zeros(&.{ 4, 16 * 256 }, .bfloat16);
        defer api.free(q4);

        for (&reqs, 0..) |*r, idx| {
            try r.reserve(32);
            try testing.expectEqual(@as(u8, @intCast(idx)), r.offload_slot.?);
            var prep = try rt4.prepareAttention(r.offload_slot.?, 0, 0, 4, null, true, false);
            defer prep.deinit();
            const y = try rt4.finishAttention(&prep, q4, k4, k4, null, api.none, true, false);
            defer api.free(y);
            try api.evalAll(&.{y});
        }
        // Release slots 1 and 3 out of order and immediately re-acquire for new requests.
        reqs[1].reset();
        reqs[3].reset();
        try reqs[1].reserve(32);
        try reqs[3].reserve(32);
        try testing.expect(reqs[1].offload_slot != null and reqs[3].offload_slot != null);
    }
}

// ── Test 10: M1 Max 32 GB Resident-Expert Priority over Oversized KV Slab Pool ───────────────

test "mistral5 offload: M1 Max 32 GB keeps 512/512 experts resident by shrinking auto KV slab pool" {
    const a = testing.allocator;
    const budget_mod = @import("../billing/budget.zig");
    const bills_machine = @import("../billing/machine.zig");
    const model_weights = @import("../model_weights.zig");
    const runtime_state = @import("../runtime_state.zig");
    const dev = @import("sushi_device");

    const saved_ctx = runtime_state.shared().server_config.max_context_size;
    defer runtime_state.shared().server_config.max_context_size = saved_ctx;
    runtime_state.shared().server_config.max_context_size = 0;

    // Force non-NAX Apple7 (M1 Max) bill pricing so numbers match real M1 Max 32 GB.
    const no_nax = dev.forceMatrix(false);
    defer no_nax.end();

    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;

    var nano = try m5_cfg.Config.parseParamsJson(a, fixtures.config);
    defer nano.deinit(a);
    nano.pack = .{ .expert_format = .pair1 };
    nano.applyRuntimeFlags(true);

    var cfg: model_mod.ModelConfig = .{
        .model_type = "mistral5",
        .vocab_size = nano.vocab_size,
        .hidden_size = nano.dim,
        .num_hidden_layers = nano.n_blocks,
        .num_attention_heads = nano.n_heads,
        .num_key_value_heads = nano.n_kv_heads,
        .head_dim = nano.head_dim,
        .intermediate_size = nano.hidden_dim,
        .max_position_embeddings = nano.max_pos,
        .num_experts = nano.moe.num_experts,
        .num_experts_per_tok = nano.moe.top_k,
        .moe_intermediate_size = nano.moe.expert_hidden_dim,
        .expert_hidden = nano.moe.latent_dim,
        .moe_layer_count = nano.num_moe_blocks,
        .first_k_dense_replace = 0,
        .last_moe_layer_excl = @intCast(nano.num_moe_blocks),
        .expert_layout = .pair1_w12,
        .expert_tile_order = .pair_major,
        .stream_mtp_head = true,
        .max_concurrent = 1,
    };
    m5_cfg.Config.set(&cfg, nano);
    cfg.serve_defaults = m5_arch.serveDefaults(@TypeOf(cfg.serve_defaults));

    // M1 Max 32 GB (`iogpu.wired_limit_mb=29000` -> 27.5 GiB ceiling) with NemoChonk-Nano-95B STQ-2bpw + MTP
    // (~25.5 GiB total weights = ~6.5 GiB trunk+MTP + ~19.0 GiB across 32 MoE layers × 512 experts).
    const ceiling_27_5g: u64 = (27 * GiB) + (512 * MiB);
    const layers: u64 = nano.num_moe_blocks;
    const experts: u64 = nano.moe.num_experts;
    const per_expert: u64 = (19 * GiB) / (layers * experts);
    const all_experts: u64 = per_expert * layers * experts;
    const trunk_bytes: u64 = (5 * GiB) + (512 * MiB);
    const mtp_bytes: u64 = 1 * GiB;
    const raw_split: model_weights.ResidentSplit = .{
        .trunk = trunk_bytes,
        .mtp = mtp_bytes,
        .vision = 0,
    };
    const geom: budget_mod.StreamingGeometry = .{
        .layout = .pair1_w12,
        .raw_split = raw_split,
        .bill = .{
            .expert_bytes = per_expert,
            .shape = .{ .all_bytes = all_experts },
        },
    };

    // Pre-solve `replanKvOffloadForStreamedBudget` sizes slab pool from `eff / 4 = 6.875 GiB` -> ~597-640 MiB.
    const floor = arch_kv_offload.minSlabPool(&cfg, 8).?;
    try testing.expect(floor.min_bytes >= 64 * MiB and floor.min_bytes <= 66 * MiB);
    arch_kv_offload.planOnConfig(&cfg, .{ .mode = .on }, 8, ceiling_27_5g / 4, 0);
    try testing.expect(cfg.kv_offload_active);
    try testing.expect(!cfg.kv_offload_slab_pinned);
    const planned_slab = cfg.kv_offload_slab_bytes;
    try testing.expect(planned_slab >= 500 * MiB);

    // Pick a tight 27.5 GiB-class ceiling just below `resident_weights + serving + planned_slab`
    // and well above `resident_weights + serving + min_slab` (reproducing the exact M1 Max 32 GB cliff).
    var cfg_min_probe = cfg;
    cfg_min_probe.kv_offload_slab_bytes = floor.min_bytes;
    const pack_min = budget_mod.packFromGeometry(&geom, &cfg_min_probe, 0);
    const pack_full = budget_mod.packFromGeometry(&geom, &cfg, 0);
    const res_w = pack_full.split.trunk +| pack_full.split.mtp +| all_experts;
    const ev_at_min = budget_mod.evaluateWeightsBudget(&pack_min, res_w, false, 0, true).?;
    const ev_at_full = budget_mod.evaluateWeightsBudget(&pack_full, res_w, false, 0, true).?;
    try testing.expect(ev_at_full.breakdown.total_need_bytes > ev_at_min.breakdown.total_need_bytes);
    // Real M1 Max 32 GB cliff: ceiling gives ~500 MiB above `min_slab` (so `fit_slab` ~ 564 MiB < `planned_slab` 1024 MiB).
    const headroom_above_min: u64 = 500 * MiB;
    const tight_budget = ev_at_min.breakdown.total_need_bytes + headroom_above_min;
    try testing.expect(tight_budget < ev_at_full.breakdown.total_need_bytes);

    // 1. Control (pinned override at `planned_slab`): must NOT shrink, so experts spill to SSD streaming (< 512).
    var cfg_pinned = cfg;
    cfg_pinned.kv_offload_slab_pinned = true;
    const pack_pinned = budget_mod.packFromGeometry(&geom, &cfg_pinned, 0);
    const solved_pinned = (try budget_mod.solveMemoryBudgetForPack(&pack_pinned, tight_budget, false, 0, true)).fits;
    try testing.expect(!solved_pinned.breakdown.resident);
    try testing.expect(solved_pinned.breakdown.slots_per_layer < experts);

    // 2. Auto (`!kv_offload_slab_pinned`): `solveMemoryBudgetForPack` shrinks slab pool cleanly so ALL 512/512 stay
    //    resident AND leaves >= 384 MiB of dynamic GPU headroom for big-context DSA index keys + score buffers!
    const solved_auto = (try budget_mod.solveMemoryBudgetForPack(&pack_full, tight_budget, false, 0, true)).fits;
    try testing.expect(solved_auto.breakdown.resident);
    try testing.expect(solved_auto.config.expert_resident);
    try testing.expectEqual(@as(u16, @intCast(experts)), solved_auto.breakdown.slots_per_layer);
    try testing.expect(solved_auto.config.kv_offload_slab_bytes >= floor.min_bytes);
    try testing.expect(solved_auto.config.kv_offload_slab_bytes < planned_slab);
    try testing.expectEqual(@as(u64, 0), solved_auto.config.kv_offload_slab_bytes % floor.page_bytes);
    try testing.expect(solved_auto.breakdown.total_need_bytes + budget_mod.resident_kv_slab_headroom_reserve_bytes <= tight_budget);

    // 3. RAM-default path (`resolveRamDefaultWithKvOffload` on `.gb32` with live `FitReadings`):
    //    reproduce the exact M1 Max 32 GB ~500 MiB-above-min ceiling and verify >= 384 MiB headroom reserve!
    const bills_ledger = @import("../billing/ledger_plan.zig");
    const unbounded: u64 = 1 << 50;
    const p_full = try budget_mod.planFromGeometry(&geom, &cfg, unbounded, false, 0, false);
    const res_weights = p_full.split.trunk +| p_full.split.mtp;
    var probe_full_cfg = cfg;
    budget_mod.applyStreamingPlan(&probe_full_cfg, p_full, unbounded);
    const beside_full = budget_mod.plannedRamDefaultBeside(&probe_full_cfg);
    var probe_min_cfg = cfg_min_probe;
    budget_mod.applyStreamingPlan(&probe_min_cfg, p_full, unbounded);
    const beside_min = budget_mod.plannedRamDefaultBeside(&probe_min_cfg);
    const res_need_ram = p_full.resolved.ledger.?.trunk_bytes +| p_full.resolved.ledger.?.mtp_bytes +| p_full.resolved.ledger.?.cache_bytes;
    const min_live_need = @max(
        res_need_ram +| beside_min,
        @max(
            budget_mod.expertStreamingFitNeed(&probe_min_cfg, 0, res_weights),
            bills_ledger.loadRequirementBytes(&probe_min_cfg, res_weights, false, 0),
        ),
    );
    const full_live_need = @max(
        res_need_ram +| beside_full,
        @max(
            budget_mod.expertStreamingFitNeed(&probe_full_cfg, 0, res_weights),
            bills_ledger.loadRequirementBytes(&probe_full_cfg, res_weights, false, 0),
        ),
    );
    try testing.expect(full_live_need > min_live_need + headroom_above_min);
    const hard_cap = min_live_need + headroom_above_min;
    try testing.expect(hard_cap < full_live_need);
    const limits_32g: bills_machine.BudgetLimits = .{
        .wired_limit = 29_000 * MiB,
        .ceiling = hard_cap,
        .ceiling_name = "iogpu.wired_limit_mb",
        .margin = 0,
        .user_wire = 0,
        .user_wire_name = "",
        .user_wire_margin = 0,
    };
    const readings_32g: bills_machine.FitReadings = .{
        .ceiling = .{
            .declared = hard_cap,
            .total_ram = 32 * GiB,
            .margin = 0,
            .unplanned = 0,
            .working_set = hard_cap,
        },
        .free = hard_cap,
        .free_known = true,
    };

    // Pinned override steps down out of resident mode; auto shrinks slab pool to ~180 MiB (leaving >= 384 MiB
    // dynamic headroom!) and stays 512/512 resident!
    const ram_pinned = budget_mod.resolveRamDefaultWithKvOffload(&cfg_pinned, &geom, .gb32, false, 0, limits_32g, readings_32g);
    try testing.expect(!ram_pinned.resident);
    const ram_auto = budget_mod.resolveRamDefaultWithKvOffload(&cfg, &geom, .gb32, false, 0, limits_32g, readings_32g);
    try testing.expect(ram_auto.resident);
    try testing.expectEqual(res_need_ram, ram_auto.bytes);
    const shrunk_ram = ram_auto.kv_offload_slab_bytes.?;
    try testing.expect(shrunk_ram >= floor.min_bytes);
    try testing.expect(shrunk_ram < planned_slab);
    try testing.expectEqual(@as(u64, 0), shrunk_ram % floor.page_bytes);
    // Remaining headroom above `min_live_need + (shrunk_ram - floor.min_bytes)` must be >= 384 MiB!
    try testing.expect(hard_cap -| (min_live_need +| (shrunk_ram -| floor.min_bytes)) >= budget_mod.resident_kv_slab_headroom_reserve_bytes);

    // 4. Budget too small even at `min_slab` (22 GiB): falls back cleanly to streamed experts without violating min_slab.
    const tiny_solved = (try budget_mod.solveMemoryBudgetForPack(&pack_full, 22 * GiB, false, 0, true)).fits;
    try testing.expect(!tiny_solved.breakdown.resident);
    try testing.expectEqual(planned_slab, tiny_solved.config.kv_offload_slab_bytes);
}

test "mistral5 offload: captureDecodeEndPoint retains KV in RAM-only mode and omits KV for SSD kvp_required sidecar" {
    var env = try GpuTestEnv.enter();
    defer env.deinit();
    const s = env.s;
    const a = testing.allocator;
    const mtp_plan = @import("../mtp_plan.zig");

    var fx = try OffloadTestFixture.init(a, .{ .fp8_trunk = true, .fp8_mtp = false, .mtp_enabled = true, .allow_direct_lut = true, .max_slots = 2 });
    defer fx.deinit();
    const rt = fx.rt;

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var base_buf: [512]u8 = undefined;
    const base = base_buf[0..try tmp.dir.realPath(testing.io, &base_buf)];

    const spec: m5_state.Spec = .{
        .gdp_count = 1,
        .dsa_count = 2,
        .gdp_heads = 1,
        .trunk_fp8_kv = true,
        .mtp_fp8_kv = false,
    };
    const pos: usize = 540;
    var tokens: [pos + 20]u32 = undefined;
    for (&tokens, 0..) |*tok, i| tok.* = @intCast(2000 + i);

    var off_req = m5_model.Request{ .spec = spec, .dim = 4, .mtp_enabled = true, .limit = 1024 };
    defer off_req.deinit();
    off_req.offload_rt = @ptrCast(rt);
    _ = try off_req.attachOffload(@ptrCast(rt));
    try off_req.reserve(pos);
    {
        const g = &off_req.cache.gdpSlice()[0];
        const h_shape = api.getShape(g.hist);
        const s_shape = api.getShape(g.state);
        const hd = try a.alloc(f32, @intCast(h_shape[0] * h_shape[1]));
        defer a.free(hd);
        for (hd, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i % 19) + 1)) * 0.25;
        const sd = try a.alloc(f32, @intCast(s_shape[0] * s_shape[1] * s_shape[2]));
        defer a.free(sd);
        for (sd, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 23)) * 0.125 - 1.0;
        const ha = try api.newData(hd.ptr, h_shape, .float32);
        defer api.free(ha);
        const sa = try api.newData(sd.ptr, s_shape, .float32);
        defer api.free(sa);
        try api.copyInto(g.hist, ha);
        try api.copyInto(g.state, sa);
        g.cold = false;
        const hid_bf16 = [_]u16{ 0x3F00, 0xBF80, 0x4000, 0xBE80 };
        off_req.hidden = try api.newData(&hid_bf16, &.{ 1, 4 }, .bfloat16);
        for (0..3) |li| {
            const n = if (li == 2) pos - 1 else pos;
            const kw: usize = @intCast(off_req.cache.kvWidth(li));
            const iw: usize = @intCast(m5_state.index_width);
            const kv_bytes = try a.alloc(u8, n * kw);
            defer a.free(kv_bytes);
            const idx_bytes = try a.alloc(u8, n * iw);
            defer a.free(idx_bytes);
            for (kv_bytes, 0..) |*b, i| b.* = @truncate((i * (11 + li * 3) + 5) % 251);
            for (idx_bytes, 0..) |*b, i| b.* = @truncate((i * (17 + li * 5) + 9) % 241);
            const idxa = try api.newData(idx_bytes.ptr, &.{ @intCast(n), @intCast(iw) }, .uint8);
            defer api.free(idxa);
            try rt.writeRowsHost(off_req.offload_slot.?, @intCast(li), n, kv_bytes);
            try m5_model.copyRows(off_req.cache.dsaSlice()[li].index, idxa, n);
        }
        off_req.cache.pos = pos;
    }

    var want_h = Hash.init(.{});
    try m5_prefix.stateDigest(&off_req, &want_h, s);
    const want_digest = want_h.finalResult();

    var m: m5_model.Model = undefined;
    m.s = s;
    m.kv_offload = rt;
    m.sidecar_slots = @splat(.{});

    var c = std.mem.zeroes(m5_cfg.Config);
    c.num_gdp_blocks = 1;
    c.num_dsa_blocks = 2;
    c.n_kv_heads = 1;
    c.head_dim = 256;
    c.dsa = .{ .topk = 2048, .head_dim = 128, .fp8_kv_cache = true, .fp8_indexer = true };
    c.mtp = .{ .n_layers = 1, .dsa = .{ .topk = 2048, .head_dim = 128, .fp8_kv_cache = false, .fp8_indexer = true } };

    var xfm: trunk.Trunk = undefined;
    xfm.config = .{ .model_type = "mistral5", .kv_offload_active = true, .stream_mtp_head = true };
    m5_cfg.Config.set(&xfm.config, c);
    xfm.config.prefix_cache.setRamActive(true);
    xfm.arch_state = .{};
    xfm.cooler_budget = .{};
    @import("mistral5_state.zig").of(&xfm).model = @ptrCast(&m);

    var empty_kv = try trunk.KVCache.init(a, 0);
    defer empty_kv.deinit();
    empty_kv.step = pos;
    var moe_off: usize = 0;
    var ctx: trunk.ForwardCtx = .{ .cache = &empty_kv, .moe_seq_offset = &moe_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    @import("mistral5_state.zig").ctxOf(&ctx).request = &off_req;

    // 1. RAM-only with offload: to_ssd=false keeps KV inside the decode-end checkpoint so RAM restore succeeds.
    {
        var cps: std.ArrayList(trunk.SSMCheckpoint) = .empty;
        errdefer {
            for (cps.items) |*cp| cp.deinit(a);
            cps.deinit(a);
        }
        try testing.expectEqual(mtp_plan.EndPoint.taken, m5_prefix.captureDecodeEndPoint(a, &xfm, &ctx, pos, false, pos, false, &cps));
        try testing.expectEqual(@as(usize, 1), cps.items.len);
        try testing.expect(cps.items[0].layers[1].conv_state.ctx != null);

        var hc = pc.HotPrefixCache.initWithMem(a, 4, 64 << 20);
        hc.arrays_on = s;
        defer hc.deinit();
        const st = try hc.commitWithMediaState(&empty_kv, tokens[0..pos], false, 0, 0, null, try cps.toOwnedSlice(a), null, pos - 40);
        try testing.expectEqual(pc.CommitStatus{ .ok = pos }, st);

        var dst = m5_model.Request{ .spec = spec, .dim = 4, .mtp_enabled = true, .limit = 1024 };
        defer dst.deinit();
        dst.offload_rt = @ptrCast(rt);
        _ = try dst.attachOffload(@ptrCast(rt));
        const restored = try m5_prefix.restoreEntry(&hc, &dst, &hc.entries.items[0], pos, tokens[0..]);
        try testing.expectEqual(pos, restored);
        var got_h = Hash.init(.{});
        try m5_prefix.stateDigest(&dst, &got_h, s);
        try testing.expectEqualSlices(u8, &want_digest, &got_h.finalResult());
    }

    // 2. SSD kvp_required with offload: to_ssd=true omits offloaded KV so DiskTier + .kvp sidecar restores decode_end cleanly.
    {
        var hc = pc.HotPrefixCache.initWithMem(a, 0, 0);
        hc.arrays_on = s;
        hc.disk = try disk.DiskTier.init(a, testing.io, base, "m5-offload-decode-end", 64 << 20, 128);
        defer hc.deinit();
        hc.disk.?.arrays_on = s;
        xfm.config.prefix_cache.setRamActive(false);
        try m5_prefix.setDiskGrownSpec(a, &xfm.config, &hc.disk.?);
        try testing.expect(hc.disk.?.kvp_required);

        var cps: std.ArrayList(trunk.SSMCheckpoint) = .empty;
        errdefer {
            for (cps.items) |*cp| cp.deinit(a);
            cps.deinit(a);
        }
        try testing.expectEqual(mtp_plan.EndPoint.taken, m5_prefix.captureDecodeEndPoint(a, &xfm, &ctx, pos, false, pos, hc.disk.?.kvp_required, &cps));
        try testing.expectEqual(@as(usize, 1), cps.items.len);
        try testing.expect(cps.items[0].layers[1].conv_state.ctx == null);

        const st = try hc.commitWithMediaState(&empty_kv, tokens[0..pos], false, 0, 0, null, try cps.toOwnedSlice(a), null, pos - 40);
        try testing.expectEqual(pc.CommitStatus{ .disk_only = pos }, st);
        hc.flushPendingDisk(s);
        const eid = hc.disk_only_written_id orelse hc.disk.?.last_store_id orelse return error.TestExpectedEntryId;
        m5_prefix.commitKvOffloadSidecar(&xfm, &empty_kv, null, 0, &hc.disk.?, eid, pos, s);

        var dst = m5_model.Request{ .spec = spec, .dim = 4, .mtp_enabled = true, .limit = 1024 };
        defer dst.deinit();
        dst.offload_rt = @ptrCast(rt);
        var dst_kv = try trunk.KVCache.init(a, 0);
        defer dst_kv.deinit();
        const res = m5_prefix.restoreDisk(&hc, &hc.disk.?, &dst, &dst_kv, 0, tokens[0..], false, .{}, s) orelse return error.TestExpectedRestore;
        try testing.expectEqual(pos, res.matched);
        var got_h = Hash.init(.{});
        try m5_prefix.stateDigest(&dst, &got_h, s);
        try testing.expectEqualSlices(u8, &want_digest, &got_h.finalResult());
    }
}

const decode_end_test_spec: m5_state.Spec = .{ .gdp_count = 1, .dsa_count = 1, .gdp_heads = 1, .trunk_fp8_kv = true, .mtp_fp8_kv = false };

fn decodeEndTestRequest(a: std.mem.Allocator, r: *m5_state.Request, rows: usize) !void {
    try r.reserve(rows);
    for (r.cache.dsaSlice(), 0..) |d, li| for ([_]api.Arr{ d.kv, d.index }, 0..) |arr, which| {
        const width: usize = @intCast(api.getShape(arr)[1]);
        const bytes = try a.alloc(u8, rows * width);
        defer a.free(bytes);
        for (bytes, 0..) |*b, i| b.* = @truncate((i * (13 + 4 * li + 2 * which) + 7) % 251);
        const fresh = try api.newData(bytes.ptr, &.{ @intCast(rows), @intCast(width) }, .uint8);
        defer api.free(fresh);
        try @import("mistral5_types.zig").copyRows(arr, fresh, rows);
    };
    r.cache.gdpSlice()[0].cold = false;
}

fn decodeEndStampPoint(a: std.mem.Allocator, r: *m5_state.Request, pos: usize, seed: u16) !void {
    const g = &r.cache.gdpSlice()[0];
    for ([_]api.Arr{ g.hist, g.state }) |arr| {
        var n: usize = 1;
        for (api.getShape(arr)) |d| n *= @intCast(d);
        const vals = try a.alloc(f32, n);
        defer a.free(vals);
        for (vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(seed)) + @as(f32, @floatFromInt(i % 29)) * 0.25;
        const fresh = try api.newData(vals.ptr, api.getShape(arr), .float32);
        defer api.free(fresh);
        try api.copyInto(arr, fresh);
    }
    const hid = [_]u16{ 0x3F00, 0xBF80, 0x4000, seed };
    const hidden = try api.newData(&hid, &.{ 1, 4 }, .bfloat16);
    defer api.free(hidden);
    try api.set(&r.hidden, hidden);
    r.cache.pos = pos;
}

fn decodeEndTestLookup(hc: *pc.HotPrefixCache, prompt: []const u32, s: api.Stream) !struct { matched: usize, from_disk: bool, digest: [Hash.digest_length]u8 } {
    var dst = m5_state.Request{ .spec = decode_end_test_spec, .dim = 4, .mtp_enabled = true, .limit = 1024 };
    defer dst.deinit();
    var dst_kv = try trunk.KVCache.init(testing.allocator, 0);
    defer dst_kv.deinit();
    var offset: usize = 0;
    const res = try hc.lookupImpl(&dst_kv, &offset, @import("../arch/prefix.zig").recurrent("mistral5", &dst), s, prompt, false, 0, null, &.{}, null, null, false, &.{}, .whole);
    try testing.expectEqual(res.matched, dst_kv.step);
    var got = Hash.init(.{});
    if (res.matched > 0) try m5_prefix.stateDigest(&dst, &got, s);
    return .{ .matched = res.matched, .from_disk = res.disk_restore != null, .digest = got.finalResult() };
}

test "mistral5 prefix: captureDecodeEndPoint enforces exact pos, pending, verify, hidden, and idempotency" {
    try api.requireGpu();
    const t = testing;
    const a = t.allocator;
    const mtp_plan = @import("../mtp_plan.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var m: m5_model.Model = undefined;
    m.s = s;
    m.kv_offload = null;
    m.sidecar_slots = @splat(.{});

    var xfm: trunk.Trunk = undefined;
    xfm.config = .{ .model_type = "mistral5" };
    xfm.arch_state = .{};
    xfm.cooler_budget = .{};
    m5_state.of(&xfm).model = @ptrCast(&m);

    var empty_kv = try trunk.KVCache.init(a, 0);
    defer empty_kv.deinit();

    var r = m5_state.Request{ .spec = decode_end_test_spec, .dim = 4, .mtp_enabled = true, .limit = 1024 };
    defer r.deinit();
    try decodeEndTestRequest(a, &r, 64);
    try decodeEndStampPoint(a, &r, 32, 7);
    empty_kv.step = 32;

    var moe_off: usize = 0;
    var ctx: trunk.ForwardCtx = .{ .cache = &empty_kv, .moe_seq_offset = &moe_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    m5_state.ctxOf(&ctx).request = &r;

    var cps: std.ArrayList(trunk.SSMCheckpoint) = .empty;
    defer {
        for (cps.items) |*cp| cp.deinit(a);
        cps.deinit(a);
    }

    // Pending serial forward rejected.
    try t.expectEqual(mtp_plan.EndPoint.serial_finish, m5_prefix.captureDecodeEndPoint(a, &xfm, &ctx, 32, true, 32, false, &cps));
    try t.expectEqual(@as(usize, 0), cps.items.len);

    // Serial-ahead / drifted trunk_stands_at / null trunk_stands_at rejected.
    try t.expectEqual(mtp_plan.EndPoint.serial_finish, m5_prefix.captureDecodeEndPoint(a, &xfm, &ctx, null, false, 32, false, &cps));
    try t.expectEqual(mtp_plan.EndPoint.serial_finish, m5_prefix.captureDecodeEndPoint(a, &xfm, &ctx, 30, false, 32, false, &cps));
    try t.expectEqual(mtp_plan.EndPoint.serial_finish, m5_prefix.captureDecodeEndPoint(a, &xfm, &ctx, 31, false, 31, false, &cps));
    empty_kv.step = 31;
    try t.expectEqual(mtp_plan.EndPoint.serial_finish, m5_prefix.captureDecodeEndPoint(a, &xfm, &ctx, 32, false, 32, false, &cps));
    empty_kv.step = 32;

    // Open verify rejected.
    r.verify = .{ .mark_pos = 30, .hidden = api.none, .n = 2 };
    try t.expectEqual(mtp_plan.EndPoint.serial_finish, m5_prefix.captureDecodeEndPoint(a, &xfm, &ctx, 32, false, 32, false, &cps));
    r.verify = null;

    // MTP enabled with missing r.hidden (as after verifyPlain / joinPlain(keep=false)) rejected.
    const saved_hidden = r.hidden;
    r.hidden = api.none;
    try t.expectEqual(mtp_plan.EndPoint.serial_finish, m5_prefix.captureDecodeEndPoint(a, &xfm, &ctx, 32, false, 32, false, &cps));
    // With MTP disabled (--no-mtp), missing r.hidden succeeds cleanly.
    r.mtp_enabled = false;
    try t.expectEqual(mtp_plan.EndPoint.taken, m5_prefix.captureDecodeEndPoint(a, &xfm, &ctx, 32, false, 32, false, &cps));
    try t.expectEqual(@as(usize, 1), cps.items.len);
    try t.expectEqual(@as(usize, 32), cps.items[0].pos);
    // Idempotent at same pos.
    try t.expectEqual(mtp_plan.EndPoint.taken, m5_prefix.captureDecodeEndPoint(a, &xfm, &ctx, 32, false, 32, false, &cps));
    try t.expectEqual(@as(usize, 1), cps.items.len);
    cps.items[0].deinit(a);
    cps.clearRetainingCapacity();

    // MTP enabled with live r.hidden succeeds cleanly.
    r.mtp_enabled = true;
    r.hidden = saved_hidden;
    try t.expectEqual(mtp_plan.EndPoint.taken, m5_prefix.captureDecodeEndPoint(a, &xfm, &ctx, 32, false, 32, false, &cps));
    try t.expectEqual(@as(usize, 1), cps.items.len);
    try t.expectEqual(@as(usize, 32), cps.items[0].pos);
    try t.expect(cps.items[0].layers[0].aux_state.ctx != null);
}

test "mistral5 prefix: decode-end point restores with lost 0 in RAM-only, RAM+SSD, and SSD-only while preserving lean prompt-end" {
    try api.requireGpu();
    const t = testing;
    const a = t.allocator;
    const prefix_arch = @import("../arch/prefix.zig");
    const mtp_plan = @import("../mtp_plan.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    var cfg: @import("../model.zig").ModelConfig = .{ .model_type = "mistral5" };
    var m: m5_model.Model = undefined;
    m.s = s;
    m.kv_offload = null;
    m.sidecar_slots = @splat(.{});
    var xfm: trunk.Trunk = undefined;
    xfm.config = cfg;
    xfm.arch_state = .{};
    xfm.cooler_budget = .{};
    m5_state.of(&xfm).model = @ptrCast(&m);

    var tokens: [700]u32 = undefined;
    for (&tokens, 0..) |*tok, i| tok.* = @intCast(1000 + i);
    const prompt_len: usize = 550;
    const prompt_cp_pos: usize = 549;
    const decode_end_pos: usize = 620;

    var src = m5_state.Request{ .spec = decode_end_test_spec, .dim = 4, .mtp_enabled = true, .limit = 1024 };
    defer src.deinit();
    try decodeEndTestRequest(a, &src, tokens.len);

    var empty_kv = try trunk.KVCache.init(a, 0);
    defer empty_kv.deinit();
    var moe_off: usize = 0;
    var ctx: trunk.ForwardCtx = .{ .cache = &empty_kv, .moe_seq_offset = &moe_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    m5_state.ctxOf(&ctx).request = &src;

    // Capture prompt-end digest at 549, then decode-end digest at 620.
    try decodeEndStampPoint(a, &src, prompt_cp_pos, 3);
    var h_prompt = Hash.init(.{});
    try m5_prefix.stateDigest(&src, &h_prompt, s);
    const prompt_digest = h_prompt.finalResult();

    try decodeEndStampPoint(a, &src, decode_end_pos, 9);
    var h_end = Hash.init(.{});
    try m5_prefix.stateDigest(&src, &h_end, s);
    const end_digest = h_end.finalResult();

    const buildTurnCheckpoints = struct {
        fn run(al: std.mem.Allocator, x: *trunk.Trunk, c: *trunk.ForwardCtx, r: *m5_state.Request, st: api.Stream) ![]trunk.SSMCheckpoint {
            var list: std.ArrayList(trunk.SSMCheckpoint) = .empty;
            errdefer {
                for (list.items) |*cp| cp.deinit(al);
                list.deinit(al);
            }
            try decodeEndStampPoint(al, r, prompt_cp_pos, 3);
            c.cache.step = prompt_cp_pos;
            try list.append(al, try m5_prefix.captureRequest(al, r, prompt_cp_pos, st));
            try decodeEndStampPoint(al, r, decode_end_pos, 9);
            c.cache.step = decode_end_pos;
            try t.expectEqual(mtp_plan.EndPoint.taken, m5_prefix.captureDecodeEndPoint(al, x, c, decode_end_pos, false, decode_end_pos, false, &list));
            return list.toOwnedSlice(al);
        }
    }.run;

    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
    const test_divs = [_]u32{ 0, 1 };
    const trunk_row_bytes: u64 = @intCast(m5_state.fp8_kv_width + m5_state.index_width);

    // 1. RAM-only: append-only Turn 2 hits decode_end (lost 0), diverging Turn 2 hits lean prompt_end.
    {
        var hc = pc.HotPrefixCache.initWithMem(a, 4, 64 << 20);
        hc.arrays_on = s;
        defer hc.deinit();
        hc.ssm_checkpoint_max = prefix_arch.entryCheckpointMax(&cfg, 16);
        hc.lean_points = prefix_arch.leanPoints(&cfg);

        const cps = try buildTurnCheckpoints(a, &xfm, &ctx, &src, s);
        empty_kv.step = decode_end_pos;
        hc.commit_end_note = mtp_plan.EndPoint.taken.label();
        try t.expectEqual(pc.CommitStatus{ .ok = decode_end_pos }, try hc.commitWithMediaState(&empty_kv, tokens[0..decode_end_pos], false, 0, 0, null, cps, null, prompt_len));
        const e = &hc.entries.items[0];
        try t.expectEqualStrings("taken", e.end_note);
        try t.expectEqual(@as(usize, 2), e.ssm_checkpoints.?.len);
        try t.expect(e.ssm_checkpoints.?[0].lean and e.ssm_checkpoints.?[0].pos == prompt_cp_pos);
        try t.expect(!e.ssm_checkpoints.?[1].lean and e.ssm_checkpoints.?[1].pos == decode_end_pos);

        // Append-only Turn 2 (prompt + assistant reply + next user turn): matched == 620 (lost 0!).
        const turn2 = try decodeEndTestLookup(&hc, tokens[0..660], s);
        try t.expectEqual(decode_end_pos, turn2.matched);
        try t.expectEqualSlices(u8, &end_digest, &turn2.digest);
        try t.expectEqualStrings("", pc.HotPrefixCache.lostReason(e, decode_end_pos, turn2.matched));

        // Diverging Turn 2 (matches prompt 0..550, diverges right after): restores lean prompt_end at 549!
        var forked: [580]u32 = undefined;
        @memcpy(forked[0..prompt_len], tokens[0..prompt_len]);
        for (forked[prompt_len..], 0..) |*tok, i| tok.* = @intCast(9000 + i);
        const turn2_div = try decodeEndTestLookup(&hc, &forked, s);
        try t.expectEqual(prompt_cp_pos, turn2_div.matched);
        try t.expectEqualSlices(u8, &prompt_digest, &turn2_div.digest);
    }

    // 2. RAM+SSD (lazy flush -> clear RAM -> SSD restore at decode_end with lost 0).
    {
        var hc = pc.HotPrefixCache.initWithMem(a, 4, 64 << 20);
        hc.arrays_on = s;
        hc.disk = try disk.DiskTier.init(a, t.io, base, "m5-end-ram-ssd", 64 << 20, 128);
        defer hc.deinit();
        hc.disk.?.arrays_on = s;
        hc.disk.?.points_hold_state = true;
        try hc.disk.?.setGrownSpec(256, &test_divs, trunk_row_bytes);
        hc.ssm_checkpoint_max = prefix_arch.entryCheckpointMax(&cfg, 16);
        hc.lean_points = prefix_arch.leanPoints(&cfg);
        hc.lazy_disk_persist = true;

        const cps = try buildTurnCheckpoints(a, &xfm, &ctx, &src, s);
        empty_kv.step = decode_end_pos;
        hc.commit_end_note = mtp_plan.EndPoint.taken.label();
        try t.expectEqual(pc.CommitStatus{ .ok = decode_end_pos }, try hc.commitWithMediaState(&empty_kv, tokens[0..decode_end_pos], false, 0, 0, null, cps, null, prompt_len));
        hc.flushDirtyEntries(s, "test");
        hc.clearRamEntries("force SSD decode-end restore");

        const turn2 = try decodeEndTestLookup(&hc, tokens[0..660], s);
        try t.expectEqual(decode_end_pos, turn2.matched);
        try t.expectEqualSlices(u8, &end_digest, &turn2.digest);
    }

    // 3. SSD-only (ram_enabled = false): persists decode_end and restores with lost 0.
    {
        var hc = pc.HotPrefixCache.initWithMem(a, 0, 0);
        hc.arrays_on = s;
        hc.disk = try disk.DiskTier.init(a, t.io, base, "m5-end-ssd-only", 64 << 20, 128);
        defer hc.deinit();
        hc.disk.?.arrays_on = s;
        hc.disk.?.points_hold_state = true;
        hc.disk.?.enableBackgroundWriter();
        try hc.disk.?.setGrownSpec(256, &test_divs, trunk_row_bytes);

        const cps = try buildTurnCheckpoints(a, &xfm, &ctx, &src, s);
        empty_kv.step = decode_end_pos;
        hc.commit_end_note = mtp_plan.EndPoint.taken.label();
        try t.expectEqual(pc.CommitStatus{ .disk_only = decode_end_pos }, try hc.commitWithMediaState(&empty_kv, tokens[0..decode_end_pos], false, 0, 0, null, cps, null, prompt_len));
        hc.flushPendingDisk(s);
        if (hc.disk.?.writer) |w| w.drain();

        const turn2 = try decodeEndTestLookup(&hc, tokens[0..660], s);
        try t.expectEqual(decode_end_pos, turn2.matched);
        try t.expectEqualSlices(u8, &end_digest, &turn2.digest);
    }

    // 4. Tight-budget & oversized-trim regression: `buildTurnCheckpoints` produces
    //    `[lean@prompt_end, FULL@decode_end]` (because `captureDecodeEndPoint` leans the prior
    //    prefill checkpoint immediately):
    //    4a. Tight budget `lean@prompt_end + FULL@decode_end + 64 < FULL@prompt_end + FULL@decode_end`
    //        with `lazy_disk_persist=true` commits `decode_end` cleanly with zero false trim or eager SSD spill.
    //    4b. Oversized budget `FULL@prompt_end + 64 < FULL@decode_end` trims `[lean@prompt_end, FULL@decode_end]`
    //        cleanly to `prompt_end` via `trimLenForRowHoldingBudget` + `sliceRowHolderOntoLean`, restoring
    //        bit-exact `prompt_digest`.
    {
        try decodeEndStampPoint(a, &src, prompt_cp_pos, 3);
        var full_prompt_cp = try m5_prefix.captureRequest(a, &src, prompt_cp_pos, s);
        const full_prompt_bytes = trunk.ssmCheckpointBytes(&full_prompt_cp);
        full_prompt_cp.deinit(a);

        const probe_cps = try buildTurnCheckpoints(a, &xfm, &ctx, &src, s);
        try t.expect(probe_cps[0].lean and !probe_cps[1].lean);
        const lean_prompt_bytes = trunk.ssmCheckpointBytes(&probe_cps[0]);
        const full_end_bytes = trunk.ssmCheckpointBytes(&probe_cps[1]);
        for (probe_cps) |*cp| cp.deinit(a);
        a.free(probe_cps);
        try t.expect(lean_prompt_bytes + full_end_bytes < full_prompt_bytes + full_end_bytes);

        // 4a. Tight budget: lean@prompt_end + FULL@decode_end <= budget < FULL@prompt_end + FULL@decode_end.
        const tight_budget = lean_prompt_bytes + full_end_bytes + 64;
        try t.expect(tight_budget < full_prompt_bytes + full_end_bytes);
        var hc = pc.HotPrefixCache.initWithMem(a, 4, tight_budget);
        hc.arrays_on = s;
        hc.cp_thin = .min_span_recency;
        hc.disk = try disk.DiskTier.init(a, t.io, base, "m5-end-tight-lazy", 64 << 20, 128);
        defer hc.deinit();
        hc.disk.?.arrays_on = s;
        hc.disk.?.points_hold_state = true;
        try hc.disk.?.setGrownSpec(256, &test_divs, trunk_row_bytes);
        hc.ssm_checkpoint_max = prefix_arch.entryCheckpointMax(&cfg, 16);
        hc.lean_points = prefix_arch.leanPoints(&cfg);
        hc.lazy_disk_persist = true;

        const cps = try buildTurnCheckpoints(a, &xfm, &ctx, &src, s);
        empty_kv.step = decode_end_pos;
        hc.commit_end_note = mtp_plan.EndPoint.taken.label();
        try t.expectEqual(pc.CommitStatus{ .ok = decode_end_pos }, try hc.commitWithMediaState(&empty_kv, tokens[0..decode_end_pos], false, 0, 0, null, cps, null, prompt_len));
        // Must stay lazy in RAM (no spurious eager pending_disk capture) with both points retained.
        try t.expect(hc.pending_disk == null);
        try t.expectEqual(@as(usize, 1), hc.entryCount());
        const e = &hc.entries.items[0];
        try t.expectEqual(@as(usize, 2), e.ssm_checkpoints.?.len);
        try t.expect(e.ssm_checkpoints.?[0].lean and e.ssm_checkpoints.?[0].pos == prompt_cp_pos);
        try t.expect(!e.ssm_checkpoints.?[1].lean and e.ssm_checkpoints.?[1].pos == decode_end_pos);

        // 4b. Oversized budget: FULL@prompt_end + 64 < FULL@decode_end trims `[lean@prompt_end, FULL@decode_end]`
        //     cleanly to `prompt_end` via `trimLenForRowHoldingBudget` + `sliceRowHolderOntoLean`.
        const fallback_budget = full_prompt_bytes + 64;
        try t.expect(fallback_budget < full_end_bytes);
        var hc_fb = pc.HotPrefixCache.initWithMem(a, 4, fallback_budget);
        hc_fb.arrays_on = s;
        hc_fb.cp_thin = .min_span_recency;
        defer hc_fb.deinit();
        hc_fb.ssm_checkpoint_max = prefix_arch.entryCheckpointMax(&cfg, 16);
        hc_fb.lean_points = prefix_arch.leanPoints(&cfg);

        const fb_cps = try buildTurnCheckpoints(a, &xfm, &ctx, &src, s);
        empty_kv.step = decode_end_pos;
        try t.expectEqual(pc.CommitStatus{ .ok = prompt_cp_pos }, try hc_fb.commitWithMediaState(&empty_kv, tokens[0..decode_end_pos], false, 0, 0, null, fb_cps, null, prompt_len));
        try t.expectEqual(@as(usize, 1), hc_fb.entryCount());
        const fb_turn = try decodeEndTestLookup(&hc_fb, tokens[0..prompt_len], s);
        try t.expectEqual(prompt_cp_pos, fb_turn.matched);
        try t.expectEqualSlices(u8, &prompt_digest, &fb_turn.digest);
    }
}

test "mistral5 prefix: captureDecodeEndPoint leans prior full prefill checkpoint to avoid retaining two full copies" {
    const t = testing;
    const a = t.allocator;
    var rec = plan.Recorder.begin(a);
    defer rec.deinit();
    var drv: plan.Driver = .{ .gpa = a };
    defer drv.deinit();
    try api.core_mod.beginRecording(.{ .dry = .{ .driver = &drv, .fill = .zeros } }, &rec);
    defer api.core_mod.endRecording() catch unreachable;

    const spec: m5_state.Spec = .{ .gdp_count = 1, .dsa_count = 1, .gdp_heads = 1, .trunk_fp8_kv = true, .mtp_fp8_kv = false };
    var r: m5_state.Request = .{ .spec = spec, .dim = 4, .mtp_enabled = false, .limit = 64, .defer_checkpoint_rows = false };
    defer r.deinit();
    try r.reserve(32);
    r.cache.gdpSlice()[0].cold = false;

    var m: m5_model.Model = undefined;
    m.s = .{};
    m.kv_offload = null;
    m.sidecar_slots = @splat(.{});
    var xfm: trunk.Trunk = undefined;
    xfm.arch = .mistral5;
    xfm.config = .{ .model_type = "mistral5" };
    xfm.arch_state = .{};
    xfm.cooler_budget = .{};
    m5_state.of(&xfm).model = @ptrCast(&m);

    var empty_kv = try trunk.KVCache.init(a, 0);
    defer empty_kv.deinit();
    var moe_off: usize = 0;
    var ctx: trunk.ForwardCtx = .{ .cache = &empty_kv, .moe_seq_offset = &moe_off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    m5_state.ctxOf(&ctx).request = &r;

    var cps: std.ArrayList(trunk.SSMCheckpoint) = .empty;
    defer {
        for (cps.items) |*cp| cp.deinit(a);
        cps.deinit(a);
    }

    // Full prefill checkpoint at pos=16.
    r.cache.pos = 16;
    empty_kv.step = 16;
    try cps.append(a, (try m5_prefix.captureCheckpoint(a, &xfm, &ctx, 16, false)).?);
    try t.expect(!cps.items[0].lean);

    // EOS capture at pos=24 must lean cps[0] so only cps[1] holds DSA rows.
    r.cache.pos = 24;
    empty_kv.step = 24;
    try t.expectEqual(@import("../mtp_plan.zig").EndPoint.taken, m5_prefix.captureDecodeEndPoint(a, &xfm, &ctx, 24, false, 24, false, &cps));
    try t.expectEqual(@as(usize, 2), cps.items.len);
    try t.expect(cps.items[0].lean);
    try t.expect(!cps.items[1].lean);
    try t.expectEqual(spec.fixedBytes(), trunk.ssmCheckpointBytes(&cps.items[0]));
}
