//! End-to-end Cooler-native looped reasoning tests for DeepSeek-V4.1 (`DSV41_STQ_TINY`):
//! synthetic in-test loop exports (zero binary blobs) covering T=1 stock parity, T=2/T=3
//! forward & reference parity, shared-input LoRA stacking, grouped wo_a, joined multi-row
//! decode with mixed `thinking_mask`, DSpark verify + `extra_rings` rollback, prefix-cache
//! namespace isolation & capture/restore, billing/refusals, and D97 sealed plans (0 late
//! pipelines, 0 PlanEscape, 0 leaks).
const std = @import("std");
const testing = std.testing;
const mlx = @import("../tensor.zig");
const core = @import("../tensor/core.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const trunk_mod = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const kv_cache = @import("../kv_cache.zig");
const test_support = @import("../test_support.zig");
const model_registry = @import("../model_registry.zig");
const prefix_cache = @import("../prefix_cache.zig");
const sched = @import("../arch/sched.zig");
const exl3 = @import("sushi_trellis");

const arch = @import("arch.zig");
const dsv41_bill = @import("dsv41_bill.zig");
const dsv41_config = @import("dsv41_config.zig");
const dsv41_forward = @import("dsv41_forward.zig");
const dsv41_kernels = @import("dsv41_kernels.zig");
const dsv41_loop = @import("dsv41_loop.zig");
const dsv41_lora = @import("dsv41_lora.zig");
const dsv41_mla = @import("dsv41_mla.zig");
const dsv41_model = @import("dsv41_model.zig");
const dsv41_moe = @import("dsv41_moe.zig");
const dsv41_pipelines = @import("dsv41_pipelines.zig");
const dsv41_plan = @import("dsv41_plan.zig");
const dsv41_prefix = @import("dsv41_prefix.zig");
const dsv41_sched = @import("dsv41_sched.zig");
const dsv41_scope = @import("dsv41_scope.zig");
const dsv41_serving = @import("dsv41_serving.zig");
const dsv41_state = @import("dsv41_state.zig");
const dsv41_store = @import("dsv41_store.zig");
const dsv41_warm = @import("dsv41_warm.zig");
const dsv41_weights = @import("dsv41_weights.zig");
const expectError = @import("../test_expect.zig").expectError;

const A = mlx.mlx_array;

fn evalSlice(a: A) ![]const f32 {
    try mlx.check(mlx.mlx_array_eval(a));
    const n = mlx.mlx_array_size(a);
    return (mlx.mlx_array_data_float32(a) orelse return error.InvalidDsv41Input)[0..n];
}

fn fillDet(dst: []f32, seed: u64, scale: f32) void {
    var x = seed | 1;
    for (dst) |*v| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        const u: f32 = @floatFromInt(x & 0xFFFF);
        v.* = ((u / 32768.0) - 1.0) * scale;
    }
}

const TensorSpec = struct {
    name: []const u8,
    shape: []const usize,
    data: []const f32,
};

fn buildSafetensors(gpa: std.mem.Allocator, specs: []const TensorSpec) ![]u8 {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(gpa);
    try hdr.append(gpa, '{');
    var off: usize = 0;
    for (specs, 0..) |sp, idx| {
        if (idx > 0) try hdr.append(gpa, ',');
        const nbytes = sp.data.len * @sizeOf(f32);
        var buf: [256]u8 = undefined;
        const head = try std.fmt.bufPrint(&buf, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{sp.name});
        try hdr.appendSlice(gpa, head);
        for (sp.shape, 0..) |d, si| {
            const s = try std.fmt.bufPrint(&buf, "{s}{d}", .{ if (si > 0) "," else "", d });
            try hdr.appendSlice(gpa, s);
        }
        const tail = try std.fmt.bufPrint(&buf, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + nbytes });
        try hdr.appendSlice(gpa, tail);
        off += nbytes;
    }
    try hdr.append(gpa, '}');

    const total = 8 + hdr.items.len + off;
    const out = try gpa.alloc(u8, total);
    errdefer gpa.free(out);
    std.mem.writeInt(u64, out[0..8], hdr.items.len, .little);
    @memcpy(out[8 .. 8 + hdr.items.len], hdr.items);
    var pos = 8 + hdr.items.len;
    for (specs) |sp| {
        const bytes = std.mem.sliceAsBytes(sp.data);
        @memcpy(out[pos .. pos + bytes.len], bytes);
        pos += bytes.len;
    }
    return out;
}

const SyntheticOpts = struct {
    core: [2]u32 = .{ 6, 7 },
    coda_layers: []const u32 = &.{7},
    passes: u32 = 3,
    entry_rank: u32 = 4,
    lora_rank: u32 = 4,
    lora_alpha: f32 = 2.0,
    round: dsv41_loop.Round = .trainer,
    control: bool = false,
    delta_rms_match: ?bool = null,
    zero_entry: bool = false,
    zero_entry_b: bool = false,
    zero_lora_b: bool = false,
    seed: u64 = 0x51A7,
};

fn writeSyntheticWideAdapter(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    sub: []const u8,
    c: *const dsv41_config.Config,
    layers: []const u32,
    rank: u32,
    alpha: f32,
    zero_b: bool,
    seed_base: u64,
) !void {
    try dir.createDirPath(io, sub);
    const geom = dsv41_lora.Geometry.of(c);
    const targets = [_]dsv41_lora.Target{ .shexp_w1, .shexp_w2, .shexp_w3, .wkv, .wo_a, .wo_b, .wq_a, .wq_b };

    var specs: std.ArrayList(TensorSpec) = .empty;
    defer {
        for (specs.items) |sp| {
            gpa.free(sp.name);
            gpa.free(sp.shape);
            gpa.free(sp.data);
        }
        specs.deinit(gpa);
    }

    var seed = seed_base;
    for (layers) |li| {
        for (targets) |t| {
            const dims: [2]usize = switch (t) {
                .wq_a => .{ geom.dim, geom.q_lora },
                .wq_b => .{ geom.q_lora, geom.q_out },
                .wkv => .{ geom.dim, geom.kv_out },
                .wo_a => .{ geom.gin, geom.o_lora },
                .wo_b => .{ geom.o_in, geom.dim },
                .shexp_w1, .shexp_w3 => .{ geom.dim, geom.inter },
                .shexp_w2 => .{ geom.inter, geom.dim },
                else => unreachable,
            };
            const groups: usize = if (t == .wo_a) geom.o_groups else 1;
            for (0..groups) |g| {
                const prefix = switch (t) {
                    .wq_a, .wq_b, .wkv, .wo_b => try std.fmt.allocPrint(gpa, "blocks.{d}.attn.linears.{s}", .{ li, @tagName(t) }),
                    .wo_a => try std.fmt.allocPrint(gpa, "blocks.{d}.attn.linears.wo_a.g{d}", .{ li, g }),
                    .shexp_w1, .shexp_w2, .shexp_w3 => try std.fmt.allocPrint(gpa, "blocks.{d}.ffn.shared_experts.{s}", .{ li, @tagName(t)[6..] }),
                    else => unreachable,
                };
                defer gpa.free(prefix);

                // lora_a: [in, rank]
                {
                    const nm = try std.fmt.allocPrint(gpa, "{s}.lora_a", .{prefix});
                    errdefer gpa.free(nm);
                    const sh = try gpa.dupe(usize, &.{ dims[0], rank });
                    errdefer gpa.free(sh);
                    const dat = try gpa.alloc(f32, dims[0] * rank);
                    errdefer gpa.free(dat);
                    seed +%= 0x9E37_79B9;
                    fillDet(dat, seed, 0.08);
                    try specs.append(gpa, .{ .name = nm, .shape = sh, .data = dat });
                }
                // lora_b: [rank, out]
                {
                    const nm = try std.fmt.allocPrint(gpa, "{s}.lora_b", .{prefix});
                    errdefer gpa.free(nm);
                    const sh = try gpa.dupe(usize, &.{ rank, dims[1] });
                    errdefer gpa.free(sh);
                    const dat = try gpa.alloc(f32, rank * dims[1]);
                    errdefer gpa.free(dat);
                    seed +%= 0x85EB_CA6B;
                    if (zero_b) @memset(dat, 0) else fillDet(dat, seed, 0.08);
                    try specs.append(gpa, .{ .name = nm, .shape = sh, .data = dat });
                }
            }
        }
    }

    const payload = try buildSafetensors(gpa, specs.items);
    defer gpa.free(payload);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &sha, .{});
    const sha_hex = std.fmt.bytesToHex(sha, .lower);

    var layers_json: std.ArrayList(u8) = .empty;
    defer layers_json.deinit(gpa);
    for (layers, 0..) |li, i| {
        var lb: [32]u8 = undefined;
        const s = try std.fmt.bufPrint(&lb, "{s}{d}", .{ if (i > 0) "," else "", li });
        try layers_json.appendSlice(gpa, s);
    }

    const cfg_json = try std.fmt.allocPrint(
        gpa,
        "{{\"format\":\"{s}\",\"engine_semantics\":\"{s}\",\"activation_mode\":\"checkpoint\"," ++
            "\"rank\":{d},\"alpha\":{d},\"adapter_layers\":[{s}],\"wo_a_groups\":{d}," ++
            "\"targets\":[\"shexp_w1\",\"shexp_w2\",\"shexp_w3\",\"wkv\",\"wo_a\",\"wo_b\",\"wq_a\",\"wq_b\"]," ++
            "\"adapter_sha256\":\"{s}\"}}",
        .{
            dsv41_lora.format_wide,
            dsv41_lora.engine_semantics,
            rank,
            alpha,
            layers_json.items,
            geom.o_groups,
            sha_hex,
        },
    );
    defer gpa.free(cfg_json);

    const cfg_path = try std.fs.path.join(gpa, &.{ sub, "adapter_config.json" });
    defer gpa.free(cfg_path);
    const bin_path = try std.fs.path.join(gpa, &.{ sub, "adapter.safetensors" });
    defer gpa.free(bin_path);
    try dir.writeFile(io, .{ .sub_path = cfg_path, .data = cfg_json });
    try dir.writeFile(io, .{ .sub_path = bin_path, .data = payload });
}

fn writeSyntheticLoopExport(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    sub: []const u8,
    c: *const dsv41_config.Config,
    opts: SyntheticOpts,
) ![:0]u8 {
    try dir.createDirPath(io, sub);
    const n_entries = opts.passes - 1;
    var specs: std.ArrayList(TensorSpec) = .empty;
    defer {
        for (specs.items) |sp| {
            gpa.free(sp.name);
            gpa.free(sp.shape);
            gpa.free(sp.data);
        }
        specs.deinit(gpa);
    }
    var seed = opts.seed;
    const D: usize = c.dim;
    const hc: usize = c.hc_mult;
    const er: usize = opts.entry_rank;
    for (1..n_entries + 1) |q| {
        const entries = [_]struct { []const u8, [2]usize, f32 }{
            .{ "gs", .{ hc, D }, if (opts.zero_entry) 0.0 else 0.35 },
            .{ "gm", .{ hc, D }, if (opts.zero_entry) 0.0 else 0.20 },
            .{ "a", .{ 2 * D, er }, 0.08 },
            .{ "b", .{ er, D }, if (opts.zero_entry_b) 0.0 else 0.08 },
        };
        for (entries) |en| {
            const nm = try std.fmt.allocPrint(gpa, "entry.p{d}.{s}", .{ q, en[0] });
            errdefer gpa.free(nm);
            const sh = try gpa.dupe(usize, &en[1]);
            errdefer gpa.free(sh);
            const dat = try gpa.alloc(f32, en[1][0] * en[1][1]);
            errdefer gpa.free(dat);
            seed +%= 0xC2B2_AE35;
            if (en[2] == 0.0) @memset(dat, 0) else fillDet(dat, seed, en[2]);
            try specs.append(gpa, .{ .name = nm, .shape = sh, .data = dat });
        }
    }
    const entry_bin = try buildSafetensors(gpa, specs.items);
    defer gpa.free(entry_bin);
    var entry_sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(entry_bin, &entry_sha, .{});
    const entry_hex = std.fmt.bytesToHex(entry_sha, .lower);

    var core_layers: std.ArrayList(u32) = .empty;
    defer core_layers.deinit(gpa);
    for (opts.core[0]..opts.core[1]) |li| try core_layers.append(gpa, @intCast(li));

    const core_sub = try std.fs.path.join(gpa, &.{ sub, "core" });
    defer gpa.free(core_sub);
    try writeSyntheticWideAdapter(gpa, io, dir, core_sub, c, core_layers.items, opts.lora_rank, opts.lora_alpha, opts.zero_lora_b, opts.seed ^ 0x1111);

    const has_coda = opts.coda_layers.len > 0;
    if (has_coda) {
        const coda_sub = try std.fs.path.join(gpa, &.{ sub, "coda" });
        defer gpa.free(coda_sub);
        try writeSyntheticWideAdapter(gpa, io, dir, coda_sub, c, opts.coda_layers, opts.lora_rank, opts.lora_alpha, opts.zero_lora_b, opts.seed ^ 0x2222);
    }

    const scale = opts.lora_alpha / @as(f32, @floatFromInt(opts.lora_rank));
    const adapters_json: []const u8 = if (has_coda) "{\"core\":{},\"coda\":{}}" else "{\"core\":{}}";
    const drm_json: []const u8 = if (opts.delta_rms_match) |drm|
        (if (drm) ",\"delta_rms_match\":true" else ",\"delta_rms_match\":false")
    else
        "";
    const loop_json = try std.fmt.allocPrint(
        gpa,
        "{{\"format\":\"{s}\",\"core\":[{d},{d}],\"passes\":{d},\"entry_rank\":{d},\"hidden\":{d},\"hc_mult\":{d}," ++
            "\"lora_scale\":{d},\"lora_round\":\"{s}\",\"control\":{s}{s},\"entry_sha256\":\"{s}\",\"adapters\":{s}}}",
        .{
            dsv41_loop.format,
            opts.core[0],
            opts.core[1],
            opts.passes,
            opts.entry_rank,
            c.dim,
            c.hc_mult,
            scale,
            @tagName(opts.round),
            if (opts.control) "true" else "false",
            drm_json,
            entry_hex,
            adapters_json,
        },
    );
    defer gpa.free(loop_json);

    const json_path = try std.fs.path.join(gpa, &.{ sub, "loop.json" });
    defer gpa.free(json_path);
    const st_path = try std.fs.path.join(gpa, &.{ sub, "entry.safetensors" });
    defer gpa.free(st_path);
    try dir.writeFile(io, .{ .sub_path = json_path, .data = loop_json });
    try dir.writeFile(io, .{ .sub_path = st_path, .data = entry_bin });
    return dir.realPathFileAlloc(io, sub, gpa);
}

const TinyServed = struct {
    gpa: std.mem.Allocator,
    config: model_mod.ModelConfig,
    weights: model_weights.Weights,
    xfm: trunk_mod.Trunk,

    fn open(gpa: std.mem.Allocator, loop_spec: dsv41_loop.LoopSpec, dspark: bool) !TinyServed {
        return openWithCache(gpa, loop_spec, dspark, 64 << 20);
    }

    fn openWithCache(gpa: std.mem.Allocator, loop_spec: dsv41_loop.LoopSpec, dspark: bool, cache_bytes: u64) !TinyServed {
        const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
        const io = std.Io.Threaded.global_single_threaded.io();

        var cfg = try model_parse.parseConfig(io, gpa, dir);
        errdefer cfg.deinit(gpa);
        cfg.expert_streaming = true;
        cfg.stream_mtp_head = dspark;
        cfg.expert_cache_bytes = cache_bytes;
        cfg.expert_source_dir = try gpa.dupe(u8, dir);
        cfg.test_skip_warm = true;
        cfg.loop.spec = loop_spec;
        // Explicit test LoopSpec literals omit cd_omega_given when testing cd_omega == 0.
        if (!cfg.loop.spec.cd_omega_given and cfg.loop.spec.cd_omega == 0) cfg.loop.spec.cd_omega_given = true;

        var weights = try model_weights.loadWeightsForConfig(io, gpa, dir, &cfg, false);
        errdefer weights.deinit();
        var xfm = try trunk_mod.Trunk.init(io, gpa, cfg, &weights);
        errdefer xfm.deinit();
        arch.adoptLoaded(&cfg, &xfm.config);
        return .{ .gpa = gpa, .config = cfg, .weights = weights, .xfm = xfm };
    }

    fn deinit(self: *TinyServed) void {
        self.xfm.deinit();
        self.weights.deinit();
        self.config.deinit(self.gpa);
    }

    fn model(self: *TinyServed) *dsv41_model.Model {
        return dsv41_state.modelOf(&self.xfm).?;
    }
};

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    var m: f32 = 0;
    for (a, b) |x, y| m = @max(m, @abs(x - y));
    return m;
}

/// Independent host/f32 reference for `LoopCD-Hidden` (per-stream RMS rescale) on `[L, hc, D]`.
fn refLoopCdHost(gpa: std.mem.Allocator, final_h: []const f32, ref_h: []const f32, L: usize, hc: usize, D: usize, omega: f32, mask: u32) ![]f32 {
    const out = try gpa.alloc(f32, final_h.len);
    for (0..L) |r| {
        const apply = omega != 0 and (mask == 0xFFFF_FFFF or (r < 32 and ((mask >> @intCast(r)) & 1) != 0));
        for (0..hc) |h| {
            const base = (r * hc + h) * D;
            if (!apply) {
                @memcpy(out[base..][0..D], final_h[base..][0..D]);
                continue;
            }
            var sf: f64 = 0;
            var sh: f64 = 0;
            for (0..D) |d| {
                const ff: f64 = final_h[base + d];
                const rf: f64 = ref_h[base + d];
                const hv = ff + @as(f64, omega) * (ff - rf);
                sf += ff * ff;
                sh += hv * hv;
            }
            const rms_f = @sqrt(sf / @as(f64, @floatFromInt(D)) + 1e-6);
            const rms_h = @sqrt(sh / @as(f64, @floatFromInt(D)) + 1e-6);
            const ratio = rms_f / rms_h;
            for (0..D) |d| {
                const ff: f64 = final_h[base + d];
                const rf: f64 = ref_h[base + d];
                out[base + d] = @floatCast((ff + @as(f64, omega) * (ff - rf)) * ratio);
            }
        }
    }
    return out;
}

test "dsv41 loop wire: T=1 bit-exact stock, T=2/T=3 forward, stacked vs unstacked LoRA, zero-B no-op, and visit order (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);

    var tiny_cfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const exp_trainer = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_trainer", &tiny_cfg, .{ .round = .trainer });
    defer gpa.free(exp_trainer);
    const exp_sushi = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_sushi", &tiny_cfg, .{ .round = .sushi });
    defer gpa.free(exp_sushi);
    const exp_zero = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_zero", &tiny_cfg, .{ .zero_entry = true, .zero_lora_b = true });
    defer gpa.free(exp_zero);

    const prompt = [_]u32{ 1, 5, 9, 13, 17, 21 };
    const step_tok = [_]u32{7};

    // 1. Stock baseline (loop OFF)
    const stock_prefill, const stock_step = blk: {
        var srv = try TinyServed.open(gpa, .{}, false);
        defer srv.deinit();
        try testing.expect(!srv.config.loop.active);
        try testing.expectEqual(@as(u32, 0), dsv41_config.ofPtr(&srv.config).?.loopExtraLayers());
        try testing.expectEqual(@as(u64, 0), dsv41_config.ofPtr(&srv.config).?.loopResidentBytes());
        const m = srv.model();
        try testing.expect(m.loop == null);
        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        const lp = try dsv41_model.extend(m, &prompt, .last);
        defer _ = mlx.mlx_array_free(lp);
        const p_copy = try gpa.dupe(f32, try evalSlice(lp));
        errdefer gpa.free(p_copy);
        const ls = try dsv41_model.extend(m, &step_tok, .last);
        defer _ = mlx.mlx_array_free(ls);
        const s_copy = try gpa.dupe(f32, try evalSlice(ls));
        break :blk .{ p_copy, s_copy };
    };
    defer gpa.free(stock_prefill);
    defer gpa.free(stock_step);

    // 2. T=1 (!control) MUST be bit-exact identical to stock, and zero-B+zero-entry at T=2 leaves sites unbound.
    {
        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_trainer, .depth = 1 }, false);
        defer srv.deinit();
        try testing.expect(srv.config.loop.active);
        try testing.expectEqual(@as(u32, 1), srv.config.loop.depth);
        try testing.expectEqual(@as(u32, 0), dsv41_config.ofPtr(&srv.config).?.loopExtraLayers());
        const m = srv.model();
        // T=1 (!control) never binds entries or core/coda LoRAs: 0 resident bytes and no shared_gu banks allocated.
        try testing.expectEqual(@as(u64, 0), dsv41_config.ofPtr(&srv.config).?.loopResidentBytes());
        try testing.expectEqual(@as(u64, 0), m.loop.?.resident_bytes);
        for (m.layers[0..m.cfg.layers]) |ly| try testing.expect(ly.shared_gu == null);
        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        const lp = try dsv41_model.extend(m, &prompt, .last);
        defer _ = mlx.mlx_array_free(lp);
        try testing.expectEqualSlices(f32, stock_prefill, try evalSlice(lp));
        const ls = try dsv41_model.extend(m, &step_tok, .last);
        defer _ = mlx.mlx_array_free(ls);
        try testing.expectEqualSlices(f32, stock_step, try evalSlice(ls));
    }

    // Zero-B + zero-entry: all LoRA sites stay null (zero-B skipped) and stacked down is null.
    {
        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_zero, .depth = 2 }, false);
        defer srv.deinit();
        const m = srv.model();
        const lp = m.loop.?;
        try testing.expect(lp.entries[0].zero);
        try testing.expect(lp.core[0].q == null and lp.core[0].kv == null and lp.core[0].attn_in_stack == null and lp.core[0].ffn_in_stack == null);
        try testing.expect(lp.coda[0].q == null and lp.coda[0].oa == null);
    }

    // 3. T=2 and T=3 (both .trainer and .sushi): verify stacked == unstacked BIT-FOR-BIT, visit schedule, and non-trivial delta.
    for ([_]struct { []const u8, dsv41_loop.Round }{ .{ exp_trainer, .trainer }, .{ exp_sushi, .sushi } }) |case| {
        var srv2 = try TinyServed.open(gpa, .{ .enabled = true, .dir = case[0], .depth = 2 }, false);
        defer srv2.deinit();
        try testing.expect(srv2.config.loop.active);
        try testing.expectEqual(@as(u32, 2), srv2.config.loop.depth);
        try testing.expectEqual(@as(u32, 3), srv2.config.loop.trained_passes);
        try testing.expectEqual(@as(u32, 1), dsv41_config.ofPtr(&srv2.config).?.loopExtraLayers());
        try testing.expect(dsv41_config.ofPtr(&srv2.config).?.loopResidentBytes() > 0);
        // Visit schedule installed on expert_stream: 8 layers + 1 extra core visit = 9 visits.
        const eng = srv2.xfm.expert_stream.?;
        try testing.expectEqual(@as(usize, 9), eng.visitCount());
        const want_visits = [_]u16{ 0, 1, 2, 3, 4, 5, 6, 6, 7 };
        for (want_visits, 0..) |w, v| try testing.expectEqual(@as(?u16, w), eng.visitLayer(v));

        const m = srv2.model();
        const lp = m.loop.?;
        try testing.expect(lp.core[0].attn_in_stack != null and lp.core[0].ffn_in_stack != null);
        try testing.expect(lp.coda[0].attn_in_stack != null and lp.coda[0].ffn_in_stack != null);

        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();

        var visits_rec: std.ArrayList(usize) = .empty;
        defer visits_rec.deinit(gpa);
        m.visits_built = &visits_rec;
        defer m.visits_built = null;

        const lg_stacked = blk: {
            const p = try dsv41_model.extend(m, &prompt, .last);
            _ = mlx.mlx_array_free(p);
            const s = try dsv41_model.extend(m, &step_tok, .last);
            defer _ = mlx.mlx_array_free(s);
            break :blk try gpa.dupe(f32, try evalSlice(s));
        };
        defer gpa.free(lg_stacked);

        // Two forwards (prefill + step) => 2 * 9 = 18 visits: [0..8, 0..8].
        try testing.expectEqual(@as(usize, 18), visits_rec.items.len);
        for (0..9) |v| try testing.expectEqual(v, visits_rec.items[v]);
        for (0..9) |v| try testing.expectEqual(v, visits_rec.items[9 + v]);
        try testing.expect(maxAbsDiff(lg_stacked, stock_step) > 1e-4);

        // Temporarily disable shared-input stacking & verify bit-exact parity vs unstacked LoRA.
        const saved_core_attn = lp.core[0].attn_in_stack;
        const saved_core_ffn = lp.core[0].ffn_in_stack;
        const saved_coda_attn = lp.coda[0].attn_in_stack;
        const saved_coda_ffn = lp.coda[0].ffn_in_stack;
        lp.core[0].attn_in_stack = null;
        lp.core[0].ffn_in_stack = null;
        lp.coda[0].attn_in_stack = null;
        lp.coda[0].ffn_in_stack = null;
        defer {
            lp.core[0].attn_in_stack = saved_core_attn;
            lp.core[0].ffn_in_stack = saved_core_ffn;
            lp.coda[0].attn_in_stack = saved_coda_attn;
            lp.coda[0].ffn_in_stack = saved_coda_ffn;
        }
        dsv41_model.resetState(m);
        const lg_unstacked = blk: {
            const p = try dsv41_model.extend(m, &prompt, .last);
            _ = mlx.mlx_array_free(p);
            const s = try dsv41_model.extend(m, &step_tok, .last);
            defer _ = mlx.mlx_array_free(s);
            break :blk try gpa.dupe(f32, try evalSlice(s));
        };
        defer gpa.free(lg_unstacked);
        try testing.expectEqualSlices(f32, lg_stacked, lg_unstacked);

        // T=3 produces a distinct trajectory from T=2.
        if (case[1] == .trainer) {
            var srv3 = try TinyServed.open(gpa, .{ .enabled = true, .dir = case[0], .depth = 3 }, false);
            defer srv3.deinit();
            try testing.expectEqual(@as(u32, 2), dsv41_config.ofPtr(&srv3.config).?.loopExtraLayers());
            try testing.expectEqual(@as(usize, 10), srv3.xfm.expert_stream.?.visitCount());
            const m3 = srv3.model();
            const own3 = dsv41_model.ownBegin(m3);
            defer dsv41_model.ownEnd(m3, own3);
            const lent3 = dsv41_model.lendOwn(m3);
            defer lent3.end();
            const p3 = try dsv41_model.extend(m3, &prompt, .last);
            _ = mlx.mlx_array_free(p3);
            const s3 = try dsv41_model.extend(m3, &step_tok, .last);
            defer _ = mlx.mlx_array_free(s3);
            try testing.expect(maxAbsDiff(try evalSlice(s3), lg_stacked) > 1e-4);
        }
    }

    // 4. Independent LoopCD-Hidden kernel parity check vs host f64 reference (mixed thinking_mask).
    {
        const s = mlx.engine.stream();
        const host = mlx.engine.enter(s);
        defer host.end();
        const wide = mlx.engine.widePhase();
        defer wide.end();

        const L: usize = 3;
        const hc: usize = 4;
        const D: usize = 64;
        var f_buf: [L * hc * D]f32 = undefined;
        var r_buf: [L * hc * D]f32 = undefined;
        fillDet(&f_buf, 0xA1, 1.2);
        fillDet(&r_buf, 0xB2, 1.2);
        const fa = try mlx.newData(&f_buf, &.{ L, hc, D }, .float32);
        defer _ = mlx.mlx_array_free(fa);
        const ra = try mlx.newData(&r_buf, &.{ L, hc, D }, .float32);
        defer _ = mlx.mlx_array_free(ra);
        const mask: u32 = 0b101; // rows 0 & 2 thinking, row 1 non-thinking
        const out = try loop_ops.loopCdHidden(s, fa, ra, 0.5, mask);
        defer _ = mlx.mlx_array_free(out);
        const got = try evalSlice(out);
        const want = try refLoopCdHost(gpa, &f_buf, &r_buf, L, hc, D, 0.5, mask);
        defer gpa.free(want);
        try testing.expect(maxAbsDiff(got, want) < 1e-5);
    }
}

test "dsv41 loop wire: joined multi-row decode with mixed thinking_mask is bit-exact vs solo M=1 (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);

    var tiny_cfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const exp_dir = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_cd", &tiny_cfg, .{});
    defer gpa.free(exp_dir);

    var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 2, .cd_omega = 0.5, .cd_ref = .prev }, false);
    defer srv.deinit();
    const m = srv.model();
    m.serves_rows = true;
    m.route_spec_rebuilds = std.math.maxInt(u32);

    const prompt = [_]u32{ 2, 6, 10, 14, 18, 22 };
    const step_tok = [_]u32{9};

    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);

    // Solo M=1 with thinking=true (cd_on=true) vs thinking=false (cd_on=false).
    const solo_think = blk: {
        var req: dsv41_model.Request = .{ .thinking = true };
        defer req.deinit();
        const sc = try dsv41_model.enterForward(m, &req);
        defer sc.endForward();
        m.loop.?.cd_on = true;
        const armed_p = m.arm(.prefill);
        const p = try dsv41_model.extend(m, &prompt, .last);
        armed_p.end();
        _ = mlx.mlx_array_free(p);
        const armed_s = m.arm(.step);
        defer armed_s.end();
        const s = try dsv41_model.extend(m, &step_tok, .last);
        defer _ = mlx.mlx_array_free(s);
        break :blk try gpa.dupe(f32, try evalSlice(s));
    };
    defer gpa.free(solo_think);

    const solo_direct = blk: {
        var req: dsv41_model.Request = .{ .thinking = false };
        defer req.deinit();
        const sc = try dsv41_model.enterForward(m, &req);
        defer sc.endForward();
        m.loop.?.cd_on = false;
        const armed_p = m.arm(.prefill);
        const p = try dsv41_model.extend(m, &prompt, .last);
        armed_p.end();
        _ = mlx.mlx_array_free(p);
        const armed_s = m.arm(.step);
        defer armed_s.end();
        const s = try dsv41_model.extend(m, &step_tok, .last);
        defer _ = mlx.mlx_array_free(s);
        break :blk try gpa.dupe(f32, try evalSlice(s));
    };
    defer gpa.free(solo_direct);
    try testing.expect(maxAbsDiff(solo_think, solo_direct) > 1e-4);

    // Joined 3-row decode mixing [thinking, non-thinking, thinking].
    var reqs: [3]dsv41_model.Request = .{ .{ .thinking = true }, .{ .thinking = false }, .{ .thinking = true } };
    defer for (&reqs) |*r| r.deinit();
    for (&reqs) |*r| {
        const sc = try dsv41_model.enterForward(m, r);
        defer sc.endForward();
        m.loop.?.cd_on = r.thinking;
        const armed_p = m.arm(.prefill);
        defer armed_p.end();
        const p = try dsv41_model.extend(m, &prompt, .last);
        _ = mlx.mlx_array_free(p);
    }

    const armed_r = m.arm(.rows);
    defer armed_r.end();
    const segs = [_]dsv41_forward.Seg{
        .{ .request = &reqs[0], .ids = &step_tok, .loop_cd = true },
        .{ .request = &reqs[1], .ids = &step_tok, .loop_cd = false },
        .{ .request = &reqs[2], .ids = &step_tok, .loop_cd = true },
    };
    const joined = try dsv41_forward.extendRows(m, &segs);
    defer _ = mlx.mlx_array_free(joined);
    const jvals = try evalSlice(joined);
    const V = m.cfg.vocab;
    try testing.expectEqualSlices(f32, solo_think, jvals[0..V]);
    try testing.expectEqualSlices(f32, solo_direct, jvals[V .. 2 * V]);
    try testing.expectEqualSlices(f32, solo_think, jvals[2 * V .. 3 * V]);

    // ForwardCtx.enable_thinking = false overrides default Request.thinking = true (the --no-prefix-cache path
    // where restoreTarget never runs), producing exact solo_direct logits through forwardDsv41With.
    {
        var req: dsv41_model.Request = .{}; // default thinking = true
        defer req.deinit();
        var kc = try kv_cache.KVCache.init(gpa, srv.config.num_hidden_layers);
        defer kc.deinit();
        var off: usize = 0;
        var ctx: trunk_mod.ForwardCtx = .{
            .cache = &kc,
            .moe_seq_offset = &off,
            .ssm_entries = null,
            .capture_hidden = null,
            .vision_embeddings = null,
            .enable_thinking = false,
        };
        dsv41_state.ctxOf(&ctx).request = &req;
        const p_arr = mlx.mlx_array_new_data(&prompt, &[_]c_int{ 1, prompt.len }, 2, .uint32);
        defer _ = mlx.mlx_array_free(p_arr);
        const p_lg = try dsv41_serving.forwardDsv41With(&srv.xfm, &ctx, p_arr, m);
        _ = mlx.mlx_array_free(p_lg);
        try testing.expect(!req.thinking);
        const s_arr = mlx.mlx_array_new_data(&step_tok, &[_]c_int{ 1, 1 }, 2, .uint32);
        defer _ = mlx.mlx_array_free(s_arr);
        const s_lg = try dsv41_serving.forwardDsv41With(&srv.xfm, &ctx, s_arr, m);
        defer _ = mlx.mlx_array_free(s_lg);
        try testing.expectEqualSlices(f32, solo_direct, try evalSlice(s_lg));
    }
}

test "dsv41 loop wire: DSpark verify partial accept and abortVerifyReq rollback of extra_rings (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);

    var tiny_cfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const exp_dir = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_ds", &tiny_cfg, .{});
    defer gpa.free(exp_dir);

    var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 2 }, true);
    defer srv.deinit();
    const m = srv.model();
    m.serves_rows = true;
    m.route_spec_rebuilds = std.math.maxInt(u32);

    const prompt = [_]u32{ 3, 7, 11, 15, 19, 23 };
    const verify_ids = [_]u32{ 5, 12, 20, 28 };
    const next_tok = [_]u32{31};

    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);

    // Reference: prefill + serial accept of verify_ids[0..2] + next_tok.
    const ref_after_partial = blk: {
        var req: dsv41_model.Request = .{};
        defer req.deinit();
        const sc = try dsv41_model.enterForward(m, &req);
        defer sc.endForward();
        const p = try dsv41_model.extend(m, &prompt, .last);
        _ = mlx.mlx_array_free(p);
        const a_s = m.arm(.step);
        defer a_s.end();
        for (verify_ids[0..2]) |tok| {
            const x = try dsv41_model.extend(m, &.{tok}, .last);
            _ = mlx.mlx_array_free(x);
        }
        const lg = try dsv41_model.extend(m, &next_tok, .last);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try gpa.dupe(f32, try evalSlice(lg));
    };
    defer gpa.free(ref_after_partial);

    // Reference: prefill + immediate next_tok (used to prove abortVerifyReq rolls back extra_rings cleanly).
    const ref_after_abort = blk: {
        var req: dsv41_model.Request = .{};
        defer req.deinit();
        const sc = try dsv41_model.enterForward(m, &req);
        defer sc.endForward();
        const p = try dsv41_model.extend(m, &prompt, .last);
        _ = mlx.mlx_array_free(p);
        const a_s = m.arm(.step);
        defer a_s.end();
        const lg = try dsv41_model.extend(m, &next_tok, .last);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try gpa.dupe(f32, try evalSlice(lg));
    };
    defer gpa.free(ref_after_abort);

    // 1. Verify 4 rows + partial accept (accepted = 1 -> keep 2 rows) + next decode step.
    {
        var req: dsv41_model.Request = .{};
        defer req.deinit();
        const sc = try dsv41_model.enterForward(m, &req);
        defer sc.endForward();
        const p = try dsv41_model.extend(m, &prompt, .last);
        _ = mlx.mlx_array_free(p);
        try testing.expectEqual(@as(usize, 1), req.state.?.extra_rings.len);
        try testing.expectEqual(@as(usize, 1), req.state.?.verify_extra_rings.len);
        // heldBytes accounts for st.verify_extra_rings beside st.verify_mh.
        const held_with = dsv41_store.heldBytes(&req.state.?);
        const saved_ver = req.state.?.verify_extra_rings;
        req.state.?.verify_extra_rings = &.{};
        const held_without = dsv41_store.heldBytes(&req.state.?);
        req.state.?.verify_extra_rings = saved_ver;
        try testing.expect(held_with > held_without);

        const v_lg = try dsv41_forward.verify(m, &verify_ids);
        _ = mlx.mlx_array_free(v_lg);
        try testing.expectEqual(@as(usize, 1), req.state.?.verify.?.extra_rings.len);
        try dsv41_forward.finishVerify(m, 1);
        try testing.expect(req.state.?.verify == null);
        try testing.expectEqual(@as(usize, prompt.len + 2), req.state.?.n);

        const a_s = m.arm(.step);
        defer a_s.end();
        const lg = try dsv41_model.extend(m, &next_tok, .last);
        defer _ = mlx.mlx_array_free(lg);
        try testing.expectEqualSlices(f32, ref_after_partial, try evalSlice(lg));
    }

    // 2. Grouped verify + abortVerifyReq: extra_rings must roll back to pre-verify bytes identically.
    {
        var req: dsv41_model.Request = .{};
        defer req.deinit();
        {
            const sc = try dsv41_model.enterForward(m, &req);
            defer sc.endForward();
            const p = try dsv41_model.extend(m, &prompt, .last);
            _ = mlx.mlx_array_free(p);
        }
        try dsv41_forward.beginVerifyReq(m, &req, verify_ids.len);
        {
            const a_r = m.arm(.rows);
            defer a_r.end();
            const j = try dsv41_forward.extendRows(m, &.{.{ .request = &req, .ids = &verify_ids }});
            _ = mlx.mlx_array_free(j);
        }
        dsv41_forward.abortVerifyReq(m, &req);
        try testing.expect(req.state.?.verify == null);
        try testing.expectEqual(prompt.len, req.state.?.n);

        const sc = try dsv41_model.enterForward(m, &req);
        defer sc.endForward();
        const a_s = m.arm(.step);
        defer a_s.end();
        const lg = try dsv41_model.extend(m, &next_tok, .last);
        defer _ = mlx.mlx_array_free(lg);
        try testing.expectEqualSlices(f32, ref_after_abort, try evalSlice(lg));
    }
}

test "dsv41 loop wire: last KV joined DSpark abort and partial accept preserve the kept prefix (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const cfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try writeSyntheticLoopExport(gpa, io, tmp.dir, "last_verify", &cfg, .{});
    defer gpa.free(path);
    var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = path, .depth = 3, .kv_mode = .last, .kv_mode_given = true, .route_reuse = .full, .route_reuse_given = true }, true);
    defer srv.deinit();
    const m = srv.model();
    m.serves_rows = true;
    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    var reqs: [2]dsv41_model.Request = @splat(.{});
    defer for (&reqs) |*req| req.deinit();
    const prompts = [_][4]u32{ .{ 3, 7, 11, 15 }, .{ 4, 8, 12, 16 } };
    const drafts = [_]u32{ 5, 12, 20 };
    for (&reqs, &prompts) |*req, *prompt| {
        const sc = try dsv41_model.enterForward(m, req);
        defer sc.endForward();
        _ = mlx.mlx_array_free(try dsv41_model.extend(m, prompt, .last));
        try testing.expectEqual(0, req.state.?.verify_extra_rings.len);
    }
    for (&reqs) |*req| try dsv41_forward.beginVerifyReq(m, req, drafts.len);
    {
        const armed = m.arm(.rows);
        defer armed.end();
        _ = mlx.mlx_array_free(try dsv41_forward.extendRows(m, &.{
            .{ .request = &reqs[0], .ids = &drafts },
            .{ .request = &reqs[1], .ids = &drafts },
        }));
    }
    dsv41_forward.abortVerifyReq(m, &reqs[0]);
    {
        const sc = try dsv41_model.enterForward(m, &reqs[1]);
        defer sc.endForward();
        try dsv41_forward.finishVerify(m, 0);
    }
    for (&reqs, &prompts, 0..) |*req, *prompt, keep| {
        try testing.expectEqual(prompt.len + keep, req.state.?.n);
        const sc = try dsv41_model.enterForward(m, req);
        defer sc.endForward();
        const armed = m.arm(.step);
        defer armed.end();
        const got = try dsv41_model.extend(m, &.{31}, .last);
        defer _ = mlx.mlx_array_free(got);
        const actual = try gpa.dupe(f32, try evalSlice(got));
        defer gpa.free(actual);
        dsv41_model.resetState(m);
        _ = mlx.mlx_array_free(try dsv41_model.extend(m, prompt, .last));
        if (keep > 0) _ = mlx.mlx_array_free(try dsv41_model.extend(m, drafts[0..keep], .last));
        const expected = try dsv41_model.extend(m, &.{31}, .last);
        defer _ = mlx.mlx_array_free(expected);
        try testing.expectEqualSlices(f32, try evalSlice(expected), actual);
    }
}

test "dsv41 loop wire: prefix-cache namespace isolation, extra_rings capture/restore, billing, and refusals (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);

    var tiny_cfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const exp_dir = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_pfx", &tiny_cfg, .{});
    defer gpa.free(exp_dir);

    // Prefix namespace isolation: stock vs T=2 vs T=2+cd_omega produce distinct diskLayoutKey strings.
    var srv_stock = try TinyServed.open(gpa, .{}, false);
    defer srv_stock.deinit();
    var srv_t2 = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 2 }, false);
    defer srv_t2.deinit();
    var srv_cd = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 2, .cd_omega = 0.4 }, false);
    defer srv_cd.deinit();

    const k_stock = (try dsv41_prefix.diskLayoutKey(gpa, &srv_stock.config, dir, &srv_stock.xfm)).?;
    defer gpa.free(k_stock);
    const k_t2 = (try dsv41_prefix.diskLayoutKey(gpa, &srv_t2.config, dir, &srv_t2.xfm)).?;
    defer gpa.free(k_t2);
    const k_cd = (try dsv41_prefix.diskLayoutKey(gpa, &srv_cd.config, dir, &srv_cd.xfm)).?;
    defer gpa.free(k_cd);
    try testing.expect(!std.mem.eql(u8, k_stock, k_t2));
    try testing.expect(!std.mem.eql(u8, k_t2, k_cd));
    try testing.expect(!std.mem.eql(u8, k_stock, k_cd));

    // Adapter round changes the arena and warm sweep. The shader scope shares identical kernel geometry.
    const exp_sushi = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_pfx_sushi", &tiny_cfg, .{ .round = .sushi });
    defer gpa.free(exp_sushi);
    var srv_sushi = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_sushi, .depth = 2 }, false);
    defer srv_sushi.deinit();
    const mk: @import("../pipeline_manifest.zig").Key = .{ .build = "0123456789abcdef".*, .scope = "fedcba9876543210".* };
    const env_tr = dsv41_plan.envelopeKeyFor(mk, srv_t2.model(), srv_t2.xfm.expert_stream, 64, 16, 1, false, false, 0, false);
    const env_su = dsv41_plan.envelopeKeyFor(mk, srv_sushi.model(), srv_sushi.xfm.expert_stream, 64, 16, 1, false, false, 0, false);
    try testing.expect(!std.mem.eql(u8, &env_tr, &env_su));
    const wm_tr = arch.archWarmMarker(mk.scope, &srv_t2.config, srv_t2.model(), srv_t2.xfm.expert_stream, dsv41_state.stqExpertsOf(&srv_t2.xfm), 16);
    const wm_su = arch.archWarmMarker(mk.scope, &srv_sushi.config, srv_sushi.model(), srv_sushi.xfm.expert_stream, dsv41_state.stqExpertsOf(&srv_sushi.xfm), 16);
    try testing.expect(!std.mem.eql(u8, &wm_tr, &wm_su));
    const sk_tr = dsv41_pipelines.scopeKey(&srv_t2.config);
    const sk_su = dsv41_pipelines.scopeKey(&srv_sushi.config);
    try testing.expectEqualSlices(u8, &sk_tr, &sk_su);
    try testing.expect(!std.mem.eql(u8, &sk_tr, &dsv41_pipelines.scopeKey(&srv_stock.config)));

    // 3. Billing: active loop bills loopResidentBytes + loopExtraRingBytes; stock stays strictly lower and byte-identical.
    try testing.expect(arch.residentExtra(&srv_t2.config) > arch.residentExtra(&srv_stock.config));
    try testing.expectEqual(
        arch.residentExtra(&srv_stock.config) + dsv41_config.ofPtr(&srv_t2.config).?.loopResidentBytes(),
        arch.residentExtra(&srv_t2.config),
    );
    const t_stock = dsv41_bill.ledgerTerms(&srv_stock.config, 0, 64).?;
    const t_t2 = dsv41_bill.ledgerTerms(&srv_t2.config, 0, 64).?;
    try testing.expect(t_t2.fixed > t_stock.fixed);
    try testing.expect(t_t2.points > t_stock.points);
    try testing.expect(dsv41_bill.slotRing(&srv_t2.config, 0).? > dsv41_bill.slotRing(&srv_stock.config, 0).?);
    try testing.expect(dsv41_bill.diskTokenBytes(&srv_t2.config, 0).? >= dsv41_bill.diskTokenBytes(&srv_stock.config, 0).?);
    // At release-scale window (128x512), extra rings strictly increase per-token SSD bytes too.
    const rel = try dsv41_config.parseText(dsv41_config.release_config);
    try testing.expect(dsv41_prefix.diskBytesPerTokenWithExtra(&rel, true, 12) > dsv41_prefix.diskBytesPerToken(&rel, true));

    // 4. Multi-turn capture & restore preserves extra_rings bit-exact.
    const m = srv_t2.model();
    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    const prompt = [_]u32{ 4, 8, 12, 16, 20, 24 };
    const follow = [_]u32{ 29, 33 };

    const p0 = try dsv41_model.extend(m, &prompt, .last);
    _ = mlx.mlx_array_free(p0);
    var ckpt = try dsv41_prefix.capture(gpa, m, prompt.len);
    defer ckpt.deinit(gpa);
    try testing.expectEqual(dsv41_prefix.snapshotLayers(m), ckpt.layers.len);

    const cont_uninterrupted = blk: {
        const l1 = try dsv41_model.extend(m, follow[0..1], .last);
        _ = mlx.mlx_array_free(l1);
        const l2 = try dsv41_model.extend(m, follow[1..2], .last);
        defer _ = mlx.mlx_array_free(l2);
        break :blk try gpa.dupe(f32, try evalSlice(l2));
    };
    defer gpa.free(cont_uninterrupted);

    dsv41_model.resetState(m);
    try dsv41_prefix.restore(m, &ckpt, &prompt);
    const l1_r = try dsv41_model.extend(m, follow[0..1], .last);
    _ = mlx.mlx_array_free(l1_r);
    const l2_r = try dsv41_model.extend(m, follow[1..2], .last);
    defer _ = mlx.mlx_array_free(l2_r);
    try testing.expectEqualSlices(f32, cont_uninterrupted, try evalSlice(l2_r));
}

test "dsv41 loop wire: last KV wrapped prefill and prefix replay with reused routes (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    var cfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_last", &cfg, .{});
    defer gpa.free(path);
    const ids = [_]u32{ 3, 7, 11, 15, 19, 23, 27, 31, 35 };
    for ([_]dsv41_loop.LoopRouteReuse{ .full, .indices }) |mode| {
        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = path, .depth = 3, .kv_mode = .last, .kv_mode_given = true, .route_reuse = mode, .route_reuse_given = true }, false);
        defer srv.deinit();
        const m = srv.model();
        try testing.expectEqual(.last, srv.config.loop.kv_mode);
        try testing.expectEqual(mode, srv.config.loop.route_reuse);
        try testing.expectEqual(0, m.cfg.loopExtraLayers());
        if (mode == .indices) m.loop.?.ring_window = 4;
        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        _ = mlx.mlx_array_free(try dsv41_model.extend(m, &ids, .last));
        try testing.expectEqual(0, m.dec_state.?.extra_rings.len);
        var cp = try dsv41_prefix.capture(gpa, m, ids.len);
        defer cp.deinit(gpa);
        const lg = try dsv41_model.extend(m, &ids, .last);
        defer _ = mlx.mlx_array_free(lg);
        const expected = try gpa.dupe(f32, try evalSlice(lg));
        defer gpa.free(expected);
        dsv41_model.resetState(m);
        try dsv41_prefix.restore(m, &cp, &ids);
        const replay = try dsv41_model.extend(m, &ids, .last);
        defer _ = mlx.mlx_array_free(replay);
        try testing.expectEqualSlices(f32, expected, try evalSlice(replay));
    }
}

test "dsv41 loop wire: D97 sealed plans warm with 0 late pipelines, 0 PlanEscape, and exact replay parity (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);

    var tiny_cfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const exp_dir = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_plan", &tiny_cfg, .{});
    defer gpa.free(exp_dir);

    var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 2, .cd_omega = 0.35 }, true);
    defer srv.deinit();
    const m = srv.model();
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 128);

    // 1. Two-fill plan verification (recordChecked) across decode, verify, joined, and wide chunks under loop.
    {
        var p1 = try dsv41_plan.recordChecked(m, gpa, .{ .phase = .forward, .rows = 1, .n = @min(reach - 1, m.cfg.window), .want = .last, .route_spec = m.route_spec }, reach);
        defer p1.deinit();
        var pv = try dsv41_plan.recordChecked(m, gpa, .{ .phase = .forward, .rows = 3, .n = 1, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = m.route_spec }, reach);
        defer pv.deinit();
        const groups = [_]u32{ 1, 1 };
        const ns = [_]usize{ 0, 4 };
        var pj = try dsv41_plan.recordChecked(m, gpa, .{ .phase = .joined, .rows = 2, .groups = &groups, .ns = &ns, .lazy_head = true }, reach);
        defer pj.deinit();
        var pw = try dsv41_plan.recordChecked(m, gpa, .{ .phase = .wide, .rows = 24, .n = 0, .want = .last, .route_spec = false }, reach);
        defer pw.deinit();
    }

    // 2. Reference decode + verify outputs on pool before installing D97 plans.
    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    const prompt = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69 };
    const step_ref = blk: {
        try dsv41_model.reserveNew(m, reach);
        const a_pre = m.arm(.prefill);
        const lg_p = try dsv41_model.extendVision(m, &prompt, .last, dsv41_weights.SPAN, null);
        a_pre.end();
        _ = mlx.mlx_array_free(lg_p);
        const a_step = m.arm(.step);
        defer a_step.end();
        const lg_s = try dsv41_model.extend(m, &.{7}, .last);
        defer _ = mlx.mlx_array_free(lg_s);
        break :blk try gpa.dupe(f32, try evalSlice(lg_s));
    };
    defer gpa.free(step_ref);
    dsv41_model.resetState(m);

    // 3. Record + build D97 arena + warm loop & model pipelines, then seal + refuse pool asks.
    const plans = try dsv41_plan.record(m, gpa, reach, 24, 0);
    m.plans = plans;
    try dsv41_plan.makeArena(m, plans);
    try loop_ops.warmLoopPipelines(dsv41_model.stateStream(m), m.act);
    try dsv41_warm.warmKernelsFor(m, .all);

    const pool_was = core.poolGate();
    const pipelines_sealed = core.pipelines;
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};

    try dsv41_model.reserveNew(m, reach);
    {
        const wide_lg = try dsv41_plan.wide(m, &prompt, .last, null);
        _ = mlx.mlx_array_free(wide_lg);
    }
    {
        const step_lg = try dsv41_plan.run(m, &.{7}, .last, null);
        defer _ = mlx.mlx_array_free(step_lg);
        try testing.expectEqualSlices(f32, step_ref, try evalSlice(step_lg));
    }
    {
        const ver_lg = try dsv41_plan.runVerify(m, &.{ 11, 13, 15 });
        defer _ = mlx.mlx_array_free(ver_lg);
        _ = try evalSlice(ver_lg);
        try dsv41_plan.runFinishVerify(m, 1);
    }
    // Zero late pipelines compiled after warm/seal!
    try testing.expectEqual(pipelines_sealed, core.pipelines);
}

test "dsv41 loop wire: a non-thinking request under armed LoopCD releases its shared prefill point at write-through, so the next sealed wide chunk copies no row buffer (0 PlanEscape) (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);

    var tiny_cfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const exp_dir = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_skip_wt", &tiny_cfg, .{});
    defer gpa.free(exp_dir);

    var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 2, .cd_omega = 0.35 }, false);
    defer srv.deinit();
    const m = srv.model();
    try testing.expect(m.loop.?.cdArmed());
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 128);

    const plans = try dsv41_plan.record(m, gpa, reach, 24, 0);
    m.plans = plans;
    try dsv41_plan.makeArena(m, plans);
    try loop_ops.warmLoopPipelines(dsv41_model.stateStream(m), m.act);
    try dsv41_warm.warmKernelsFor(m, .all);
    _ = try m.ensurePlaceholder();

    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();
    try dsv41_model.reserveNew(m, reach);

    var ids: [40]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast(1 + 4 * i);
    {
        const lg = try dsv41_plan.wide(m, ids[0..20], .last, null);
        _ = mlx.mlx_array_free(lg);
    }

    // A prefill point past `MIN_PERSIST_TOKENS` with write-through armed shares the request's rows (`captureShared`).
    var cps = [1]trunk_mod.SSMCheckpoint{try dsv41_prefix.captureShared(gpa, m, 20)};
    defer cps[0].deinit(gpa);

    // The serving pool is sealed: an ask the wide chunk keeps past its band is `PlanEscape`.
    const pool_was = core.poolGate();
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};

    var xfm = test_support.testTrunk("deepseek_v41");
    var lm: model_registry.LoadedModel = undefined;
    var slot = sched.testSlot(&xfm, &lm, .{ .model_type = "deepseek_v41" });
    slot.enable_thinking = false;
    dsv41_state.of(&xfm).model = m;
    var hc = prefix_cache.HotPrefixCache.init(gpa, 1 << 20);
    defer hc.deinit();
    var entry_id: ?u64 = null;
    var slot_view = sched.slotView(&slot, 0);
    try testing.expect(dsv41_sched.writeThrough(&hc, &slot_view, &entry_id, ids[0..20], .{}, &cps, false, dsv41_model.stateStream(m)));
    try testing.expect(cps[0].isReleased());
    try testing.expectEqual(@as(usize, 0), hc.entries.items.len);

    {
        const lg = try dsv41_plan.wide(m, ids[20..40], .last, null);
        defer _ = mlx.mlx_array_free(lg);
        _ = try evalSlice(lg);
    }
    try testing.expectEqual(@as(usize, 40), (try dsv41_model.currentState(m)).?.n);
}

test "dsv41 loop wire: final core pass skips settleLast / settleLastRows without cd_ref (1 fewer drain, bit-exact) (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);

    var tiny_cfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const exp_dir = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_settle_skip", &tiny_cfg, .{});
    defer gpa.free(exp_dir);

    // Open with a budgeted expert cache so layers stream with route speculation (`spec.can == true`),
    // and cd_omega > 0 so toggling cd_on / seg.loop_cd cleanly compares no-cd vs cd on the exact same model.
    const cache_bytes = 3 * tiny_cfg.layers * try @import("dsv41_stream.zig").expertBytes(&tiny_cfg);
    var srv = try TinyServed.openWithCache(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 3, .cd_omega = 0.25, .cd_ref = .prev }, false, cache_bytes);
    defer srv.deinit();
    const m = srv.model();
    m.serves_rows = true;
    m.route_spec_rebuilds = std.math.maxInt(u32);

    const prompt = [_]u32{ 3, 7, 11, 15, 19, 23 };
    const step_tok = [_]u32{27};
    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);

    // 1. Solo rows=1: route_spec=true (skips final-pass settleLast when cd_on=false) == route_spec=false BIT-FOR-BIT,
    //    and records strictly 1 fewer `settle_last` drain than when `cd_on=true`!
    const solo_nospec = blk: {
        var req: dsv41_model.Request = .{ .thinking = false };
        defer req.deinit();
        const sc = try dsv41_model.enterForward(m, &req);
        defer sc.endForward();
        m.loop.?.cd_on = false;
        const was_spec = m.route_spec;
        m.route_spec = false;
        defer m.route_spec = was_spec;
        const ap = m.arm(.prefill);
        const p = try dsv41_model.extend(m, &prompt, .last);
        ap.end();
        _ = mlx.mlx_array_free(p);
        const as = m.arm(.step);
        defer as.end();
        const s = try dsv41_model.extend(m, &step_tok, .last);
        defer _ = mlx.mlx_array_free(s);
        break :blk try gpa.dupe(f32, try evalSlice(s));
    };
    defer gpa.free(solo_nospec);

    var solo_settles_nocd: u64 = 0;
    const solo_spec = blk: {
        var req: dsv41_model.Request = .{ .thinking = false };
        defer req.deinit();
        const sc = try dsv41_model.enterForward(m, &req);
        defer sc.endForward();
        m.loop.?.cd_on = false;
        const ap = m.arm(.prefill);
        const p = try dsv41_model.extend(m, &prompt, .last);
        ap.end();
        _ = mlx.mlx_array_free(p);
        const as = m.arm(.step);
        defer as.end();
        const before = dsv41_weights.readsAt(.settle_last);
        const s = try dsv41_model.extend(m, &step_tok, .last);
        defer _ = mlx.mlx_array_free(s);
        const vals = try gpa.dupe(f32, try evalSlice(s));
        solo_settles_nocd = dsv41_weights.readsAt(.settle_last) - before;
        break :blk vals;
    };
    defer gpa.free(solo_spec);
    try testing.expectEqualSlices(f32, solo_nospec, solo_spec);

    var solo_settles_cd: u64 = 0;
    {
        var req: dsv41_model.Request = .{ .thinking = true };
        defer req.deinit();
        const sc = try dsv41_model.enterForward(m, &req);
        defer sc.endForward();
        m.loop.?.cd_on = true;
        const ap = m.arm(.prefill);
        const p = try dsv41_model.extend(m, &prompt, .last);
        ap.end();
        _ = mlx.mlx_array_free(p);
        const as = m.arm(.step);
        defer as.end();
        const before = dsv41_weights.readsAt(.settle_last);
        const s = try dsv41_model.extend(m, &step_tok, .last);
        defer _ = mlx.mlx_array_free(s);
        _ = try evalSlice(s);
        solo_settles_cd = dsv41_weights.readsAt(.settle_last) - before;
    }
    try testing.expect(solo_settles_cd >= 2);
    try testing.expectEqual(solo_settles_cd - 1, solo_settles_nocd);

    // 2. Joined rows=2: `loop_cd = false` on all rows skips final-pass `settleLastRows`, matching `solo_nospec`
    //    bit-for-bit on every row and saving 1 `settle_last` drain vs `loop_cd = true`.
    var reqs: [2]dsv41_model.Request = .{ .{ .thinking = false }, .{ .thinking = false } };
    defer for (&reqs) |*r| r.deinit();
    for (&reqs) |*r| {
        const sc = try dsv41_model.enterForward(m, r);
        defer sc.endForward();
        m.loop.?.cd_on = false;
        const ap = m.arm(.prefill);
        defer ap.end();
        const p = try dsv41_model.extend(m, &prompt, .last);
        _ = mlx.mlx_array_free(p);
    }
    const ar = m.arm(.rows);
    defer ar.end();
    const segs_nocd = [_]dsv41_forward.Seg{
        .{ .request = &reqs[0], .ids = &step_tok, .loop_cd = false },
        .{ .request = &reqs[1], .ids = &step_tok, .loop_cd = false },
    };
    const b_j0 = dsv41_weights.readsAt(.settle_last);
    const j_nocd = try dsv41_forward.extendRows(m, &segs_nocd);
    defer _ = mlx.mlx_array_free(j_nocd);
    const j_vals = try evalSlice(j_nocd);
    const joined_settles_nocd = dsv41_weights.readsAt(.settle_last) - b_j0;
    const V = m.cfg.vocab;
    try testing.expectEqualSlices(f32, solo_nospec, j_vals[0..V]);
    try testing.expectEqualSlices(f32, solo_nospec, j_vals[V .. 2 * V]);

    const segs_cd = [_]dsv41_forward.Seg{
        .{ .request = &reqs[0], .ids = &step_tok, .loop_cd = true },
        .{ .request = &reqs[1], .ids = &step_tok, .loop_cd = false },
    };
    const b_j1 = dsv41_weights.readsAt(.settle_last);
    const j_cd = try dsv41_forward.extendRows(m, &segs_cd);
    defer _ = mlx.mlx_array_free(j_cd);
    _ = try evalSlice(j_cd);
    const joined_settles_cd = dsv41_weights.readsAt(.settle_last) - b_j1;
    try testing.expect(joined_settles_cd >= 2);
    try testing.expectEqual(joined_settles_cd - 1, joined_settles_nocd);
}

test "dsv41 loop wire: fused #2/#3/#4a/#4b parity vs unfused ref across L=1 and L=2..4, trainer/sushi, 0 late pipelines (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);

    var tiny_cfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const exp_tr = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_fuse_tr", &tiny_cfg, .{ .round = .trainer });
    defer gpa.free(exp_tr);
    const exp_su = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_fuse_su", &tiny_cfg, .{ .round = .sushi });
    defer gpa.free(exp_su);

    for ([_]struct { dir: []const u8, round: dsv41_loop.Round }{
        .{ .dir = exp_tr, .round = .trainer },
        .{ .dir = exp_su, .round = .sushi },
    }) |rc| {
        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = rc.dir, .depth = 2 }, false);
        defer srv.deinit();
        const m = srv.model();
        const lp = m.loop.?;
        const li = lp.meta.core_start;
        try testing.expect(lp.core[0].attn_in_stack != null and lp.core[0].ffn_in_stack != null);
        // Lever A: non-destructive shared_gu is built on adapted STQ layers while shared[0..2] stay row-contiguous for Pass 0 stock sharedBank.
        try testing.expect(m.layers[li].shared_gu != null);
        try testing.expect(dsv41_weights.sharedBank(&m.layers[li]) != null);
        try testing.expect(core.of(m.layers[li].shared[0].stq.?.p.trellis).rowContiguous());
        try testing.expect(core.of(m.layers[li].shared[1].stq.?.p.trellis).rowContiguous());
        // Stock (unadapted) layer before core_start does NOT allocate shared_gu.
        try testing.expect(m.layers[0].shared_gu == null);

        // Warm all loop & model pipelines, then seal to prove 0 late pipelines fire across #2/#3/#4a/#4b!
        try loop_ops.warmLoopPipelines(dsv41_model.stateStream(m), m.act);
        try dsv41_warm.warmKernelsFor(m, .all);

        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();

        const was_sealed = core.sealed;
        defer core.sealed = was_sealed;

        // Bind core LoRA onto layer `li` for direct component parity tests, always restoring to null.
        const ly = &m.layers[li];
        ly.lora = &lp.core[0];
        defer ly.lora = null;

        const dim_h: usize = m.cfg.dim;
        const og: usize = m.cfg.o_groups;
        const gin: usize = m.cfg.heads * m.cfg.head_dim / og;
        const hc: usize = m.cfg.hc_mult;
        const actx = m.attnCtx();

        // Store L=1 solo outputs to verify L=4 row-0 bit-exact parity.
        var solo_sh: ?[]f32 = null;
        defer if (solo_sh) |v| gpa.free(v);
        var solo_q: ?[]f32 = null;
        defer if (solo_q) |v| gpa.free(v);
        var solo_kv: ?[]f32 = null;
        defer if (solo_kv) |v| gpa.free(v);
        var solo_rm: ?[]f32 = null;
        defer if (solo_rm) |v| gpa.free(v);
        var solo_exp: ?[]f32 = null;
        defer if (solo_exp) |v| gpa.free(v);
        var solo_qrope: ?[]f32 = null;
        defer if (solo_qrope) |v| gpa.free(v);

        var fused_late: u64 = 0;

        for ([_]usize{ 1, 4 }) |L| {
            var sc: dsv41_scope.Scope = .{ .a = gpa, .s = m.s, .rows = m.rows };
            defer sc.deinit();

            const h_buf = try gpa.alloc(f32, L * dim_h);
            defer gpa.free(h_buf);
            fillDet(h_buf, 0x9100 + @as(u64, @backingInt(rc.round)), 1.2);
            const h_f32 = try sc.floats(h_buf, &.{ @intCast(L), @intCast(dim_h) });
            const h = try sc.astype(h_f32, m.act);

            // 1. Opt #2: sharedExpert fused loraUpPairSwigluStacked & loraUpPairSwiglu vs unfused linLora + clampedSwiglu (BIT-EXACT).
            const sl: dsv41_weights.SharedLayer = .{
                .ly = ly,
                .li = li,
                .act = m.act,
                .fused = m.fused,
                .swiglu_limit = m.cfg.swiglu_limit,
            };
            const sh_stacked = blk: {
                core.sealed = true;
                defer core.sealed = false;
                const p_b1 = core.pipelines;
                const res = try dsv41_weights.sharedExpert(&sc, sl, h);
                fused_late += core.pipelines - p_b1;
                break :blk res;
            };
            const sh_stk_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(sh_stacked, .float32)));
            defer gpa.free(sh_stk_vals);

            const saved_ffn_stk = lp.core[0].ffn_in_stack;
            lp.core[0].ffn_in_stack = null;
            const sh_unstacked = blk: {
                defer lp.core[0].ffn_in_stack = saved_ffn_stk;
                core.sealed = true;
                defer core.sealed = false;
                const p_b1u = core.pipelines;
                const res = try dsv41_weights.sharedExpert(&sc, sl, h);
                fused_late += core.pipelines - p_b1u;
                break :blk res;
            };
            const sh_unstk_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(sh_unstacked, .float32)));
            defer gpa.free(sh_unstk_vals);
            try testing.expectEqualSlices(f32, sh_stk_vals, sh_unstk_vals);

            const ref_g = try dsv41_weights.linLora(&sc, &ly.shared[0], h, lp.core[0].sh[0]);
            const ref_u = try dsv41_weights.linLora(&sc, &ly.shared[1], h, lp.core[0].sh[1]);
            const ref_act = try sc.astype(try dsv41_weights.clampedSwiglu(&sc, ref_g, ref_u, m.cfg.swiglu_limit), m.act);
            const ref_sh = try dsv41_weights.linLora(&sc, &ly.shared[2], ref_act, lp.core[0].sh[2]);
            const ref_sh_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(ref_sh, .float32)));
            defer gpa.free(ref_sh_vals);
            try testing.expectEqualSlices(f32, ref_sh_vals, sh_stk_vals);

            // Lever A: shared_gu (1-launch STQ) vs shared_gu = null (2-launch STQ) BIT-EXACT, both NAX and off-NAX!
            const saved_shared_gu = ly.shared_gu;
            ly.shared_gu = null;
            const sh_no_gu = blk_ng: {
                defer ly.shared_gu = saved_shared_gu;
                break :blk_ng try dsv41_weights.sharedExpert(&sc, sl, h);
            };
            const sh_no_gu_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(sh_no_gu, .float32)));
            defer gpa.free(sh_no_gu_vals);
            try testing.expectEqualSlices(f32, sh_no_gu_vals, sh_stk_vals);

            // Lever A off-NAX parity check via device.forceMatrix(false) (bypasses pinned NAX Geo!) AND Pass 0 stock sharedBank sanity check.
            {
                const ds = exl3.device.forceMatrix(false);
                defer ds.end();
                const sh_off_gu = try dsv41_weights.sharedExpert(&sc, sl, h);
                const sh_off_gu_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(sh_off_gu, .float32)));
                defer gpa.free(sh_off_gu_vals);
                ly.shared_gu = null;
                defer ly.shared_gu = saved_shared_gu;
                const sh_off_ref = try dsv41_weights.sharedExpert(&sc, sl, h);
                const sh_off_ref_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(sh_off_ref, .float32)));
                defer gpa.free(sh_off_ref_vals);
                try testing.expectEqualSlices(f32, sh_off_ref_vals, sh_off_gu_vals);
            }
            // Partial shared-LoRA (sh[0]-only and sh[2]-only) subcases exercising applyLoraToBase with shared_gu vs shared_gu = null.
            for ([_]dsv41_weights.LayerLora{
                .{ .sh = .{ lp.core[0].sh[0], null, null } },
                .{ .sh = .{ null, null, lp.core[0].sh[2] } },
            }) |partial| {
                const saved_lora = ly.lora;
                ly.lora = &partial;
                defer ly.lora = saved_lora;
                const p_got = try dsv41_weights.sharedExpert(&sc, sl, h);
                const p_got_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(p_got, .float32)));
                defer gpa.free(p_got_vals);
                ly.shared_gu = null;
                defer ly.shared_gu = saved_shared_gu;
                const p_ref = try dsv41_weights.sharedExpert(&sc, sl, h);
                const p_ref_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(p_ref, .float32)));
                defer gpa.free(p_ref_vals);
                try testing.expectEqualSlices(f32, p_ref_vals, p_got_vals);
            }
            {
                const saved_lora = ly.lora;
                ly.lora = null;
                defer ly.lora = saved_lora;
                try testing.expect(dsv41_weights.sharedBank(ly) != null);
                const stock_sh = try dsv41_weights.sharedExpert(&sc, sl, h);
                _ = try evalSlice(try sc.astype(stock_sh, .float32));
            }

            if (L == 1) {
                solo_sh = try gpa.dupe(f32, sh_stk_vals);
            } else {
                try testing.expectEqualSlices(f32, solo_sh.?, sh_stk_vals[0..dim_h]);
            }

            // 2. Opt #3: attnQuery fused loraUpAddRmsNorm (stacked == unstacked BIT-EXACT, tight parity vs unfused linLora + sc.rms).
            const in_stk = blk: {
                core.sealed = true;
                defer core.sealed = false;
                const p_b2 = core.pipelines;
                const res = try dsv41_mla.attnQuery(&sc, actx, ly, h, exl3.project_rows.PROJECT_ROWS_MAX);
                fused_late += core.pipelines - p_b2;
                break :blk res;
            };
            const q_stk_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(in_stk[0], .float32)));
            defer gpa.free(q_stk_vals);
            const kv_stk_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(in_stk[1], .float32)));
            defer gpa.free(kv_stk_vals);

            const saved_attn_stk = lp.core[0].attn_in_stack;
            lp.core[0].attn_in_stack = null;
            const in_unstk = blk: {
                defer lp.core[0].attn_in_stack = saved_attn_stk;
                core.sealed = true;
                defer core.sealed = false;
                const p_b2u = core.pipelines;
                const res = try dsv41_mla.attnQuery(&sc, actx, ly, h, exl3.project_rows.PROJECT_ROWS_MAX);
                fused_late += core.pipelines - p_b2u;
                break :blk res;
            };
            const q_unstk_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(in_unstk[0], .float32)));
            defer gpa.free(q_unstk_vals);
            const kv_unstk_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(in_unstk[1], .float32)));
            defer gpa.free(kv_unstk_vals);
            try testing.expectEqualSlices(f32, q_stk_vals, q_unstk_vals);
            try testing.expectEqualSlices(f32, kv_stk_vals, kv_unstk_vals);

            const ref_q_raw = try dsv41_weights.linLora(&sc, &ly.wq_a, h, lp.core[0].q);
            const ref_q = try sc.rms(ref_q_raw, ly.q_norm, m.cfg.eps);
            const ref_q_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(ref_q, .float32)));
            defer gpa.free(ref_q_vals);
            try testing.expect(maxAbsDiff(q_stk_vals, ref_q_vals) <= 2e-2);

            const q_dim: usize = dsv41_scope.dim(in_stk[0], 1);
            const kv_dim: usize = dsv41_scope.dim(in_stk[1], 1);
            if (L == 1) {
                solo_q = try gpa.dupe(f32, q_stk_vals);
                solo_kv = try gpa.dupe(f32, kv_stk_vals);
            } else {
                try testing.expectEqualSlices(f32, solo_q.?, q_stk_vals[0..q_dim]);
                try testing.expectEqualSlices(f32, solo_kv.?, kv_stk_vals[0..kv_dim]);
            }

            // 3. Opt #4a: wo_a loraAddRowMajor vs reshape(transpose(loraAddInto, {1,0,2}), {L, -1}) (BIT-EXACT).
            const obg_buf = try gpa.alloc(f32, og * L * gin);
            defer gpa.free(obg_buf);
            // Fill row-major per-group so row 0 of L=4 has identical input bytes to L=1!
            for (0..og) |g_i| {
                for (0..L) |r_i| {
                    fillDet(obg_buf[(g_i * L + r_i) * gin .. (g_i * L + r_i + 1) * gin], 0x9200 + g_i * 31 + r_i, 1.0);
                }
            }
            const obg = try sc.astype(try sc.floats(obg_buf, &.{ @intCast(og), @intCast(L), @intCast(gin) }), m.act);
            const poa = lp.core[0].oa.?;
            var lp_oa = poa;
            lp_oa.out_dtype = m.act;
            const oa_base = blk: {
                core.sealed = true;
                defer core.sealed = false;
                const p_b3a = core.pipelines;
                const res = if (poa.round == .trainer)
                    try ly.wo_a.stq.?.applyGroupedF32Out(&sc, obg)
                else
                    try ly.wo_a.stq.?.applyGrouped(&sc, obg);
                fused_late += core.pipelines - p_b3a;
                break :blk res;
            };
            const rm_got = blk: {
                core.sealed = true;
                defer core.sealed = false;
                const p_b3 = core.pipelines;
                const res = try sc.keep(try loop_ops.loraAddRowMajor(sc.s, oa_base, obg, lp_oa));
                fused_late += core.pipelines - p_b3;
                break :blk res;
            };
            const oa_ref = try sc.keep(try loop_ops.loraAdd(sc.s, oa_base, obg, lp_oa));
            const rm_ref = try sc.reshape(try sc.transpose(oa_ref, &.{ 1, 0, 2 }), &.{ @intCast(L), -1 });
            const rm_got_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(rm_got, .float32)));
            defer gpa.free(rm_got_vals);
            const rm_ref_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(rm_ref, .float32)));
            defer gpa.free(rm_ref_vals);
            try testing.expectEqualSlices(f32, rm_ref_vals, rm_got_vals);

            const rm_cols = dsv41_scope.dim(rm_got, 1);
            if (L == 1) {
                solo_rm = try gpa.dupe(f32, rm_got_vals);
            } else {
                try testing.expectEqualSlices(f32, solo_rm.?, rm_got_vals[0..rm_cols]);
            }

            // 4. Opt #4b: wo_b loraAddExpand vs linLora(wo_b) + exact FMA hcExpand (BIT-EXACT).
            const x_buf = try gpa.alloc(f32, L * hc * dim_h);
            defer gpa.free(x_buf);
            const post_buf = try gpa.alloc(f32, L * hc);
            defer gpa.free(post_buf);
            const comb_buf = try gpa.alloc(f32, L * hc * hc);
            defer gpa.free(comb_buf);
            for (0..L) |r_i| {
                fillDet(x_buf[r_i * hc * dim_h .. (r_i + 1) * hc * dim_h], 0x9300 + r_i, 1.5);
                fillDet(post_buf[r_i * hc .. (r_i + 1) * hc], 0x9400 + r_i, 1.2);
                fillDet(comb_buf[r_i * hc * hc .. (r_i + 1) * hc * hc], 0x9500 + r_i, 0.7);
            }
            const ex_x = try sc.astype(try sc.floats(x_buf, &.{ @intCast(L), @intCast(hc), @intCast(dim_h) }), m.act);
            const ex_post = try sc.floats(post_buf, &.{ @intCast(L), @intCast(hc) });
            const ex_comb = try sc.floats(comb_buf, &.{ @intCast(L), @intCast(hc), @intCast(hc) });

            const po = lp.core[0].o.?;
            var lp_o = po;
            lp_o.out_dtype = m.act;
            const exp_got = blk: {
                core.sealed = true;
                defer core.sealed = false;
                const p_b4 = core.pipelines;
                const wob_base = if (po.round == .trainer) try ly.wo_b.applyF32Out(&sc, rm_got) else try ly.wo_b.apply(&sc, rm_got);
                const res = try sc.keep(try loop_ops.loraAddExpand(sc.s, wob_base, rm_got, lp_o, .{ .x = ex_x, .post = ex_post, .comb = ex_comb }));
                fused_late += core.pipelines - p_b4;
                break :blk res;
            };
            const exp_got_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(exp_got, .float32)));
            defer gpa.free(exp_got_vals);

            const wob_y = try dsv41_weights.linLora(&sc, &ly.wo_b, rm_got, po);
            const wob_y_f = try gpa.dupe(f32, try evalSlice(try sc.astype(wob_y, .float32)));
            defer gpa.free(wob_y_f);
            const ex_x_f = try gpa.dupe(f32, try evalSlice(try sc.astype(ex_x, .float32)));
            defer gpa.free(ex_x_f);
            const want_exp = try gpa.alloc(f32, L * hc * dim_h);
            defer gpa.free(want_exp);
            for (0..L) |r_i| {
                for (0..hc) |i| {
                    for (0..dim_h) |d_i| {
                        var acc: f32 = 0;
                        for (0..hc) |j| acc = @mulAdd(f32, comb_buf[(r_i * hc + j) * hc + i], ex_x_f[(r_i * hc + j) * dim_h + d_i], acc);
                        want_exp[(r_i * hc + i) * dim_h + d_i] = @mulAdd(f32, post_buf[r_i * hc + i], wob_y_f[r_i * dim_h + d_i], acc);
                    }
                }
            }
            const want_exp_q = try sc.astype(try sc.floats(want_exp, &.{ @intCast(L), @intCast(hc), @intCast(dim_h) }), m.act);
            const want_exp_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(want_exp_q, .float32)));
            defer gpa.free(want_exp_vals);
            try testing.expectEqualSlices(f32, want_exp_vals, exp_got_vals);

            if (L == 1) {
                solo_exp = try gpa.dupe(f32, exp_got_vals);
            } else {
                try testing.expectEqualSlices(f32, solo_exp.?, exp_got_vals[0 .. hc * dim_h]);
            }

            // 5. Lever D: fused qProjRopeLora vs unfused linLora(wq_b) + ropeTailInPlace (0-ULP BIT-EXACT, 0 late PSOs).
            const pos_h = try gpa.alloc(i32, L);
            defer gpa.free(pos_h);
            for (pos_h, 0..) |*p, idx_p| p.* = @intCast(idx_p * 5 + 3);
            const pos_t = try sc.ints(pos_h, &.{@intCast(L)});
            const rope_f = actx.ropeFor(li).freqs;

            const qr_got = blk_qr: {
                core.sealed = true;
                defer core.sealed = false;
                const p_b5 = core.pipelines;
                const res = (try dsv41_mla.qProjRopeLora(&sc, ly, in_stk[0], rope_f, pos_t, m.cfg.head_dim, m.cfg.rope_dim)).?;
                fused_late += core.pipelines - p_b5;
                break :blk_qr res;
            };
            const qr_got_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(qr_got, .float32)));
            defer gpa.free(qr_got_vals);

            const qr_ref = try dsv41_weights.linLora(&sc, &ly.wq_b, in_stk[0], lp.core[0].qb);
            try testing.expect(try dsv41_kernels.ropeTailInPlace(&sc, qr_ref, rope_f, pos_t, L, m.cfg.heads, m.cfg.head_dim, m.cfg.rope_dim));
            const qr_ref_vals = try gpa.dupe(f32, try evalSlice(try sc.astype(qr_ref, .float32)));
            defer gpa.free(qr_ref_vals);
            try testing.expectEqualSlices(f32, qr_ref_vals, qr_got_vals);

            const q_flat_cols = m.cfg.heads * m.cfg.head_dim;
            if (L == 1) {
                solo_qrope = try gpa.dupe(f32, qr_got_vals);
            } else {
                try testing.expectEqualSlices(f32, solo_qrope.?, qr_got_vals[0..q_flat_cols]);
            }
        }

        // Lever A extended decode-width parity (L=8, 16; NAX and true off-NAX via device.forceMatrix(false), both default & .rows armed) + estimateSharedGuBytes billing sanity.
        for ([_]usize{ 8, 16 }) |L_ext| {
            for ([_]bool{ false, true }) |arm_rows| {
                const armed = if (arm_rows) m.arm(.rows) else null;
                defer if (armed) |ar| ar.end();
                var sc_ext: dsv41_scope.Scope = .{ .a = gpa, .s = m.s, .rows = m.rows };
                defer sc_ext.deinit();
                const h_ext_buf = try gpa.alloc(f32, L_ext * dim_h);
                defer gpa.free(h_ext_buf);
                fillDet(h_ext_buf, 0x9700 + L_ext + @as(u64, @backingInt(rc.round)), 1.2);
                const h_ext = try sc_ext.astype(try sc_ext.floats(h_ext_buf, &.{ @intCast(L_ext), @intCast(dim_h) }), m.act);
                const sl_ext: dsv41_weights.SharedLayer = .{
                    .ly = ly,
                    .li = li,
                    .act = m.act,
                    .fused = m.fused,
                    .swiglu_limit = m.cfg.swiglu_limit,
                };
                for ([_]?bool{ null, false }) |mat_ov| {
                    const ds = exl3.device.forceMatrix(mat_ov);
                    defer ds.end();
                    const got_ext = try dsv41_weights.sharedExpert(&sc_ext, sl_ext, h_ext);
                    const got_ext_v = try gpa.dupe(f32, try evalSlice(try sc_ext.astype(got_ext, .float32)));
                    defer gpa.free(got_ext_v);
                    const saved_gu = ly.shared_gu;
                    ly.shared_gu = null;
                    defer ly.shared_gu = saved_gu;
                    const ref_ext = try dsv41_weights.sharedExpert(&sc_ext, sl_ext, h_ext);
                    const ref_ext_v = try gpa.dupe(f32, try evalSlice(try sc_ext.astype(ref_ext, .float32)));
                    defer gpa.free(ref_ext_v);
                    try testing.expectEqualSlices(f32, ref_ext_v, got_ext_v);
                }
            }
        }
        try testing.expect(dsv41_loop.estimateSharedGuBytes(m.cfg.dim, m.cfg.moe_inter, m.cfg.layers, m.cfg.trunk_dec != null, lp.meta) > 0);
        try testing.expectEqual(@as(u64, 0), dsv41_loop.estimateSharedGuBytes(m.cfg.dim, m.cfg.moe_inter, m.cfg.layers, false, lp.meta));

        // Zero late pipelines compiled across all fused #2/#3/#4a/#4b + Lever A + Lever D calls!
        try testing.expectEqual(@as(u64, 0), fused_late);
    }
}

test "dsv41 loop wire: resident adapted MoE folds expand 0-ULP bit-exact, avoids CB submit, and seals with 0 late PSOs (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);

    const dcfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const export_path = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_moe_expand", &dcfg, .{
        .core = .{ 6, 7 },
        .coda_layers = &.{7},
        .passes = 3,
        .lora_rank = 4,
        .round = .trainer,
        .seed = 0xB410,
    });
    defer gpa.free(export_path);

    var served = try TinyServed.open(gpa, .{ .enabled = true, .dir = export_path, .depth = 3 }, false);
    defer served.deinit();
    const m = served.model();
    const lp = m.loop.?;

    try loop_ops.warmLoopPipelines(dsv41_model.stateStream(m), m.act);
    try dsv41_warm.warmKernelsFor(m, .all);

    const li: usize = lp.meta.core_start;
    const ly = &m.layers[li];
    const saved_lora = ly.lora;
    ly.lora = &lp.core[0];
    defer ly.lora = saved_lora;

    const mctx = m.moeCtx();
    try testing.expect(dsv41_weights.sharedLora(ly));
    try testing.expect(dsv41_moe.residentLayer(mctx, li));

    const dim_h: usize = m.cfg.dim;
    const hc: usize = m.cfg.hc_mult;
    var sh_res: dsv41_weights.Shared = .{
        .topk = &.{},
        .topk_ratio = &.{},
        .cand = &.{},
        .urows = &.{},
        .uids = &.{},
        .usrc = &.{},
        .uclen = &.{},
    };
    var sh_spec = sh_res;
    sh_spec.spec_on = true;

    const was_sealed = core.sealed;
    defer core.sealed = was_sealed;

    var late_psos: u64 = 0;
    for ([_]usize{ 1, 2, 4 }) |L| {
        var sc: dsv41_scope.Scope = .{ .a = gpa, .s = m.s, .rows = m.rows };
        defer sc.deinit();

        const h_buf = try gpa.alloc(f32, L * dim_h);
        defer gpa.free(h_buf);
        const x_buf = try gpa.alloc(f32, L * hc * dim_h);
        defer gpa.free(x_buf);
        const post_buf = try gpa.alloc(f32, L * hc);
        defer gpa.free(post_buf);
        const comb_buf = try gpa.alloc(f32, L * hc * hc);
        defer gpa.free(comb_buf);
        fillDet(h_buf, 0xB500 + L, 1.2);
        fillDet(x_buf, 0xB600 + L, 1.5);
        fillDet(post_buf, 0xB700 + L, 1.1);
        fillDet(comb_buf, 0xB800 + L, 0.7);

        const h = try sc.astype(try sc.floats(h_buf, &.{ @intCast(L), @intCast(dim_h) }), m.act);
        const x1 = try sc.astype(try sc.floats(x_buf, &.{ @intCast(L), @intCast(hc), @intCast(dim_h) }), m.act);
        const post = try sc.floats(post_buf, &.{ @intCast(L), @intCast(hc) });
        const comb = try sc.floats(comb_buf, &.{ @intCast(L), @intCast(hc), @intCast(hc) });

        // 1. foldsExpand is true on resident adapted layers (!spec_on) on TF32 expand and true under spec_on.
        const expect_fold = dsv41_kernels.hcExpandProbed() and !dsv41_kernels.hcExpandIsFp32();
        try testing.expectEqual(expect_fold, dsv41_moe.foldsExpand(mctx, &sh_res, li, x1));
        try testing.expectEqual(dsv41_kernels.hcExpandProbed(), dsv41_moe.foldsExpand(mctx, &sh_spec, li, x1));

        // Route picks on GPU via the real router.
        var mix: dsv41_weights.HcMix = .{
            .z = post,
            .sp = .{ .pre = post, .post = post, .comb = comb },
        };
        const r = try dsv41_moe.router(&sc, mctx, li, h, dsv41_scope.none, .{}, &mix, false);

        // 2. Folded expand path under core.sealed: 0 extra CB submits, 0 late PSOs.
        const expand: ?dsv41_weights.Expand = if (expect_fold) .{ .x = x1, .post = post, .comb = comb } else null;
        const y_folded = blk: {
            core.sealed = true;
            defer core.sealed = false;
            const p0 = core.pipelines;
            const submits0 = dsv41_weights.shared().async_evals;
            const out = try dsv41_moe.moe(&sc, mctx, li, h, &sh_res, r, &.{ post, comb }, expand);
            try testing.expectEqual(submits0, dsv41_weights.shared().async_evals);
            late_psos += core.pipelines - p0;
            break :blk out;
        };
        const got = try gpa.dupe(f32, try evalSlice(try sc.astype(y_folded, .float32)));
        defer gpa.free(got);

        // 3. Unfused reference: moe(..., null) + hcExpand -> must be 0-ULP bit-exact.
        const y_sum = try dsv41_moe.moe(&sc, mctx, li, h, &sh_res, r, &.{ post, comb }, null);
        const y_ref = if (expect_fold) try dsv41_weights.hcExpand(&sc, m.fused, x1, y_sum, post, comb) else y_sum;
        const want = try gpa.dupe(f32, try evalSlice(try sc.astype(y_ref, .float32)));
        defer gpa.free(want);
        try testing.expectEqualSlices(f32, want, got);
    }

    // 4. End-to-end sealed decode across L=1..4 exercises folded expand on adapted layers with 0 late PSOs.
    dsv41_model.resetState(m);
    const folded_before = dsv41_moe.shared().expands_folded;
    core.sealed = true;
    const p_e2e = core.pipelines;
    const toks = [_]u32{ 5, 11, 23, 47 };
    for ([_]usize{ 1, 2, 4 }) |L| {
        const logits = try dsv41_model.extend(m, toks[0..L], .last);
        defer _ = mlx.mlx_array_free(logits);
        _ = try evalSlice(logits);
    }
    late_psos += core.pipelines - p_e2e;
    core.sealed = false;

    try testing.expectEqual(@as(u64, 0), late_psos);
    if (dsv41_kernels.hcExpandProbed() and !dsv41_kernels.hcExpandIsFp32()) {
        try testing.expect(dsv41_moe.shared().expands_folded > folded_before);
    }
}

test "dsv41 loop wire: shared-folded LoRA rides resident adapted layers (shared_rides++), matches unfused sharedExpert, and seals with 0 late PSOs (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);

    const dcfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    exl3.rate_groups.prepared_force = true;
    defer exl3.rate_groups.prepared_force = null;

    for ([_]dsv41_loop.Round{ .trainer, .sushi }) |round| {
        const sub = if (round == .trainer) "loop_shfold_tr" else "loop_shfold_su";
        const export_path = try writeSyntheticLoopExport(gpa, io, tmp.dir, sub, &dcfg, .{
            .core = .{ 6, 7 },
            .coda_layers = &.{7},
            .passes = 3,
            .lora_rank = 4,
            .round = round,
            .seed = if (round == .trainer) 0xD410 else 0xD420,
        });
        defer gpa.free(export_path);

        var served = try TinyServed.open(gpa, .{ .enabled = true, .dir = export_path, .depth = 3 }, false);
        defer served.deinit();
        const m = served.model();
        const lp = m.loop.?;

        try loop_ops.warmLoopPipelines(dsv41_model.stateStream(m), m.act);
        try dsv41_warm.warmKernelsFor(m, .all);
        if (dsv41_state.stqExpertsOf(&served.xfm)) |st| try @import("dsv41_stream.zig").StqStream.fromOpaque(st).warmDecodeFallback(m);

        const li: usize = lp.meta.core_start;
        const ly = &m.layers[li];
        const saved_lora = ly.lora;
        ly.lora = &lp.core[0];
        defer ly.lora = saved_lora;

        const mctx = m.moeCtx();
        try testing.expect(dsv41_weights.sharedLora(ly));
        try testing.expect(dsv41_moe.residentLayer(mctx, li));

        const dim_h: usize = m.cfg.dim;
        const hc: usize = m.cfg.hc_mult;
        var sh_res: dsv41_weights.Shared = .{
            .topk = &.{},
            .topk_ratio = &.{},
            .cand = &.{},
            .urows = &.{},
            .uids = &.{},
            .usrc = &.{},
            .uclen = &.{},
        };
        const expect_fold = dsv41_kernels.hcExpandProbed() and !dsv41_kernels.hcExpandIsFp32();
        const was_sealed = core.sealed;
        defer core.sealed = was_sealed;

        var late_psos: u64 = 0;
        const rides_before = dsv41_moe.shared().shared_rides;
        for ([_]usize{ 1, 2, 4 }) |L| {
            var sc: dsv41_scope.Scope = .{ .a = gpa, .s = m.s, .rows = m.rows };
            defer sc.deinit();

            const h_buf = try gpa.alloc(f32, L * dim_h);
            defer gpa.free(h_buf);
            const x_buf = try gpa.alloc(f32, L * hc * dim_h);
            defer gpa.free(x_buf);
            const post_buf = try gpa.alloc(f32, L * hc);
            defer gpa.free(post_buf);
            const comb_buf = try gpa.alloc(f32, L * hc * hc);
            defer gpa.free(comb_buf);
            fillDet(h_buf, 0xD500 + L, 1.2);
            fillDet(x_buf, 0xD600 + L, 1.5);
            fillDet(post_buf, 0xD700 + L, 1.1);
            fillDet(comb_buf, 0xD800 + L, 0.7);

            const h = try sc.astype(try sc.floats(h_buf, &.{ @intCast(L), @intCast(dim_h) }), m.act);
            const x1 = try sc.astype(try sc.floats(x_buf, &.{ @intCast(L), @intCast(hc), @intCast(dim_h) }), m.act);
            const post = try sc.floats(post_buf, &.{ @intCast(L), @intCast(hc) });
            const comb = try sc.floats(comb_buf, &.{ @intCast(L), @intCast(hc), @intCast(hc) });
            var mix: dsv41_weights.HcMix = .{
                .z = post,
                .sp = .{ .pre = post, .post = post, .comb = comb },
            };
            const r = try dsv41_moe.router(&sc, mctx, li, h, dsv41_scope.none, .{}, &mix, false);
            const expand: ?dsv41_weights.Expand = if (expect_fold) .{ .x = x1, .post = post, .comb = comb } else null;

            // 1. Shared-folded LoRA path under core.sealed -> increments shared_rides and compiles 0 late PSOs.
            const r0 = dsv41_moe.shared().shared_rides;
            const y_folded = blk: {
                core.sealed = true;
                defer core.sealed = false;
                const p0 = core.pipelines;
                const out = try dsv41_moe.moe(&sc, mctx, li, h, &sh_res, r, &.{ post, comb }, expand);
                late_psos += core.pipelines - p0;
                break :blk out;
            };
            try testing.expectEqual(r0 + 1, dsv41_moe.shared().shared_rides);
            const got_folded = try gpa.dupe(f32, try evalSlice(try sc.astype(y_folded, .float32)));
            defer gpa.free(got_folded);

            // 2. Non-expand shared-folded LoRA + hcExpand matches expand-folded 0-ULP bit-exact and compiles 0 late PSOs.
            const y_sum_folded = blk: {
                core.sealed = true;
                defer core.sealed = false;
                const p0 = core.pipelines;
                const out = try dsv41_moe.moe(&sc, mctx, li, h, &sh_res, r, &.{ post, comb }, null);
                late_psos += core.pipelines - p0;
                break :blk out;
            };
            const y_sum_exp = if (expect_fold) try dsv41_weights.hcExpand(&sc, m.fused, x1, y_sum_folded, post, comb) else y_sum_folded;
            const got_sum_exp = try gpa.dupe(f32, try evalSlice(try sc.astype(y_sum_exp, .float32)));
            defer gpa.free(got_sum_exp);
            try testing.expectEqualSlices(f32, got_sum_exp, got_folded);

            // 3. Unfused sharedExpert + moeDecodeClampedWith reference (via stqRoutedNoLora) matches within tight tolerance.
            const stq_stream = @import("dsv41_stream.zig").StqStream.fromOpaque(dsv41_state.stqExpertsOf(&served.xfm).?);
            const rb = &stq_stream.engine.layers[li].grouped.?.cache_ragged;
            const map = stq_stream.engine.layers[li].resident_map;
            const local = try sc.take(map, try sc.astype(r.idx, .int32), 0);
            const ref_raw = try dsv41_moe.stqRoutedNoLora(
                &sc,
                m.cfg.expert_dec.?,
                @intFromFloat(m.cfg.swiglu_limit),
                rb,
                h,
                local,
                r.wts,
                .{ .layer = mctx.sharedLayer(li, expand) },
            );
            const want = try gpa.dupe(f32, try evalSlice(try sc.astype(ref_raw, .float32)));
            defer gpa.free(want);
            var max_ref: f32 = 0;
            for (want) |v| max_ref = @max(max_ref, @abs(v));
            try testing.expect(maxAbsDiff(want, got_folded) <= @max(@as(f32, 3e-2), max_ref * 1e-2));
        }
        try testing.expect(dsv41_moe.shared().shared_rides >= rides_before + 6);
        try testing.expectEqual(@as(u64, 0), late_psos);
    }
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "dsv41 loop wire: calibrated LDLQ fold-loop produces verified folded_trunk.safetensors, runs with 0 live LoRA dispatches, matches live-LoRA logits within LDLQ tolerance, and isolates SUSHI_LOOP_LIVE=1 / hash mismatch fallback / prefix-cache & plan envelopes (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const loop_fold = @import("sushi_bento").dsv41_loop_fold;

    // Ensure clean env before and after test.
    _ = unsetenv("SUSHI_LOOP_LIVE");
    defer _ = unsetenv("SUSHI_LOOP_LIVE");

    const dcfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const exp_path = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_fold_e2e", &dcfg, .{
        .core = .{ 6, 7 },
        .coda_layers = &.{7},
        .passes = 3,
        .lora_rank = 4,
        .lora_alpha = 2.0,
        .round = .trainer,
        .seed = 0xF01D,
    });
    defer gpa.free(exp_path);

    const prompt = [_]u32{ 3, 11, 19, 27, 35, 43, 51, 59, 67, 75, 83, 91 };
    const next_tok = [_]u32{17};

    // 1. Live LoRA baseline (no folded_trunk.safetensors yet).
    var live_digest: u64 = 0;
    var live_env_key: [32]u8 = undefined;
    var live_prefix_key: []u8 = undefined;
    var live_logits: []f32 = undefined;
    {
        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_path, .depth = 3 }, false);
        defer srv.deinit();
        const m = srv.model();
        const lp = m.loop.?;
        try testing.expect(!lp.folded_active);
        live_digest = lp.digest;
        const mk = @import("../pipeline_manifest.zig").Key{ .build = @splat('a'), .scope = @splat('b') };
        live_env_key = dsv41_plan.envelopeKeyFor(mk, m, null, 128, 32, 1, false, false, 0, false);
        live_prefix_key = (try dsv41_prefix.diskLayoutKey(gpa, &srv.config, dir, &srv.xfm)).?;

        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        const lg_p = try dsv41_model.extend(m, &prompt, .last);
        _ = mlx.mlx_array_free(lg_p);
        const lg_s = try dsv41_model.extend(m, &next_tok, .last);
        defer _ = mlx.mlx_array_free(lg_s);
        live_logits = try gpa.dupe(f32, try evalSlice(lg_s));
    }
    defer gpa.free(live_prefix_key);
    defer gpa.free(live_logits);

    // 2. Run real calibrated LDLQ fold-loop encoder (captures real looped-pass q >= 1 core + coda Grams,
    //    dequantizes STQ base trunk, merges scale * (A @ B), LDLQ-quantizes at rate.n = 80 = 5.0 bpw).
    const calib_w0 = [_]u32{ 3, 11, 19, 27, 35, 43, 51, 59, 67, 75, 83, 91, 17, 29, 41, 53 };
    const calib_w1 = [_]u32{ 5, 13, 21, 31, 39, 47, 55, 63, 71, 79, 87, 95, 23, 37, 49, 61 };
    const calib_wins = [_][]const u32{ &calib_w0, &calib_w1 };
    const summary = try loop_fold.run(gpa, io, .{
        .pack_dir = dir,
        .loop_dir = exp_path,
        .calib_windows = &calib_wins,
        .rate = .{ .n = 80 },
        .min_rows = 8,
        .expert_cache_bytes = 64 << 20,
    }, null);
    try testing.expectEqual(@as(usize, 1), summary.core_layers);
    try testing.expectEqual(@as(usize, 1), summary.coda_layers);
    try testing.expectEqual(@as(usize, 16), summary.matrices_quantized);
    try testing.expectEqual(@as(usize, 0), summary.identity_grams);
    try testing.expect(summary.calib_rows > 0);
    try testing.expectEqual(@as(u32, 80), summary.rate_n);
    try testing.expect(summary.out_bytes > 0);

    // 3. Open served model on the folded loop export: verify folded trunk binds, 0 live LoRAs uploaded,
    //    prefix-cache & plan-envelope keys are isolated, stock fused chains run, and logits match within LDLQ tolerance.
    {
        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_path, .depth = 3 }, false);
        defer srv.deinit();
        const m = srv.model();
        const lp = m.loop.?;
        try testing.expect(lp.folded_active);
        try testing.expectEqual(@as(u32, 80), lp.folded_rate_n);
        try testing.expect(lp.folded_digest != 0);
        try testing.expect(lp.digest != live_digest);
        try testing.expectEqual(@as(u32, 80), srv.config.loop.folded_rate_n);

        // Zero live LoRAs uploaded and zero shared_gu built on folded layers!
        for (lp.core) |ll| {
            try testing.expect(!ll.attnIn() and !ll.out() and !ll.shared() and ll.qb == null);
        }
        for (lp.coda) |ll| {
            try testing.expect(!ll.attnIn() and !ll.out() and !ll.shared() and ll.qb == null);
        }
        try testing.expect(m.layers[6].shared_gu == null);
        try testing.expect(m.layers[7].shared_gu == null);

        // Prefix-cache key and sealed plan envelope key strictly isolated from live LoRA!
        const mk = @import("../pipeline_manifest.zig").Key{ .build = @splat('a'), .scope = @splat('b') };
        const fold_env_key = dsv41_plan.envelopeKeyFor(mk, m, null, 128, 32, 1, false, false, 0, false);
        try testing.expect(!std.mem.eql(u8, &live_env_key, &fold_env_key));
        const fold_prefix_key = (try dsv41_prefix.diskLayoutKey(gpa, &srv.config, dir, &srv.xfm)).?;
        defer gpa.free(fold_prefix_key);
        try testing.expect(!std.mem.eql(u8, live_prefix_key, fold_prefix_key));

        // Billing helper accounts for folded_trunk.safetensors bytes cleanly & matches pre-load probeLoop scopeKey!
        const billed = try dsv41_loop.estimateResidentBytesForLoad(gpa, io, exp_path, dir, lp.meta, dsv41_lora.Geometry.of(&m.cfg), true);
        try testing.expectEqual(@as(u32, 80), billed.folded_rate_n);
        try testing.expectEqual(lp.resident_bytes, billed.resident_bytes);

        // Pre-load `probeLoop` stamps `folded_rate_n = 80` so `beginPipelinesAsync` and post-load `warmLoad` compute identical `scopeKey`s.
        var pre_cfg = srv.config;
        pre_cfg.loop = .{ .spec = .{ .enabled = true, .dir = exp_path, .depth = 3, .cd_omega_given = true } };
        @import("dsv41_flags.zig").probeLoop(io, &pre_cfg, dir, true);
        try testing.expectEqual(@as(u32, 80), pre_cfg.loop.folded_rate_n);
        try testing.expectEqual(lp.resident_bytes, pre_cfg.loop.resident_bytes);
        const pre_sk = dsv41_pipelines.scopeKey(&pre_cfg);
        const post_sk = dsv41_pipelines.scopeKey(&srv.config);
        try testing.expectEqualSlices(u8, &pre_sk, &post_sk);

        // Pass-swap binds folded weights with ly.lora == null & stock sharedBank != null on q >= 1 / coda,
        // and restores stock weights cleanly on q == 0 / restoreLoopStock.
        dsv41_model.bindCorePass(m, lp, 0);
        try testing.expect(!m.layers[6].folded_active and m.layers[6].lora == null);
        dsv41_model.bindCorePass(m, lp, 1);
        try testing.expect(m.layers[6].folded_active and m.layers[6].lora == null);
        try testing.expect(dsv41_weights.sharedBank(&m.layers[6]) != null);
        dsv41_model.bindCodaPass(m, lp);
        try testing.expect(m.layers[7].folded_active and m.layers[7].lora == null);
        try testing.expect(dsv41_weights.sharedBank(&m.layers[7]) != null);
        dsv41_model.restoreLoopStock(m, lp);
        try testing.expect(!m.layers[6].folded_active and !m.layers[7].folded_active);

        // Forward logits with folded trunk match live-LoRA logits within expected LDLQ quantization tolerance.
        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        const lg_p = try dsv41_model.extend(m, &prompt, .last);
        _ = mlx.mlx_array_free(lg_p);
        const lg_s = try dsv41_model.extend(m, &next_tok, .last);
        defer _ = mlx.mlx_array_free(lg_s);
        const fold_logits = try gpa.dupe(f32, try evalSlice(lg_s));
        defer gpa.free(fold_logits);

        var max_ref: f32 = 0;
        var sum_sq_err: f64 = 0;
        var sum_sq_ref: f64 = 0;
        for (live_logits, fold_logits) |r, g| {
            try testing.expect(std.math.isFinite(g));
            max_ref = @max(max_ref, @abs(r));
            const diff = @as(f64, g) - @as(f64, r);
            sum_sq_err += diff * diff;
            sum_sq_ref += @as(f64, r) * @as(f64, r);
        }
        const rel_rms = @sqrt(sum_sq_err / @max(sum_sq_ref, 1e-12));
        try testing.expect(rel_rms < 0.08);
    }

    // 4. SUSHI_LOOP_LIVE=1 bypasses folded_trunk.safetensors and reproduces live-LoRA logits 0-ULP bit-exact.
    {
        try testing.expectEqual(@as(c_int, 0), setenv("SUSHI_LOOP_LIVE", "1", 1));
        defer _ = unsetenv("SUSHI_LOOP_LIVE");

        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_path, .depth = 3 }, false);
        defer srv.deinit();
        const m = srv.model();
        const lp = m.loop.?;
        try testing.expect(!lp.folded_active);
        try testing.expectEqual(live_digest, lp.digest);

        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        const lg_p = try dsv41_model.extend(m, &prompt, .last);
        _ = mlx.mlx_array_free(lg_p);
        const lg_s = try dsv41_model.extend(m, &next_tok, .last);
        defer _ = mlx.mlx_array_free(lg_s);
        try testing.expectEqualSlices(f32, live_logits, try evalSlice(lg_s));
    }

    // 5. Corrupting folded_trunk.safetensors metadata hash falls back cleanly to live LoRA without crashing.
    {
        const ft_path = try std.fs.path.join(gpa, &.{ exp_path, dsv41_loop.folded_filename });
        defer gpa.free(ft_path);
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, ft_path, gpa, .limited(64 << 20));
        defer gpa.free(raw);
        const needle = "\"base_trunk_sha256\":\"";
        const idx = std.mem.indexOf(u8, raw, needle) orelse return error.TestUnexpectedResult;
        const pos = idx + needle.len;
        raw[pos] = if (raw[pos] == '0') '1' else '0';
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = ft_path, .data = raw });

        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_path, .depth = 3 }, false);
        defer srv.deinit();
        const m = srv.model();
        const lp = m.loop.?;
        try testing.expect(!lp.folded_active);
        try testing.expectEqual(live_digest, lp.digest);

        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        const lg_p = try dsv41_model.extend(m, &prompt, .last);
        _ = mlx.mlx_array_free(lg_p);
        const lg_s = try dsv41_model.extend(m, &next_tok, .last);
        defer _ = mlx.mlx_array_free(lg_s);
        try testing.expectEqualSlices(f32, live_logits, try evalSlice(lg_s));
    }
}

test "dsv41 loop wire: calibrated LDLQ folded_trunk seals D97 plans with 0 late Metal pipelines and 0 PlanEscape (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const loop_fold = @import("sushi_bento").dsv41_loop_fold;

    _ = unsetenv("SUSHI_LOOP_LIVE");
    defer _ = unsetenv("SUSHI_LOOP_LIVE");

    var tiny_cfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const exp_dir = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_fold_plan", &tiny_cfg, .{});
    defer gpa.free(exp_dir);

    const calib_w = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61 };
    const calib_wins = [_][]const u32{&calib_w};
    _ = try loop_fold.run(gpa, io, .{
        .pack_dir = dir,
        .loop_dir = exp_dir,
        .calib_windows = &calib_wins,
        .rate = .{ .n = 80 },
        .min_rows = 8,
        .expert_cache_bytes = 64 << 20,
    }, null);

    var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 2, .cd_omega = 0.35 }, true);
    defer srv.deinit();
    const m = srv.model();
    try testing.expect(m.loop.?.folded_active);
    try testing.expectEqual(@as(u32, 80), m.loop.?.folded_rate_n);
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 128);

    // 1. Two-fill plan verification across decode, verify, joined, and wide chunks with folded trunk active.
    {
        var p1 = try dsv41_plan.recordChecked(m, gpa, .{ .phase = .forward, .rows = 1, .n = @min(reach - 1, m.cfg.window), .want = .last, .route_spec = m.route_spec }, reach);
        defer p1.deinit();
        var pv = try dsv41_plan.recordChecked(m, gpa, .{ .phase = .forward, .rows = 3, .n = 1, .want = .all, .verify = true, .lazy_head = m.lazy_head, .route_spec = m.route_spec }, reach);
        defer pv.deinit();
        const groups = [_]u32{ 1, 1 };
        const ns = [_]usize{ 0, 4 };
        var pj = try dsv41_plan.recordChecked(m, gpa, .{ .phase = .joined, .rows = 2, .groups = &groups, .ns = &ns, .lazy_head = true }, reach);
        defer pj.deinit();
        var pw = try dsv41_plan.recordChecked(m, gpa, .{ .phase = .wide, .rows = 24, .n = 0, .want = .last, .route_spec = false }, reach);
        defer pw.deinit();
    }

    // 2. Reference decode output before installing D97 sealed plans.
    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    const prompt = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69 };
    const step_ref = blk: {
        try dsv41_model.reserveNew(m, reach);
        const a_pre = m.arm(.prefill);
        const lg_p = try dsv41_model.extendVision(m, &prompt, .last, dsv41_weights.SPAN, null);
        a_pre.end();
        _ = mlx.mlx_array_free(lg_p);
        const a_step = m.arm(.step);
        defer a_step.end();
        const lg_s = try dsv41_model.extend(m, &.{7}, .last);
        defer _ = mlx.mlx_array_free(lg_s);
        break :blk try gpa.dupe(f32, try evalSlice(lg_s));
    };
    defer gpa.free(step_ref);
    dsv41_model.resetState(m);

    // 3. Record + build D97 arena + warm pipelines (both stock rate 64 & folded rate 80), then seal + refuse pool asks.
    const plans = try dsv41_plan.record(m, gpa, reach, 24, 0);
    m.plans = plans;
    try dsv41_plan.makeArena(m, plans);
    try loop_ops.warmLoopPipelines(dsv41_model.stateStream(m), m.act);
    try dsv41_warm.warmKernelsFor(m, .all);

    const pool_was = core.poolGate();
    const pipelines_sealed = core.pipelines;
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};

    try dsv41_model.reserveNew(m, reach);
    {
        const wide_lg = try dsv41_plan.wide(m, &prompt, .last, null);
        _ = mlx.mlx_array_free(wide_lg);
    }
    {
        const step_lg = try dsv41_plan.run(m, &.{7}, .last, null);
        defer _ = mlx.mlx_array_free(step_lg);
        try testing.expectEqualSlices(f32, step_ref, try evalSlice(step_lg));
    }
    {
        const ver_lg = try dsv41_plan.runVerify(m, &.{ 11, 13, 15 });
        defer _ = mlx.mlx_array_free(ver_lg);
        _ = try evalSlice(ver_lg);
        try dsv41_plan.runFinishVerify(m, 1);
    }
    // Zero late Metal pipelines and zero PlanEscape under sealed pool!
    try testing.expectEqual(pipelines_sealed, core.pipelines);
}

test "dsv41 loop early-exit: convergedRows unit invariants and threshold=0 vs threshold=1.01 bit-exact parity (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);

    // 1. Direct GPU unit checks for convergedRows (unanimity, zero-norm, NaN, threshold boundaries).
    {
        const s = mlx.engine.stream();
        const host = mlx.engine.enter(s);
        defer host.end();
        const wide = mlx.engine.widePhase();
        defer wide.end();

        const u_same = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
        const a_same = try mlx.newData(u_same[0..].ptr, &.{ 2, 2, 2 }, .float32);
        defer _ = mlx.mlx_array_free(a_same);
        try testing.expect(try dsv41_model.convergedRows(a_same, a_same, 0.9999, s));
        try testing.expect(!try dsv41_model.convergedRows(a_same, a_same, 1.01, s));
        try testing.expect(!try dsv41_model.convergedRows(a_same, a_same, 0.0, s));

        // Row 0 identical (cos=1), Row 1 orthogonal (cos=0): unanimous gate MUST return false.
        const u_mix = [_]f32{ 1.0, 2.0, 3.0, 4.0, 1.0, 0.0, 0.0, 0.0 };
        const v_mix = [_]f32{ 1.0, 2.0, 3.0, 4.0, 0.0, 1.0, 0.0, 0.0 };
        const am = try mlx.newData(u_mix[0..].ptr, &.{ 2, 2, 2 }, .float32);
        defer _ = mlx.mlx_array_free(am);
        const bm = try mlx.newData(v_mix[0..].ptr, &.{ 2, 2, 2 }, .float32);
        defer _ = mlx.mlx_array_free(bm);
        try testing.expect(!try dsv41_model.convergedRows(am, bm, 0.5, s));

        // Zero-norm and NaN rows MUST never trigger early exit.
        const z_row = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
        const az = try mlx.newData(z_row[0..].ptr, &.{ 1, 2, 2 }, .float32);
        defer _ = mlx.mlx_array_free(az);
        try testing.expect(!try dsv41_model.convergedRows(az, az, 0.01, s));

        const nan_row = [_]f32{ std.math.nan(f32), 1.0, 2.0, 3.0 };
        const an = try mlx.newData(nan_row[0..].ptr, &.{ 1, 2, 2 }, .float32);
        defer _ = mlx.mlx_array_free(an);
        try testing.expect(!try dsv41_model.convergedRows(an, an, 0.01, s));
    }

    // 2. End-to-end T=3 parity: threshold=0 (off) vs threshold=1.01 (runs gate, never triggers) -> bit-exact logits.
    var tiny_cfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const exp_dir = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_ee_parity", &tiny_cfg, .{});
    defer gpa.free(exp_dir);

    var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 3, .cd_omega = 0.25, .cd_ref = .first }, false);
    defer srv.deinit();
    const m = srv.model();
    m.serves_rows = true;

    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    const prompt = [_]u32{ 2, 6, 10, 14, 18, 22 };
    const steps = [_]u32{ 26, 30, 34 };

    const runSolo = struct {
        fn go(mdl: *dsv41_model.Model, alloc: std.mem.Allocator, pr: []const u32, st: []const u32, thr: f32) ![]f32 {
            dsv41_model.resetState(mdl);
            mdl.loop.?.early_exit_cos = thr;
            mdl.loop.?.resetEarlyExitStats();
            const ap = mdl.arm(.prefill);
            const lp_a = try dsv41_model.extend(mdl, pr, .last);
            ap.end();
            _ = mlx.mlx_array_free(lp_a);
            const as = mdl.arm(.step);
            defer as.end();
            var last: []f32 = &.{};
            for (st) |tok| {
                if (last.len > 0) alloc.free(last);
                const lg = try dsv41_model.extend(mdl, &.{tok}, .last);
                defer _ = mlx.mlx_array_free(lg);
                last = try alloc.dupe(f32, try evalSlice(lg));
            }
            return last;
        }
    }.go;

    const ref_off = try runSolo(m, gpa, &prompt, &steps, 0.0);
    defer gpa.free(ref_off);
    try testing.expectEqual(@as(u64, 0), m.loop.?.earlyExitSummary().eligible);
    try testing.expectEqual(@as(u64, 0), m.loop.?.earlyExitSummary().exited);

    const got_never = try runSolo(m, gpa, &prompt, &steps, 1.01);
    defer gpa.free(got_never);
    try testing.expectEqualSlices(f32, ref_off, got_never);
    // Prefill (len=6 <= 32) + 3 decode steps = 4 eligible steps, 0 exits.
    try testing.expectEqual(@as(u64, 4), m.loop.?.earlyExitSummary().eligible);
    try testing.expectEqual(@as(u64, 0), m.loop.?.earlyExitSummary().exited);
}

test "dsv41 loop early-exit: always-exit KV ring sync, full T=3 follow-up, DSpark rollback/truncate, and prefix-cache parity (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);

    var tiny_cfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const exp_dir = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_ee_kv", &tiny_cfg, .{ .zero_entry = true });
    defer gpa.free(exp_dir);

    var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 3 }, true);
    defer srv.deinit();
    const m = srv.model();
    m.serves_rows = true;

    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    const cs: usize = m.loop.?.meta.core_start;
    const core_len: usize = m.loop.?.meta.coreLen();
    const pass2_visit = dsv41_model.visitOf(m, 2, cs);

    // 1. Prefill with early exit OFF so passes 0, 1, 2 all populate prefill slots [0..6).
    const prompt = [_]u32{ 3, 7, 11, 15, 19, 23 };
    m.loop.?.early_exit_cos = 0.0;
    {
        const ap = m.arm(.prefill);
        const lg = try dsv41_model.extend(m, &prompt, .last);
        ap.end();
        _ = mlx.mlx_array_free(lg);
    }

    // 2. Decode 4 steps with early_exit_cos = 0.01 (always exits at q=1) and prove pass 2 is skipped.
    m.loop.?.early_exit_cos = 0.01;
    m.loop.?.resetEarlyExitStats();
    var visits: std.ArrayList(usize) = .empty;
    defer visits.deinit(gpa);
    m.visits_built = &visits;
    defer m.visits_built = null;

    const ee_toks = [_]u32{ 27, 31, 35, 39 };
    {
        const as = m.arm(.step);
        defer as.end();
        for (ee_toks) |tok| {
            visits.clearRetainingCapacity();
            const lg = try dsv41_model.extend(m, &.{tok}, .last);
            defer _ = mlx.mlx_array_free(lg);
            const vals = try evalSlice(lg);
            for (vals) |v| try testing.expect(std.math.isFinite(v));
            for (visits.items) |v| try testing.expect(v != pass2_visit);
        }
    }
    const ee_stats = m.loop.?.earlyExitSummary();
    try testing.expectEqual(@as(u64, ee_toks.len), ee_stats.eligible);
    try testing.expectEqual(@as(u64, ee_toks.len), ee_stats.exited);

    // 3. Inspect pass-1 and pass-2 KV rings directly: every early-exited slot [6..10) MUST match bit-exact.
    {
        const st = (try dsv41_model.currentState(m)).?;
        try testing.expectEqual(@as(usize, prompt.len + ee_toks.len), st.n);
        try testing.expectEqual(2 * core_len, st.extra_rings.len);
        const s_state = dsv41_model.stateStream(m);
        for (0..core_len) |j| {
            var sc = dsv41_scope.Scope.plain(gpa, s_state);
            defer sc.deinit();
            const r1 = try st.extra_rings[j].win.read(&sc, prompt.len, prompt.len + ee_toks.len);
            const r2 = try st.extra_rings[core_len + j].win.read(&sc, prompt.len, prompt.len + ee_toks.len);
            const f1 = try sc.astype(r1, .float32);
            const f2 = try sc.astype(r2, .float32);
            const s1 = try evalSlice(f1);
            const s2 = try evalSlice(f2);
            try testing.expectEqualSlices(f32, s1, s2);
            for (s2) |v| try testing.expect(std.math.isFinite(v));
        }
    }

    // 4. Follow up with a non-exiting full T=3 step (threshold=1.01): pass 2 MUST run cleanly and read synced KV.
    m.loop.?.early_exit_cos = 1.01;
    visits.clearRetainingCapacity();
    {
        const as = m.arm(.step);
        defer as.end();
        const lg = try dsv41_model.extend(m, &.{43}, .last);
        defer _ = mlx.mlx_array_free(lg);
        const vals = try evalSlice(lg);
        for (vals) |v| try testing.expect(std.math.isFinite(v));
        var saw_pass2 = false;
        for (visits.items) |v| if (v == pass2_visit) {
            saw_pass2 = true;
        };
        try testing.expect(saw_pass2);
    }

    // 5. Prefix-cache capture & restore after mixed early-exit + full T=3 steps is bit-exact.
    const st_n_ckpt = (try dsv41_model.currentState(m)).?.n;
    var ckpt = try dsv41_prefix.capture(gpa, m, st_n_ckpt);
    defer ckpt.deinit(gpa);
    m.loop.?.early_exit_cos = 0.01;
    const after_ref = blk: {
        const as = m.arm(.step);
        defer as.end();
        const lg = try dsv41_model.extend(m, &.{47}, .last);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try gpa.dupe(f32, try evalSlice(lg));
    };
    defer gpa.free(after_ref);

    const all_ids = [_]u32{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43 };
    dsv41_model.resetState(m);
    try dsv41_prefix.restore(m, &ckpt, &all_ids);
    {
        const as = m.arm(.step);
        defer as.end();
        const lg = try dsv41_model.extend(m, &.{47}, .last);
        defer _ = mlx.mlx_array_free(lg);
        try testing.expectEqualSlices(f32, after_ref, try evalSlice(lg));
    }

    // 6. DSpark verify partial accept (finishVerify) and abort (abortVerifyReq) under early exit stay 100% consistent.
    m.loop.?.early_exit_cos = 0.0;
    var req: dsv41_model.Request = .{};
    defer req.deinit();
    {
        const sc_req = try dsv41_model.enterForward(m, &req);
        defer sc_req.endForward();
        const ap = m.arm(.prefill);
        const lp_a = try dsv41_model.extend(m, &prompt, .last);
        ap.end();
        _ = mlx.mlx_array_free(lp_a);
    }
    const base_next = blk: {
        var req_ref: dsv41_model.Request = .{};
        defer req_ref.deinit();
        const sc_req = try dsv41_model.enterForward(m, &req_ref);
        defer sc_req.endForward();
        const ap = m.arm(.prefill);
        const lp_a = try dsv41_model.extend(m, &prompt, .last);
        ap.end();
        _ = mlx.mlx_array_free(lp_a);
        m.loop.?.early_exit_cos = 1.01; // full T=3 check reads pass-2 ring!
        const as = m.arm(.step);
        defer as.end();
        const lg = try dsv41_model.extend(m, &.{51}, .last);
        defer _ = mlx.mlx_array_free(lg);
        break :blk try gpa.dupe(f32, try evalSlice(lg));
    };
    defer gpa.free(base_next);

    // Run early-exiting grouped verify (3 draft tokens), then abortVerifyReq -> full T=3 step MUST match base_next bit-exact!
    const ver_toks = [_]u32{ 51, 55, 59 };
    m.loop.?.early_exit_cos = 0.01;
    try dsv41_forward.beginVerifyReq(m, &req, ver_toks.len);
    {
        const a_r = m.arm(.rows);
        defer a_r.end();
        const vlg = try dsv41_forward.extendRows(m, &.{.{ .request = &req, .ids = &ver_toks }});
        defer _ = mlx.mlx_array_free(vlg);
        _ = try evalSlice(vlg);
    }
    dsv41_forward.abortVerifyReq(m, &req);
    try testing.expectEqual(@as(usize, prompt.len), req.position());
    m.loop.?.early_exit_cos = 1.01;
    {
        const sc_req = try dsv41_model.enterForward(m, &req);
        defer sc_req.endForward();
        const as = m.arm(.step);
        defer as.end();
        const lg = try dsv41_model.extend(m, &.{51}, .last);
        defer _ = mlx.mlx_array_free(lg);
        try testing.expectEqualSlices(f32, base_next, try evalSlice(lg));
    }

    // Run early-exiting verify (3 tokens), partially accept 1 (keep=2), then run full T=3 step cleanly.
    m.loop.?.early_exit_cos = 0.01;
    {
        const sc_req = try dsv41_model.enterForward(m, &req);
        defer sc_req.endForward();
        const vlg = try dsv41_forward.verify(m, &.{ 63, 67, 71 });
        defer _ = mlx.mlx_array_free(vlg);
        _ = try evalSlice(vlg);
        try dsv41_forward.finishVerify(m, 1);
        try testing.expectEqual(@as(usize, prompt.len + 1 + 2), req.position());
        m.loop.?.early_exit_cos = 1.01;
        const as = m.arm(.step);
        defer as.end();
        const follow = try dsv41_model.extend(m, &.{75}, .last);
        defer _ = mlx.mlx_array_free(follow);
        for (try evalSlice(follow)) |v| try testing.expect(std.math.isFinite(v));
    }
}

test "dsv41 loop early-exit: unanimous L=4 solo & joined exit + LoopCD (.first and .prev) match T=2 oracle bit-exact (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);

    var tiny_cfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const exp_dir = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_ee_oracle", &tiny_cfg, .{ .zero_entry = true });
    defer gpa.free(exp_dir);

    for ([_]dsv41_loop.CdRef{ .first, .prev }) |cd_ref| {
        var srv_t2 = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 2, .cd_omega = 0.35, .cd_ref = cd_ref }, false);
        defer srv_t2.deinit();
        var srv_t3 = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 3, .cd_omega = 0.35, .cd_ref = cd_ref }, false);
        defer srv_t3.deinit();

        const m2 = srv_t2.model();
        const m3 = srv_t3.model();
        m2.serves_rows = true;
        m3.serves_rows = true;

        const own2 = dsv41_model.ownBegin(m2);
        defer dsv41_model.ownEnd(m2, own2);
        const lent2 = dsv41_model.lendOwn(m2);
        defer lent2.end();

        const own3 = dsv41_model.ownBegin(m3);
        defer dsv41_model.ownEnd(m3, own3);
        const lent3 = dsv41_model.lendOwn(m3);
        defer lent3.end();

        // 1. Solo L=4 unanimous early exit on T=3 == T=2 oracle BIT-EXACT (both .first and .prev LoopCD).
        // Both prompt and batch4 exit at q=1 on T=3 so coda layer 7's KV ring matches T=2 bit-for-bit.
        const prompt = [_]u32{ 4, 8, 12, 16 };
        const batch4 = [_]u32{ 20, 24, 28, 32 };
        m3.loop.?.early_exit_cos = 0.01;
        m3.loop.?.resetEarlyExitStats();
        {
            const a2 = m2.arm(.prefill);
            const l2 = try dsv41_model.extend(m2, &prompt, .last);
            a2.end();
            _ = mlx.mlx_array_free(l2);

            const a3 = m3.arm(.prefill);
            const l3 = try dsv41_model.extend(m3, &prompt, .last);
            a3.end();
            _ = mlx.mlx_array_free(l3);
        }
        try testing.expectEqual(@as(u64, 1), m3.loop.?.earlyExitSummary().exited);
        {
            const a2 = m2.arm(.verify);
            defer a2.end();
            const l2 = try dsv41_model.extend(m2, &batch4, .all);
            defer _ = mlx.mlx_array_free(l2);
            const ref = try gpa.dupe(f32, try evalSlice(l2));
            defer gpa.free(ref);

            const a3 = m3.arm(.verify);
            defer a3.end();
            const l3 = try dsv41_model.extend(m3, &batch4, .all);
            defer _ = mlx.mlx_array_free(l3);
            try testing.expectEqualSlices(f32, ref, try evalSlice(l3));
            try testing.expectEqual(@as(u64, 2), m3.loop.?.earlyExitSummary().exited);
        }

        // 2. Joined L=4 (4 concurrent requests, mixed thinking_mask: [true, false, true, false])
        //    unanimous early exit on T=3 == T=2 oracle BIT-EXACT + all 4 requests' pass-2 KV rings synced.
        var reqs2: [4]dsv41_model.Request = @splat(.{});
        defer for (&reqs2) |*r| r.deinit();
        var reqs3: [4]dsv41_model.Request = @splat(.{});
        defer for (&reqs3) |*r| r.deinit();

        const init_toks = [_][2]u32{ .{ 1, 2 }, .{ 3, 4 }, .{ 5, 6 }, .{ 7, 8 } };
        m3.loop.?.early_exit_cos = 0.01;
        for (0..4) |ri| {
            {
                const sc2 = try dsv41_model.enterForward(m2, &reqs2[ri]);
                defer sc2.endForward();
                const a2 = m2.arm(.prefill);
                const l2 = try dsv41_model.extend(m2, &init_toks[ri], .last);
                a2.end();
                _ = mlx.mlx_array_free(l2);
            }
            {
                const sc3 = try dsv41_model.enterForward(m3, &reqs3[ri]);
                defer sc3.endForward();
                const a3 = m3.arm(.prefill);
                const l3 = try dsv41_model.extend(m3, &init_toks[ri], .last);
                a3.end();
                _ = mlx.mlx_array_free(l3);
            }
        }

        const step_ids = [_][1]u32{ .{11}, .{13}, .{17}, .{19} };
        const masks = [_]bool{ true, false, true, false };
        var segs2: [4]dsv41_forward.Seg = undefined;
        var segs3: [4]dsv41_forward.Seg = undefined;
        for (0..4) |ri| {
            segs2[ri] = .{ .request = &reqs2[ri], .ids = &step_ids[ri], .loop_cd = masks[ri] };
            segs3[ri] = .{ .request = &reqs3[ri], .ids = &step_ids[ri], .loop_cd = masks[ri] };
        }

        m3.loop.?.early_exit_cos = 0.01;
        m3.loop.?.resetEarlyExitStats();
        const ref_joined = blk: {
            const a2 = m2.arm(.rows);
            defer a2.end();
            const l2 = try dsv41_forward.extendRows(m2, &segs2);
            defer _ = mlx.mlx_array_free(l2);
            break :blk try gpa.dupe(f32, try evalSlice(l2));
        };
        defer gpa.free(ref_joined);

        const got_joined = blk: {
            const a3 = m3.arm(.rows);
            defer a3.end();
            const l3 = try dsv41_forward.extendRows(m3, &segs3);
            defer _ = mlx.mlx_array_free(l3);
            break :blk try gpa.dupe(f32, try evalSlice(l3));
        };
        defer gpa.free(got_joined);

        try testing.expectEqualSlices(f32, ref_joined, got_joined);
        try testing.expectEqual(@as(u64, 1), m3.loop.?.earlyExitSummary().exited);

        // Verify every joined request's pass-2 ring synced slot 2 from pass-1 ring!
        const core_len: usize = m3.loop.?.meta.coreLen();
        const s_state = dsv41_model.stateStream(m3);
        for (&reqs3) |*r| {
            const st = &(r.state.?);
            for (0..core_len) |j| {
                var sc = dsv41_scope.Scope.plain(gpa, s_state);
                defer sc.deinit();
                const r1 = try st.extra_rings[j].win.read(&sc, 2, 3);
                const r2 = try st.extra_rings[core_len + j].win.read(&sc, 2, 3);
                try testing.expectEqualSlices(f32, try evalSlice(try sc.astype(r1, .float32)), try evalSlice(try sc.astype(r2, .float32)));
            }
        }
    }
}

test "dsv41 loop early-exit: D97 sealed plans warm with 0 late pipelines, 0 PlanEscape, and distinct envelope key (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);

    var tiny_cfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const exp_dir = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_ee_plan", &tiny_cfg, .{ .zero_entry = true });
    defer gpa.free(exp_dir);

    var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 3, .cd_omega = 0.25, .cd_ref = .prev }, true);
    defer srv.deinit();
    const m = srv.model();
    const reach: usize = @min(@as(usize, m.cfg.max_pos), 128);

    // 1. Envelope key, archWarmMarker, and prefix-cache diskLayoutKey isolate early_exit_cos == 0 vs > 0.
    const mk: @import("../pipeline_manifest.zig").Key = .{ .build = "0123456789abcdef".*, .scope = "fedcba9876543210".* };
    m.loop.?.early_exit_cos = 0.0;
    const key_off = dsv41_plan.envelopeKeyFor(mk, m, srv.xfm.expert_stream, reach, 24, 1, false, false, 0, false);
    const wm_off = arch.archWarmMarker(mk.scope, &srv.config, m, srv.xfm.expert_stream, dsv41_state.stqExpertsOf(&srv.xfm), 16);
    const dk_off = (try dsv41_prefix.diskLayoutKey(gpa, &srv.config, dir, &srv.xfm)).?;
    defer gpa.free(dk_off);

    m.loop.?.early_exit_cos = 0.985;
    const wm_985 = arch.archWarmMarker(mk.scope, &srv.config, m, srv.xfm.expert_stream, dsv41_state.stqExpertsOf(&srv.xfm), 16);
    const dk_985 = (try dsv41_prefix.diskLayoutKey(gpa, &srv.config, dir, &srv.xfm)).?;
    defer gpa.free(dk_985);

    m.loop.?.early_exit_cos = 0.01;
    const key_on = dsv41_plan.envelopeKeyFor(mk, m, srv.xfm.expert_stream, reach, 24, 1, false, false, 0, false);
    const wm_001 = arch.archWarmMarker(mk.scope, &srv.config, m, srv.xfm.expert_stream, dsv41_state.stqExpertsOf(&srv.xfm), 16);
    const dk_001 = (try dsv41_prefix.diskLayoutKey(gpa, &srv.config, dir, &srv.xfm)).?;
    defer gpa.free(dk_001);

    try testing.expect(!std.mem.eql(u8, &key_off, &key_on));
    // archWarmMarker separates off vs active, and shares across active thresholds (0.985 == 0.01).
    try testing.expect(!std.mem.eql(u8, &wm_off, &wm_001));
    try testing.expectEqualSlices(u8, &wm_985, &wm_001);
    // Prefix-cache diskLayoutKey isolates off, 0.985, and 0.01 from one another.
    try testing.expect(!std.mem.eql(u8, dk_off, dk_001));
    try testing.expect(!std.mem.eql(u8, dk_985, dk_001));

    // 2. Reference early-exiting decode before D97 plans.
    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);
    const lent = dsv41_model.lendOwn(m);
    defer lent.end();

    const prompt = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69 };
    const step_ref = blk: {
        try dsv41_model.reserveNew(m, reach);
        const a_pre = m.arm(.prefill);
        const lg_p = try dsv41_model.extendVision(m, &prompt, .last, dsv41_weights.SPAN, null);
        a_pre.end();
        _ = mlx.mlx_array_free(lg_p);
        const a_step = m.arm(.step);
        defer a_step.end();
        const lg_s = try dsv41_model.extend(m, &.{7}, .last);
        defer _ = mlx.mlx_array_free(lg_s);
        break :blk try gpa.dupe(f32, try evalSlice(lg_s));
    };
    defer gpa.free(step_ref);
    dsv41_model.resetState(m);

    // 3. Record + build D97 arena + warm pipelines, then seal pool (.refuse) and execute early-exit decode & verify.
    const plans = try dsv41_plan.record(m, gpa, reach, 24, 0);
    m.plans = plans;
    try dsv41_plan.makeArena(m, plans);
    try loop_ops.warmLoopPipelines(dsv41_model.stateStream(m), m.act);
    try dsv41_warm.warmKernelsFor(m, .all);
    // Warm reset early-exit counters so live telemetry starts clean.
    try testing.expectEqual(@as(u64, 0), m.loop.?.earlyExitSummary().eligible);

    const pool_was = core.poolGate();
    const pipelines_sealed = core.pipelines;
    try core.closePool(.refuse);
    defer core.closePool(pool_was) catch {};

    try dsv41_model.reserveNew(m, reach);
    {
        const wide_lg = try dsv41_plan.wide(m, &prompt, .last, null);
        _ = mlx.mlx_array_free(wide_lg);
    }
    {
        const step_lg = try dsv41_plan.run(m, &.{7}, .last, null);
        defer _ = mlx.mlx_array_free(step_lg);
        try testing.expectEqualSlices(f32, step_ref, try evalSlice(step_lg));
    }
    {
        const ver_lg = try dsv41_plan.runVerify(m, &.{ 11, 13, 15 });
        defer _ = mlx.mlx_array_free(ver_lg);
        _ = try evalSlice(ver_lg);
        try dsv41_plan.runFinishVerify(m, 1);
    }
    // 32-row convergence check under sealed pool (row_reduce_simple_sumfloat32 at rows >= 32) compiles 0 late pipelines!
    {
        var narrow = try m.plans.?.host.beginNarrow();
        defer narrow.deinit();
        const s = dsv41_model.stateStream(m);
        const sh32 = [_]c_int{ @intCast(dsv41_loop.early_exit_max_rows), @intCast(m.cfg.hc_mult), @intCast(m.cfg.dim) };
        var a32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(a32);
        try mlx.check(mlx.mlx_ones(&a32, &sh32, 3, m.act, s));
        try testing.expect(try dsv41_model.convergedRows(a32, a32, 0.99, s));
    }
    // Zero late pipelines and zero PlanEscape!
    try testing.expectEqual(pipelines_sealed, core.pipelines);
    try testing.expect(m.loop.?.earlyExitSummary().exited >= 2);
}

fn expectPassFixedSole(pf: *const dsv41_store.PassFixed) !void {
    for (pf.x) |b| if (b) |a| try testing.expect(try mlx.engine.sole(a));
    for (pf.cpre) |b| if (b) |a| try testing.expect(try mlx.engine.sole(a));
    if (pf.anchor_x) |a| try testing.expect(try mlx.engine.sole(a));
    if (pf.anchor_pre) |a| try testing.expect(try mlx.engine.sole(a));
    if (pf.cd_ref) |a| try testing.expect(try mlx.engine.sole(a));
    for (pf.topk) |b| if (b) |a| try testing.expect(try mlx.engine.sole(a));
    for (pf.sel_topk) |b| if (b) |a| try testing.expect(try mlx.engine.sole(a));
    for (pf.cand_i32) |b| if (b) |a| try testing.expect(try mlx.engine.sole(a));
    for (pf.sel_cand_i32) |b| if (b) |a| try testing.expect(try mlx.engine.sole(a));
    for (pf.cand_bool) |b| if (b) |a| try testing.expect(try mlx.engine.sole(a));
    for (pf.sel_cand_bool) |b| if (b) |a| try testing.expect(try mlx.engine.sole(a));
}

test "dsv41 loop wire: use_fixed zero-copy loop transitions and zero-alloc Selection match non-fixed bit-for-bit across L=1/L=4, cd_omega=0.15 first/prev, live & folded LoRA, and rollback (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const loop_fold = @import("sushi_bento").dsv41_loop_fold;

    _ = unsetenv("SUSHI_LOOP_LIVE");
    defer _ = unsetenv("SUSHI_LOOP_LIVE");

    var tiny_cfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const exp_live = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_zc_live", &tiny_cfg, .{
        .core = .{ 6, 7 },
        .coda_layers = &.{7},
        .passes = 3,
        .lora_rank = 4,
        .round = .trainer,
        .seed = 0x3C01,
    });
    defer gpa.free(exp_live);

    const exp_fold = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_zc_fold", &tiny_cfg, .{
        .core = .{ 6, 7 },
        .coda_layers = &.{7},
        .passes = 3,
        .lora_rank = 4,
        .round = .trainer,
        .seed = 0x3C02,
    });
    defer gpa.free(exp_fold);

    // Core `[6, 8)` includes `DSV41_STQ_TINY` index_source layer 7 so core passes actively overwrite `pf.topk[slot]`
    // while `Selection` must preserve the anchor selection in `pf.sel_topk[slot]` across passes `q=0..2`.
    const exp_core_idx = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_zc_core_idx", &tiny_cfg, .{
        .core = .{ 6, 8 },
        .coda_layers = &.{},
        .passes = 3,
        .lora_rank = 4,
        .round = .trainer,
        .seed = 0x3C03,
    });
    defer gpa.free(exp_core_idx);

    const calib_w = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61 };
    const calib_wins = [_][]const u32{&calib_w};
    _ = try loop_fold.run(gpa, io, .{
        .pack_dir = dir,
        .loop_dir = exp_fold,
        .calib_windows = &calib_wins,
        .rate = .{ .n = 80 },
        .min_rows = 8,
        .expert_cache_bytes = 64 << 20,
    }, null);

    const prompt = [_]u32{ 3, 7, 11, 15, 19, 23, 27, 31 };
    const step_tok = [_]u32{13};
    const verify_ids = [_]u32{ 5, 9, 17, 25 };
    const next_tok = [_]u32{29};
    const cache_bytes = 3 * tiny_cfg.layers * try @import("dsv41_stream.zig").expertBytes(&tiny_cfg);

    // Exercise live LoRA + folded trunk + core index_source layer 7, cd_ref .prev + .first with cd_omega=0.15, L=1 solo + L=4 joined + rollback.
    const cases = [_]struct { exp: []const u8, folded: bool, cd_ref: @import("../loop_spec.zig").CdRef }{
        .{ .exp = exp_live, .folded = false, .cd_ref = .prev },
        .{ .exp = exp_live, .folded = false, .cd_ref = .first },
        .{ .exp = exp_fold, .folded = true, .cd_ref = .prev },
        .{ .exp = exp_fold, .folded = true, .cd_ref = .first },
        .{ .exp = exp_core_idx, .folded = false, .cd_ref = .prev },
    };

    for (cases) |tc| {
        var srv = try TinyServed.openWithCache(
            gpa,
            .{ .enabled = true, .dir = tc.exp, .depth = 3, .cd_omega = 0.15, .cd_ref = tc.cd_ref },
            true,
            cache_bytes,
        );
        defer srv.deinit();
        const m = srv.model();
        try testing.expectEqual(tc.folded, m.loop.?.folded_active);
        const reach: usize = @min(@as(usize, m.cfg.max_pos), 128);
        // Install PassFixed during warm so PassFixed's pre-existing `storeFixed` dtypes warm before sealing;
        // then temporarily clear `m.pass_fixed` for the non-fixed reference run before testing sealed `use_fixed`.
        try m.makePassFixed(reach);
        defer m.freePassFixed();
        const pf = m.pass_fixed.?;

        try loop_ops.warmLoopPipelines(dsv41_model.stateStream(m), m.act);
        try dsv41_warm.warmKernelsFor(m, .all);
        m.serves_rows = true;
        m.route_spec_rebuilds = std.math.maxInt(u32);

        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);

        // Verify Selection.take / put / deinit perform 0 host heap allocations on narrow spans == 1 (both fixed & non-fixed).
        for ([_]?*dsv41_store.PassFixed{ null, pf }) |pf_case| {
            m.pass_fixed = pf_case;
            var sh = try dsv41_weights.Shared.init(gpa, 1);
            defer sh.deinit(gpa);
            sh.topk_ratio[0] = 2;
            const saved_gpa = m.gpa;
            m.gpa = testing.failing_allocator;
            defer m.gpa = saved_gpa;
            var sl = try dsv41_model.Selection.take(m, &sh);
            defer sl.deinit(m.gpa);
            try sl.put(m, &sh);
            try testing.expectEqual(@as(u8, 2), sh.topk_ratio[0]);
        }

        // 1. Reference outputs with pass_fixed == null (non-fixed path): solo L=1 (think & direct) and joined L=4.
        m.pass_fixed = null;
        defer m.pass_fixed = pf;
        try testing.expect(m.pass_fixed == null);
        const ref_l1_think = blk: {
            var req: dsv41_model.Request = .{ .thinking = true };
            defer req.deinit();
            const sc = try dsv41_model.enterForward(m, &req);
            defer sc.endForward();
            m.loop.?.cd_on = true;
            const ap = m.arm(.prefill);
            const p = try dsv41_model.extend(m, &prompt, .last);
            ap.end();
            _ = mlx.mlx_array_free(p);
            const as = m.arm(.step);
            defer as.end();
            const lg = try dsv41_model.extend(m, &step_tok, .last);
            defer _ = mlx.mlx_array_free(lg);
            break :blk try gpa.dupe(f32, try evalSlice(lg));
        };
        defer gpa.free(ref_l1_think);

        const ref_l1_direct = blk: {
            var req: dsv41_model.Request = .{ .thinking = false };
            defer req.deinit();
            const sc = try dsv41_model.enterForward(m, &req);
            defer sc.endForward();
            m.loop.?.cd_on = false;
            const ap = m.arm(.prefill);
            const p = try dsv41_model.extend(m, &prompt, .last);
            ap.end();
            _ = mlx.mlx_array_free(p);
            const as = m.arm(.step);
            defer as.end();
            const lg = try dsv41_model.extend(m, &step_tok, .last);
            defer _ = mlx.mlx_array_free(lg);
            break :blk try gpa.dupe(f32, try evalSlice(lg));
        };
        defer gpa.free(ref_l1_direct);

        const ref_l4_joined = blk: {
            var reqs: [4]dsv41_model.Request = .{
                .{ .thinking = true },
                .{ .thinking = false },
                .{ .thinking = true },
                .{ .thinking = false },
            };
            defer for (&reqs) |*r| r.deinit();
            for (&reqs) |*r| {
                const sc = try dsv41_model.enterForward(m, r);
                defer sc.endForward();
                m.loop.?.cd_on = r.thinking;
                const ap = m.arm(.prefill);
                defer ap.end();
                const p = try dsv41_model.extend(m, &prompt, .last);
                _ = mlx.mlx_array_free(p);
            }
            const ar = m.arm(.rows);
            defer ar.end();
            const segs = [_]dsv41_forward.Seg{
                .{ .request = &reqs[0], .ids = &step_tok, .loop_cd = true },
                .{ .request = &reqs[1], .ids = &step_tok, .loop_cd = false },
                .{ .request = &reqs[2], .ids = &step_tok, .loop_cd = true },
                .{ .request = &reqs[3], .ids = &step_tok, .loop_cd = false },
            };
            const j = try dsv41_forward.extendRows(m, &segs);
            defer _ = mlx.mlx_array_free(j);
            break :blk try gpa.dupe(f32, try evalSlice(j));
        };
        defer gpa.free(ref_l4_joined);

        const ref_abort = blk: {
            var req: dsv41_model.Request = .{ .thinking = true };
            defer req.deinit();
            const sc = try dsv41_model.enterForward(m, &req);
            defer sc.endForward();
            m.loop.?.cd_on = true;
            const ap = m.arm(.prefill);
            const p = try dsv41_model.extend(m, &prompt, .last);
            ap.end();
            _ = mlx.mlx_array_free(p);
            const as = m.arm(.step);
            defer as.end();
            const lg = try dsv41_model.extend(m, &next_tok, .last);
            defer _ = mlx.mlx_array_free(lg);
            break :blk try gpa.dupe(f32, try evalSlice(lg));
        };
        defer gpa.free(ref_abort);

        // 2. Enable PassFixed (`use_fixed = true`): verify 0.000000 bit-exact parity, sole owners, and 0 late PSOs.
        m.pass_fixed = pf;

        const was_sealed = core.sealed;
        core.sealed = true;
        defer core.sealed = was_sealed;
        const p_before = core.pipelines;

        // 2a. Solo L=1 thinking & non-thinking under use_fixed.
        {
            var req: dsv41_model.Request = .{ .thinking = true };
            defer req.deinit();
            const sc = try dsv41_model.enterForward(m, &req);
            defer sc.endForward();
            m.loop.?.cd_on = true;
            const ap = m.arm(.prefill);
            const p = try dsv41_model.extend(m, &prompt, .last);
            ap.end();
            _ = mlx.mlx_array_free(p);
            const as = m.arm(.step);
            defer as.end();
            const lg = try dsv41_model.extend(m, &step_tok, .last);
            defer _ = mlx.mlx_array_free(lg);
            try testing.expectEqualSlices(f32, ref_l1_think, try evalSlice(lg));
        }
        try expectPassFixedSole(pf);

        {
            var req: dsv41_model.Request = .{ .thinking = false };
            defer req.deinit();
            const sc = try dsv41_model.enterForward(m, &req);
            defer sc.endForward();
            m.loop.?.cd_on = false;
            const ap = m.arm(.prefill);
            const p = try dsv41_model.extend(m, &prompt, .last);
            ap.end();
            _ = mlx.mlx_array_free(p);
            const as = m.arm(.step);
            defer as.end();
            const lg = try dsv41_model.extend(m, &step_tok, .last);
            defer _ = mlx.mlx_array_free(lg);
            try testing.expectEqualSlices(f32, ref_l1_direct, try evalSlice(lg));
        }
        try expectPassFixedSole(pf);

        // 2b. Joined L=4 mixed thinking_mask under use_fixed (with consecutive 2-step check to exercise slot reuse).
        {
            var reqs: [4]dsv41_model.Request = .{
                .{ .thinking = true },
                .{ .thinking = false },
                .{ .thinking = true },
                .{ .thinking = false },
            };
            defer for (&reqs) |*r| r.deinit();
            for (&reqs) |*r| {
                const sc = try dsv41_model.enterForward(m, r);
                defer sc.endForward();
                m.loop.?.cd_on = r.thinking;
                const ap = m.arm(.prefill);
                defer ap.end();
                const p = try dsv41_model.extend(m, &prompt, .last);
                _ = mlx.mlx_array_free(p);
            }
            const ar = m.arm(.rows);
            defer ar.end();
            const segs = [_]dsv41_forward.Seg{
                .{ .request = &reqs[0], .ids = &step_tok, .loop_cd = true },
                .{ .request = &reqs[1], .ids = &step_tok, .loop_cd = false },
                .{ .request = &reqs[2], .ids = &step_tok, .loop_cd = true },
                .{ .request = &reqs[3], .ids = &step_tok, .loop_cd = false },
            };
            const j = try dsv41_forward.extendRows(m, &segs);
            defer _ = mlx.mlx_array_free(j);
            const jvals = try evalSlice(j);
            try testing.expectEqualSlices(f32, ref_l4_joined, jvals);
            const V = m.cfg.vocab;
            try testing.expectEqualSlices(f32, ref_l1_think, jvals[0..V]);
            try testing.expectEqualSlices(f32, ref_l1_direct, jvals[V .. 2 * V]);
            try testing.expectEqualSlices(f32, ref_l1_think, jvals[2 * V .. 3 * V]);
            try testing.expectEqualSlices(f32, ref_l1_direct, jvals[3 * V .. 4 * V]);
        }
        try expectPassFixedSole(pf);

        // 2c. Grouped verify + abortVerifyReq rollback under use_fixed -> bit-exact ref_abort!
        {
            var req: dsv41_model.Request = .{ .thinking = true };
            defer req.deinit();
            {
                const sc = try dsv41_model.enterForward(m, &req);
                defer sc.endForward();
                m.loop.?.cd_on = true;
                const ap = m.arm(.prefill);
                defer ap.end();
                const p = try dsv41_model.extend(m, &prompt, .last);
                _ = mlx.mlx_array_free(p);
            }
            try dsv41_forward.beginVerifyReq(m, &req, verify_ids.len);
            {
                const ar = m.arm(.rows);
                defer ar.end();
                const j = try dsv41_forward.extendRows(m, &.{.{ .request = &req, .ids = &verify_ids, .loop_cd = true }});
                _ = mlx.mlx_array_free(j);
            }
            try expectPassFixedSole(pf);
            dsv41_forward.abortVerifyReq(m, &req);
            const sc = try dsv41_model.enterForward(m, &req);
            defer sc.endForward();
            m.loop.?.cd_on = true;
            const as = m.arm(.step);
            defer as.end();
            const lg = try dsv41_model.extend(m, &next_tok, .last);
            defer _ = mlx.mlx_array_free(lg);
            try testing.expectEqualSlices(f32, ref_abort, try evalSlice(lg));
        }
        try expectPassFixedSole(pf);

        // Zero late Metal pipeline compilations across all use_fixed zero-copy forwards!
        try testing.expectEqual(p_before, core.pipelines);
    }
}

test "dsv41 loop wire: applyLoopCdRows handles > 32 rows mixed loop_cd without silent drop or 0xFFFFFFFF aliasing" {
    try mlx.requireGpu();
    const gpa = testing.allocator;
    const s = mlx.engine.stream();
    const host = mlx.engine.enter(s);
    defer host.end();

    const L: usize = 36;
    const hc: usize = 4;
    const D: usize = 32;
    const elems = L * hc * D;
    const x_h = try gpa.alloc(f32, elems);
    defer gpa.free(x_h);
    const r_h = try gpa.alloc(f32, elems);
    defer gpa.free(r_h);
    fillDet(x_h, 0xC001, 1.5);
    fillDet(r_h, 0xC002, 1.5);

    var sc = dsv41_scope.Scope.plain(gpa, s);
    defer sc.deinit();
    const x_arr = try sc.astype(try sc.floats(x_h, &.{ @intCast(L), @intCast(hc), @intCast(D) }), .bfloat16);
    const r_arr = try sc.astype(try sc.floats(r_h, &.{ @intCast(L), @intCast(hc), @intCast(D) }), .bfloat16);
    const x_bf = try gpa.dupe(f32, try evalSlice(try sc.astype(x_arr, .float32)));
    defer gpa.free(x_bf);

    const omega: f32 = 0.45;
    const all_cd_arr = try loop_ops.loopCdHidden(s, x_arr, r_arr, omega, 0xFFFF_FFFF);
    defer _ = mlx.mlx_array_free(all_cd_arr);
    const all_cd = try gpa.dupe(f32, try evalSlice(try sc.astype(all_cd_arr, .float32)));
    defer gpa.free(all_cd);

    var dummy_req: dsv41_model.Request = .{};
    const ids36: [36]u32 = @splat(1);
    const row_stride = hc * D;

    const Case = struct {
        lens: []const usize,
        cds: []const bool,
    };
    const cases = [_]Case{
        // 32 true + 4 false: previously aliased to 0xFFFF_FFFF and corrupted rows 32..35!
        .{ .lens = &.{ 32, 4 }, .cds = &.{ true, false } },
        // 32 false + 4 true: previously silently dropped rows 32..35!
        .{ .lens = &.{ 32, 4 }, .cds = &.{ false, true } },
        // Mixed segment straddling the 32-row boundary.
        .{ .lens = &.{ 16, 17, 3 }, .cds = &.{ true, false, true } },
        // All 36 rows true: single-dispatch 0xFFFF_FFFF fast path.
        .{ .lens = &.{ 18, 18 }, .cds = &.{ true, true } },
        // Zero-length segment inside (0, 32) must not flip chunk_any/chunk_all.
        .{ .lens = &.{ 16, 0, 16, 4 }, .cds = &.{ true, false, true, false } },
    };

    for (cases) |cs| {
        var segs_buf: [4]dsv41_forward.Seg = undefined;
        var off: usize = 0;
        for (cs.lens, cs.cds, 0..) |len, cd, i| {
            segs_buf[i] = .{ .request = &dummy_req, .ids = ids36[off .. off + len], .loop_cd = cd };
            off += len;
        }
        const segs = segs_buf[0..cs.lens.len];
        const mask = dsv41_forward.classifyLoopCd(segs, omega);
        try testing.expect(mask.any);
        const got_arr = try dsv41_forward.applyLoopCdRows(gpa, s, x_arr, r_arr, omega, segs, L, mask);
        defer _ = mlx.mlx_array_free(got_arr);
        const got = try evalSlice(try sc.astype(got_arr, .float32));

        var r_idx: usize = 0;
        for (cs.lens, cs.cds) |len, cd| {
            for (0..len) |_| {
                const lo = r_idx * row_stride;
                const hi = lo + row_stride;
                const want = if (cd) all_cd[lo..hi] else x_bf[lo..hi];
                try testing.expectEqualSlices(f32, want, got[lo..hi]);
                r_idx += 1;
            }
        }
    }
}

test "dsv41 loop wire: batched concurrency batch=2,4 folded-loop + mixed loop_cd + grouped DSpark verify matches solo bit-exact (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const loop_fold = @import("sushi_bento").dsv41_loop_fold;

    _ = unsetenv("SUSHI_LOOP_LIVE");
    _ = unsetenv("SUSHI_LOOP_RING_WINDOW");
    defer {
        _ = unsetenv("SUSHI_LOOP_LIVE");
        _ = unsetenv("SUSHI_LOOP_RING_WINDOW");
    }

    const dcfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const exp_dir = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_batch_fold", &dcfg, .{
        .core = .{ 6, 7 },
        .coda_layers = &.{7},
        .passes = 3,
        .lora_rank = 4,
        .lora_alpha = 2.0,
        .round = .trainer,
        .seed = 0xB47C,
    });
    defer gpa.free(exp_dir);

    const calib_w = [_]u32{ 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62 };
    const calib_wins = [_][]const u32{&calib_w};
    _ = try loop_fold.run(gpa, io, .{
        .pack_dir = dir,
        .loop_dir = exp_dir,
        .calib_windows = &calib_wins,
        .rate = .{ .n = 80 },
        .min_rows = 8,
        .expert_cache_bytes = 64 << 20,
    }, null);

    var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 3, .cd_omega = 0.35 }, true);
    defer srv.deinit();
    const m = srv.model();
    try testing.expect(m.loop.?.folded_active);
    m.serves_rows = true;
    m.route_spec_rebuilds = std.math.maxInt(u32);

    const own = dsv41_model.ownBegin(m);
    defer dsv41_model.ownEnd(m, own);

    const prompts = [4][]const u32{
        &.{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 },
        &.{ 5, 9, 13, 17, 21, 25, 29, 33 },
        &.{ 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48 },
        &.{ 6, 10, 14, 18, 22, 26, 30 },
    };
    const steps_1 = [4]u32{ 41, 43, 47, 53 };
    const steps_2 = [4]u32{ 59, 61, 67, 71 };
    const cds = [4]bool{ true, false, true, false };
    const V = m.cfg.vocab;

    // 1. Solo references for all 4 slots across 2 decode steps.
    var solo_1: [4][]f32 = undefined;
    var solo_2: [4][]f32 = undefined;
    var solo_made: usize = 0;
    defer for (0..solo_made) |i| {
        gpa.free(solo_1[i]);
        gpa.free(solo_2[i]);
    };
    for (0..4) |i| {
        var req: dsv41_model.Request = .{ .thinking = cds[i] };
        defer req.deinit();
        const sc = try dsv41_model.enterForward(m, &req);
        defer sc.endForward();
        m.loop.?.cd_on = cds[i];
        const a_p = m.arm(.prefill);
        const lp = try dsv41_model.extend(m, prompts[i], .last);
        a_p.end();
        _ = mlx.mlx_array_free(lp);
        const a_s = m.arm(.step);
        defer a_s.end();
        const l1 = try dsv41_model.extend(m, &.{steps_1[i]}, .last);
        defer _ = mlx.mlx_array_free(l1);
        solo_1[i] = try gpa.dupe(f32, try evalSlice(l1));
        errdefer gpa.free(solo_1[i]);
        const l2 = try dsv41_model.extend(m, &.{steps_2[i]}, .last);
        defer _ = mlx.mlx_array_free(l2);
        solo_2[i] = try gpa.dupe(f32, try evalSlice(l2));
        solo_made += 1;
    }

    // 2. Joined batch=2 and batch=4 folded+looped decode with mixed loop_cd matches solo 0-ULP bit-exact.
    for ([_]usize{ 2, 4 }) |batch_n| {
        var reqs: [4]dsv41_model.Request = .{
            .{ .thinking = cds[0] },
            .{ .thinking = cds[1] },
            .{ .thinking = cds[2] },
            .{ .thinking = cds[3] },
        };
        defer for (reqs[0..batch_n]) |*r| r.deinit();
        for (0..batch_n) |i| {
            const sc = try dsv41_model.enterForward(m, &reqs[i]);
            defer sc.endForward();
            m.loop.?.cd_on = cds[i];
            const a_p = m.arm(.prefill);
            const lp = try dsv41_model.extend(m, prompts[i], .last);
            a_p.end();
            _ = mlx.mlx_array_free(lp);
        }
        const a_r = m.arm(.rows);
        defer a_r.end();
        var segs1: [4]dsv41_forward.Seg = undefined;
        var segs2: [4]dsv41_forward.Seg = undefined;
        for (0..batch_n) |i| {
            segs1[i] = .{ .request = &reqs[i], .ids = steps_1[i .. i + 1], .loop_cd = cds[i] };
            segs2[i] = .{ .request = &reqs[i], .ids = steps_2[i .. i + 1], .loop_cd = cds[i] };
        }
        const j1 = try dsv41_forward.extendRows(m, segs1[0..batch_n]);
        defer _ = mlx.mlx_array_free(j1);
        const j1v = try evalSlice(j1);
        for (0..batch_n) |i| try testing.expectEqualSlices(f32, solo_1[i], j1v[i * V .. (i + 1) * V]);

        const j2 = try dsv41_forward.extendRows(m, segs2[0..batch_n]);
        defer _ = mlx.mlx_array_free(j2);
        const j2v = try evalSlice(j2);
        for (0..batch_n) |i| try testing.expectEqualSlices(f32, solo_2[i], j2v[i * V .. (i + 1) * V]);
    }

    // 3. Multi-slot grouped DSpark verify (batch=2, mixed loop_cd, partial accept + abortVerifyReq rollback).
    const v0_ids = [_]u32{ steps_1[0], steps_2[0], 73 };
    const v1_ids = [_]u32{ steps_1[1], steps_2[1] };
    var req_v: [2]dsv41_model.Request = .{ .{ .thinking = true }, .{ .thinking = false } };
    defer for (&req_v) |*r| r.deinit();
    for (0..2) |i| {
        const sc = try dsv41_model.enterForward(m, &req_v[i]);
        defer sc.endForward();
        m.loop.?.cd_on = cds[i];
        const a_p = m.arm(.prefill);
        const lp = try dsv41_model.extend(m, prompts[i], .last);
        a_p.end();
        _ = mlx.mlx_array_free(lp);
    }
    try dsv41_forward.beginVerifyReq(m, &req_v[0], v0_ids.len);
    try dsv41_forward.beginVerifyReq(m, &req_v[1], v1_ids.len);
    {
        const a_r = m.arm(.rows);
        defer a_r.end();
        const jv = try dsv41_forward.extendRows(m, &.{
            .{ .request = &req_v[0], .ids = &v0_ids, .loop_cd = true },
            .{ .request = &req_v[1], .ids = &v1_ids, .loop_cd = false },
        });
        defer _ = mlx.mlx_array_free(jv);
        const jvv = try evalSlice(jv);
        // Row 0 of slot 0 == solo_1[0], row 1 of slot 0 == solo_2[0]; row 0 of slot 1 == solo_1[1], row 1 of slot 1 == solo_2[1].
        try testing.expectEqualSlices(f32, solo_1[0], jvv[0..V]);
        try testing.expectEqualSlices(f32, solo_2[0], jvv[V .. 2 * V]);
        try testing.expectEqualSlices(f32, solo_1[1], jvv[3 * V .. 4 * V]);
        try testing.expectEqualSlices(f32, solo_2[1], jvv[4 * V .. 5 * V]);
    }
    // Partial accept slot 0 (accepted = 0 -> keep 1 token = steps_1[0]), abort slot 1 back to prompts[1].
    try dsv41_forward.finishVerifyJoined(m, &.{&req_v[0]}, &.{0});
    dsv41_forward.abortVerifyReq(m, &req_v[1]);
    try testing.expectEqual(prompts[0].len + 1, req_v[0].state.?.n);
    try testing.expectEqual(prompts[1].len, req_v[1].state.?.n);
    {
        const a_r = m.arm(.rows);
        defer a_r.end();
        const j_post = try dsv41_forward.extendRows(m, &.{
            .{ .request = &req_v[0], .ids = steps_2[0..1], .loop_cd = true },
            .{ .request = &req_v[1], .ids = steps_1[1..2], .loop_cd = false },
        });
        defer _ = mlx.mlx_array_free(j_post);
        const jpv = try evalSlice(j_post);
        try testing.expectEqualSlices(f32, solo_2[0], jpv[0..V]);
        try testing.expectEqualSlices(f32, solo_1[1], jpv[V .. 2 * V]);
    }
}

test "dsv41 loop wire: SUSHI_LOOP_RING_WINDOW caps q >= 1 (SWA & indexer), keeps q = 0 full-context, isolates prefix/plans, passes batch=2,4 folded+verify parity & seals D97 (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const loop_fold = @import("sushi_bento").dsv41_loop_fold;

    _ = unsetenv("SUSHI_LOOP_LIVE");
    _ = unsetenv("SUSHI_LOOP_RING_WINDOW");
    defer {
        _ = unsetenv("SUSHI_LOOP_LIVE");
        _ = unsetenv("SUSHI_LOOP_RING_WINDOW");
    }

    const dcfg = try dsv41_config.readFile(io, gpa, dir);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    // Core = [6, 8): layer 6 has no indexer (inherits topk), layer 7 owns an indexer -> tests both paths!
    const exp_dir = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_rw", &dcfg, .{
        .core = .{ 6, 8 },
        .coda_layers = &.{},
        .passes = 3,
        .lora_rank = 4,
        .lora_alpha = 2.0,
        .round = .trainer,
        .seed = 0x51D3,
    });
    defer gpa.free(exp_dir);

    const calib_w = [_]u32{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63 };
    const calib_wins = [_][]const u32{&calib_w};
    _ = try loop_fold.run(gpa, io, .{
        .pack_dir = dir,
        .loop_dir = exp_dir,
        .calib_windows = &calib_wins,
        .rate = .{ .n = 80 },
        .min_rows = 8,
        .expert_cache_bytes = 64 << 20,
    }, null);

    const prompt20 = [_]u32{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71, 75, 79 };
    const step_tok = [_]u32{83};
    const mk = @import("../pipeline_manifest.zig").Key{ .build = @splat('a'), .scope = @splat('b') };

    // 1. Baseline (unset) vs explicit SUSHI_LOOP_RING_WINDOW=0: 100% bit-exact identical across logits, bytes, keys.
    var base_logits: []f32 = undefined;
    var base_state_bytes: u64 = 0;
    var base_held_bytes: u64 = 0;
    var base_prefix_key: []u8 = undefined;
    var base_env_key: [32]u8 = undefined;
    var base_cp: trunk_mod.SSMCheckpoint = undefined;
    var base_cp_valid = false;
    defer if (base_cp_valid) base_cp.deinit(gpa);
    {
        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 2, .cd_omega = 0.25 }, true);
        defer srv.deinit();
        const m = srv.model();
        try testing.expectEqual(@as(u32, 0), m.loop.?.ring_window);
        try testing.expect(m.loop.?.folded_active);
        base_prefix_key = (try dsv41_prefix.diskLayoutKey(gpa, &srv.config, dir, &srv.xfm)).?;
        base_env_key = dsv41_plan.envelopeKeyFor(mk, m, null, 128, 32, 1, false, false, 0, false);

        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        const lp = try dsv41_model.extend(m, &prompt20, .last);
        _ = mlx.mlx_array_free(lp);
        const st = (try dsv41_model.currentState(m)).?;
        base_state_bytes = dsv41_store.stateBytes(st);
        base_held_bytes = dsv41_store.heldBytes(st);
        base_cp = try dsv41_prefix.capture(gpa, m, prompt20.len);
        base_cp_valid = true;
        const ls = try dsv41_model.extend(m, &step_tok, .last);
        defer _ = mlx.mlx_array_free(ls);
        base_logits = try gpa.dupe(f32, try evalSlice(ls));
    }
    defer gpa.free(base_logits);
    defer gpa.free(base_prefix_key);

    {
        try testing.expectEqual(@as(c_int, 0), setenv("SUSHI_LOOP_RING_WINDOW", "0", 1));
        defer _ = unsetenv("SUSHI_LOOP_RING_WINDOW");
        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 2, .cd_omega = 0.25 }, true);
        defer srv.deinit();
        const m = srv.model();
        try testing.expectEqual(@as(u32, 0), m.loop.?.ring_window);
        const pk0 = (try dsv41_prefix.diskLayoutKey(gpa, &srv.config, dir, &srv.xfm)).?;
        defer gpa.free(pk0);
        try testing.expectEqualStrings(base_prefix_key, pk0);
        const ek0 = dsv41_plan.envelopeKeyFor(mk, m, null, 128, 32, 1, false, false, 0, false);
        try testing.expectEqualSlices(u8, &base_env_key, &ek0);
        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        const lp = try dsv41_model.extend(m, &prompt20, .last);
        _ = mlx.mlx_array_free(lp);
        const ls = try dsv41_model.extend(m, &step_tok, .last);
        defer _ = mlx.mlx_array_free(ls);
        try testing.expectEqualSlices(f32, base_logits, try evalSlice(ls));
    }

    // 2. SUSHI_LOOP_RING_WINDOW=4 (< cfg.window=8): shrinks extra_rings + verify_extra_rings + Points,
    //    keeps q=0 full-context, isolates prefix/plan keys, rejects incompatible W=0 checkpoint atomically,
    //    matches batch=2,4 folded+mixed loop_cd + DSpark verify rollback bit-exact, and seals D97!
    {
        try testing.expectEqual(@as(c_int, 0), setenv("SUSHI_LOOP_RING_WINDOW", "4", 1));
        defer _ = unsetenv("SUSHI_LOOP_RING_WINDOW");
        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 2, .cd_omega = 0.25 }, true);
        defer srv.deinit();
        const m = srv.model();
        m.serves_rows = true;
        m.route_spec_rebuilds = std.math.maxInt(u32);
        try testing.expectEqual(@as(u32, 4), m.loop.?.ring_window);
        try testing.expectEqual(@as(usize, 4), m.extraRingWindow());

        // Prefix-cache & plan-envelope keys strictly isolated from W=0.
        const pk4 = (try dsv41_prefix.diskLayoutKey(gpa, &srv.config, dir, &srv.xfm)).?;
        defer gpa.free(pk4);
        try testing.expect(std.mem.indexOf(u8, pk4, "-rw4") != null);
        try testing.expect(!std.mem.eql(u8, base_prefix_key, pk4));
        const ek4 = dsv41_plan.envelopeKeyFor(mk, m, null, 128, 32, 1, false, false, 0, false);
        try testing.expect(!std.mem.eql(u8, &base_env_key, &ek4));

        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);

        // Solo prefill + verify ring dimensions, stateBytes shrinkage, prefix capture/restore, incompatible snapshot refusal.
        var rw4_logits: []f32 = undefined;
        {
            const lent = dsv41_model.lendOwn(m);
            defer lent.end();
            {
                const a_p = m.arm(.prefill);
                defer a_p.end();
                const lp = try dsv41_model.extend(m, &prompt20, .last);
                _ = mlx.mlx_array_free(lp);
            }
            const st = (try dsv41_model.currentState(m)).?;
            // q=0 backbone rings keep full cfg.window + ring_slack; extra_rings cap at 4 + ring_slack!
            try testing.expectEqual(m.cfg.window + dsv41_config.ring_slack, st.layers[6].win.cap);
            try testing.expectEqual(@as(usize, 4) + dsv41_config.ring_slack, st.extra_rings[0].win.cap);
            try testing.expectEqual(@as(usize, 4) + dsv41_config.ring_slack, st.verify_extra_rings[0].cap);
            const expected_drop = @as(u64, st.extra_rings.len) * (m.cfg.window - 4) * m.cfg.head_dim * dsv41_config.act_bytes;
            try testing.expectEqual(base_state_bytes - expected_drop, dsv41_store.stateBytes(st));
            try testing.expect(dsv41_store.heldBytes(st) <= base_held_bytes);

            // Capture W=4 checkpoint, then verify incompatible W=0 checkpoint is refused atomically without corrupting state!
            var cp4 = try dsv41_prefix.capture(gpa, m, prompt20.len);
            defer cp4.deinit(gpa);
            try expectError(error.Dsv41CheckpointMismatch, dsv41_prefix.restore(m, &base_cp, &prompt20));
            try testing.expectEqual(prompt20.len, st.n);

            {
                const a_s = m.arm(.step);
                defer a_s.end();
                const ls = try dsv41_model.extend(m, &step_tok, .last);
                defer _ = mlx.mlx_array_free(ls);
                rw4_logits = try gpa.dupe(f32, try evalSlice(ls));
            }
            try testing.expect(maxAbsDiff(base_logits, rw4_logits) > 1e-4);

            // Restore W=4 checkpoint on fresh state and reproduce rw4_logits 0-ULP bit-exact!
            dsv41_model.resetState(m);
            try dsv41_prefix.restore(m, &cp4, &prompt20);
            const a_s = m.arm(.step);
            defer a_s.end();
            const ls_restored = try dsv41_model.extend(m, &step_tok, .last);
            defer _ = mlx.mlx_array_free(ls_restored);
            try testing.expectEqualSlices(f32, rw4_logits, try evalSlice(ls_restored));
        }
        defer gpa.free(rw4_logits);

        // Solo reference for cd_on=false + joined batch=2,4 mixed loop_cd parity + verify rollback.
        const rw4_nocd = blk: {
            var req: dsv41_model.Request = .{ .thinking = false };
            defer req.deinit();
            const sc = try dsv41_model.enterForward(m, &req);
            defer sc.endForward();
            m.loop.?.cd_on = false;
            const a_p = m.arm(.prefill);
            const lp = try dsv41_model.extend(m, &prompt20, .last);
            a_p.end();
            _ = mlx.mlx_array_free(lp);
            const a_s = m.arm(.step);
            defer a_s.end();
            const ls = try dsv41_model.extend(m, &step_tok, .last);
            defer _ = mlx.mlx_array_free(ls);
            break :blk try gpa.dupe(f32, try evalSlice(ls));
        };
        defer gpa.free(rw4_nocd);

        const V = m.cfg.vocab;
        var reqs: [4]dsv41_model.Request = .{
            .{ .thinking = true },
            .{ .thinking = false },
            .{ .thinking = true },
            .{ .thinking = false },
        };
        defer for (&reqs) |*r| r.deinit();
        for (&reqs) |*r| {
            const sc = try dsv41_model.enterForward(m, r);
            defer sc.endForward();
            m.loop.?.cd_on = r.thinking;
            const a_p = m.arm(.prefill);
            const lp = try dsv41_model.extend(m, &prompt20, .last);
            a_p.end();
            _ = mlx.mlx_array_free(lp);
        }
        // Test verify + abortVerifyReq on reqs[0] under W=4, then batch=4 joined decode matches solo 0-ULP!
        try dsv41_forward.beginVerifyReq(m, &reqs[0], 3);
        {
            const a_r = m.arm(.rows);
            defer a_r.end();
            const jv = try dsv41_forward.extendRows(m, &.{.{ .request = &reqs[0], .ids = &.{ 83, 89, 97 }, .loop_cd = true }});
            _ = mlx.mlx_array_free(jv);
        }
        dsv41_forward.abortVerifyReq(m, &reqs[0]);
        try testing.expectEqual(prompt20.len, reqs[0].state.?.n);
        {
            const a_r = m.arm(.rows);
            defer a_r.end();
            const j4 = try dsv41_forward.extendRows(m, &.{
                .{ .request = &reqs[0], .ids = &step_tok, .loop_cd = true },
                .{ .request = &reqs[1], .ids = &step_tok, .loop_cd = false },
                .{ .request = &reqs[2], .ids = &step_tok, .loop_cd = true },
                .{ .request = &reqs[3], .ids = &step_tok, .loop_cd = false },
            });
            defer _ = mlx.mlx_array_free(j4);
            const jv = try evalSlice(j4);
            try testing.expectEqualSlices(f32, rw4_logits, jv[0..V]);
            try testing.expectEqualSlices(f32, rw4_nocd, jv[V .. 2 * V]);
            try testing.expectEqualSlices(f32, rw4_logits, jv[2 * V .. 3 * V]);
            try testing.expectEqualSlices(f32, rw4_nocd, jv[3 * V .. 4 * V]);
        }

        // D97 sealed-pool plan execution under SUSHI_LOOP_RING_WINDOW=4: 0 late Metal pipelines, 0 PlanEscape!
        const reach: usize = @min(@as(usize, m.cfg.max_pos), 128);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        const plans = try dsv41_plan.record(m, gpa, reach, 24, 0);
        m.plans = plans;
        try dsv41_plan.makeArena(m, plans);
        try loop_ops.warmLoopPipelines(dsv41_model.stateStream(m), m.act);
        try dsv41_warm.warmKernelsFor(m, .all);

        m.loop.?.cd_on = true;
        dsv41_model.resetState(m);

        const pool_was = core.poolGate();
        const pipelines_sealed = core.pipelines;
        try core.closePool(.refuse);
        defer core.closePool(pool_was) catch {};

        try dsv41_model.reserveNew(m, reach);
        {
            const wide_lg = try dsv41_plan.wide(m, &prompt20, .last, null);
            _ = mlx.mlx_array_free(wide_lg);
        }
        {
            const step_lg = try dsv41_plan.run(m, &step_tok, .last, null);
            defer _ = mlx.mlx_array_free(step_lg);
            try testing.expectEqualSlices(f32, rw4_logits, try evalSlice(step_lg));
        }
        {
            const ver_lg = try dsv41_plan.runVerify(m, &.{ 11, 13, 15 });
            defer _ = mlx.mlx_array_free(ver_lg);
            _ = try evalSlice(ver_lg);
            try dsv41_plan.runFinishVerify(m, 1);
        }
        try testing.expectEqual(pipelines_sealed, core.pipelines);
    }

    // 3. SUSHI_LOOP_RING_WINDOW=12 (> cfg.window=8, < seq=20): caps Lightning Indexer & inherited topk
    //    on q >= 1 to tail 12 tokens while keeping SWA=8 and q=0 full context; batch=2,4 parity bit-exact!
    {
        try testing.expectEqual(@as(c_int, 0), setenv("SUSHI_LOOP_RING_WINDOW", "12", 1));
        defer _ = unsetenv("SUSHI_LOOP_RING_WINDOW");
        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 2, .cd_omega = 0.25 }, true);
        defer srv.deinit();
        const m = srv.model();
        m.serves_rows = true;
        m.route_spec_rebuilds = std.math.maxInt(u32);
        try testing.expectEqual(@as(u32, 12), m.loop.?.ring_window);
        try testing.expectEqual(@as(usize, m.cfg.window), m.extraRingWindow());

        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);

        const rw12_think = blk: {
            var req: dsv41_model.Request = .{ .thinking = true };
            defer req.deinit();
            const sc = try dsv41_model.enterForward(m, &req);
            defer sc.endForward();
            m.loop.?.cd_on = true;
            const a_p = m.arm(.prefill);
            const lp = try dsv41_model.extend(m, &prompt20, .last);
            a_p.end();
            _ = mlx.mlx_array_free(lp);
            const a_s = m.arm(.step);
            defer a_s.end();
            const ls = try dsv41_model.extend(m, &step_tok, .last);
            defer _ = mlx.mlx_array_free(ls);
            break :blk try gpa.dupe(f32, try evalSlice(ls));
        };
        defer gpa.free(rw12_think);
        for (rw12_think) |v| try testing.expect(std.math.isFinite(v));

        const rw12_direct = blk: {
            var req: dsv41_model.Request = .{ .thinking = false };
            defer req.deinit();
            const sc = try dsv41_model.enterForward(m, &req);
            defer sc.endForward();
            m.loop.?.cd_on = false;
            const a_p = m.arm(.prefill);
            const lp = try dsv41_model.extend(m, &prompt20, .last);
            a_p.end();
            _ = mlx.mlx_array_free(lp);
            const a_s = m.arm(.step);
            defer a_s.end();
            const ls = try dsv41_model.extend(m, &step_tok, .last);
            defer _ = mlx.mlx_array_free(ls);
            break :blk try gpa.dupe(f32, try evalSlice(ls));
        };
        defer gpa.free(rw12_direct);

        // Multi-slot joined decode (batch=2) + multi-row verify parity under W=12 windowed indexer!
        const V = m.cfg.vocab;
        var reqs: [2]dsv41_model.Request = .{ .{ .thinking = true }, .{ .thinking = false } };
        defer for (&reqs) |*r| r.deinit();
        for (&reqs) |*r| {
            const sc = try dsv41_model.enterForward(m, r);
            defer sc.endForward();
            m.loop.?.cd_on = r.thinking;
            const a_p = m.arm(.prefill);
            const lp = try dsv41_model.extend(m, &prompt20, .last);
            a_p.end();
            _ = mlx.mlx_array_free(lp);
        }
        try dsv41_forward.beginVerifyReq(m, &reqs[0], 2);
        try dsv41_forward.beginVerifyReq(m, &reqs[1], 2);
        const a_r = m.arm(.rows);
        defer a_r.end();
        const jv = try dsv41_forward.extendRows(m, &.{
            .{ .request = &reqs[0], .ids = &.{ step_tok[0], 89 }, .loop_cd = true },
            .{ .request = &reqs[1], .ids = &.{ step_tok[0], 89 }, .loop_cd = false },
        });
        defer _ = mlx.mlx_array_free(jv);
        const jvv = try evalSlice(jv);
        try testing.expectEqualSlices(f32, rw12_think, jvv[0..V]);
        try testing.expectEqualSlices(f32, rw12_direct, jvv[2 * V .. 3 * V]);
        try dsv41_forward.finishVerifyJoined(m, &.{ &reqs[0], &reqs[1] }, &.{ 0, 0 });
    }

    // 4. SUSHI_LOOP_RING_WINDOW=40 (> wide_ws warm context 32 on DSV41_STQ_TINY, < reach 128):
    //    warmOwnLoopWindow compiles windowed-indexer + inherited-topk + streamed pipelines ahead of seal,
    //    so crossing W=40 in sealed wide/decode/verify produces 0 late Metal pipelines and 0 PlanEscape!
    {
        try testing.expectEqual(@as(c_int, 0), setenv("SUSHI_LOOP_RING_WINDOW", "40", 1));
        defer _ = unsetenv("SUSHI_LOOP_RING_WINDOW");
        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_dir, .depth = 2, .cd_omega = 0.25 }, true);
        defer srv.deinit();
        const m = srv.model();
        m.serves_rows = true;
        m.route_spec_rebuilds = std.math.maxInt(u32);
        try testing.expectEqual(@as(u32, 40), m.loop.?.ring_window);

        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();

        const reach: usize = @min(@as(usize, m.cfg.max_pos), 128);
        var chunk_a: [24]u32 = undefined;
        var chunk_b: [24]u32 = undefined;
        for (&chunk_a, 0..) |*t, i| t.* = @intCast((i * 5 + 3) % m.cfg.vocab);
        for (&chunk_b, 0..) |*t, i| t.* = @intCast((i * 7 + 11) % m.cfg.vocab);

        // Pre-plan reference crossing W=40 (24 + 24 = 48 > 40) + decode step at p0=48.
        const rw40_ref = blk: {
            try dsv41_model.reserveNew(m, reach);
            {
                const a_p = m.arm(.prefill);
                defer a_p.end();
                const l1 = try dsv41_model.extendVision(m, &chunk_a, .last, dsv41_weights.SPAN, null);
                _ = mlx.mlx_array_free(l1);
                const l2 = try dsv41_model.extendVision(m, &chunk_b, .last, dsv41_weights.SPAN, null);
                _ = mlx.mlx_array_free(l2);
            }
            const a_s = m.arm(.step);
            defer a_s.end();
            const ls = try dsv41_model.extend(m, &step_tok, .last);
            defer _ = mlx.mlx_array_free(ls);
            break :blk try gpa.dupe(f32, try evalSlice(ls));
        };
        defer gpa.free(rw40_ref);
        dsv41_model.resetState(m);

        const plans = try dsv41_plan.record(m, gpa, reach, 24, 0);
        m.plans = plans;
        try dsv41_plan.makeArena(m, plans);
        try loop_ops.warmLoopPipelines(dsv41_model.stateStream(m), m.act);
        try dsv41_warm.warmKernelsFor(m, .all);
        // Verify warmOwnLoopWindow restored `lp.ring_window = 40`.
        try testing.expectEqual(@as(u32, 40), m.loop.?.ring_window);
        m.loop.?.cd_on = true;
        dsv41_model.resetState(m);

        const pool_was = core.poolGate();
        const pipelines_sealed = core.pipelines;
        try core.closePool(.refuse);
        defer core.closePool(pool_was) catch {};

        try dsv41_model.reserveNew(m, reach);
        {
            const w1 = try dsv41_plan.wide(m, &chunk_a, .last, null);
            _ = mlx.mlx_array_free(w1);
            const w2 = try dsv41_plan.wide(m, &chunk_b, .last, null);
            _ = mlx.mlx_array_free(w2);
        }
        {
            const step_lg = try dsv41_plan.run(m, &step_tok, .last, null);
            defer _ = mlx.mlx_array_free(step_lg);
            try testing.expectEqualSlices(f32, rw40_ref, try evalSlice(step_lg));
        }
        {
            const ver_lg = try dsv41_plan.runVerify(m, &.{ 11, 13, 15 });
            defer _ = mlx.mlx_array_free(ver_lg);
            _ = try evalSlice(ver_lg);
            try dsv41_plan.runFinishVerify(m, 1);
        }
        try testing.expectEqual(pipelines_sealed, core.pipelines);

        // 5. Concurrent `.anchor` + `.coda` `Selection.takeFor` with `PassFixed` under sealed pool
        //    (`core.closePool(.refuse)`): disjoint `coda_sel_*` owners prevent CoW / PoolClosed / PlanEscape!
        {
            const saved_ce = m.loop.?.meta.core_end;
            const saved_is = m.cfg.index_sources;
            defer {
                m.loop.?.meta.core_end = saved_ce;
                m.cfg.index_sources = saved_is;
            }
            m.loop.?.meta.core_end = 7;
            m.cfg.index_sources &= ~(@as(u64, 1) << 7);
            try testing.expect(m.loop.?.needsCodaSelection(&m.cfg));
            try core.closePool(pool_was);
            try m.makePassFixed(reach);
            try testing.expect(m.loop.?.coda_sel_topk[0] != null);

            const pf = m.pass_fixed.?;
            const s = dsv41_model.stateStream(m);
            var sh = try dsv41_weights.Shared.init(gpa, 1);
            defer sh.deinit(gpa);
            sh.slot = 0;
            sh.topk_ratio[0] = 1;
            const a_vals = [_]i32{ 1, 2, 3, 4 };
            const c_vals = [_]i32{ 5, 6, 7, 8 };
            const a_src = try mlx.newData(&a_vals, &.{ 1, 4 }, .int32);
            defer _ = mlx.mlx_array_free(a_src);
            const c_src = try mlx.newData(&c_vals, &.{ 1, 4 }, .int32);
            defer _ = mlx.mlx_array_free(c_src);
            const cand_a_vals = [_]i32{ 0, 1, 2 };
            const cand_c_vals = [_]i32{ 2, 3, 4 };
            const ca_src = try mlx.newData(&cand_a_vals, &.{ 1, 3 }, .int32);
            defer _ = mlx.mlx_array_free(ca_src);
            const cc_src = try mlx.newData(&cand_c_vals, &.{ 1, 3 }, .int32);
            defer _ = mlx.mlx_array_free(cc_src);

            try core.closePool(.refuse);
            sh.topk[0] = try dsv41_store.storeFixed(&pf.topk[0], a_src, pf.topk_cap, s);
            sh.cand[0] = try dsv41_store.storeFixed(&pf.cand_i32[0], ca_src, pf.cand_i32_cap, s);
            var sel_anchor = try dsv41_model.Selection.takeFor(m, &sh, .anchor);
            defer sel_anchor.deinit(gpa);

            // Simulate q = 0 core updating `sh.topk[0]`/`sh.cand[0]`, then capture `.coda` while `.anchor` is still live!
            _ = mlx.mlx_array_free(sh.topk[0]);
            sh.topk[0] = .{ .ctx = null };
            sh.topk[0] = try dsv41_store.storeFixed(&pf.topk[0], c_src, pf.topk_cap, s);
            _ = mlx.mlx_array_free(sh.cand[0]);
            sh.cand[0] = .{ .ctx = null };
            sh.cand[0] = try dsv41_store.storeFixed(&pf.cand_i32[0], cc_src, pf.cand_i32_cap, s);
            var sel_coda = try dsv41_model.Selection.takeFor(m, &sh, .coda);
            defer sel_coda.deinit(gpa);

            // Restore `.anchor` (q = 1) then `.coda` (post-core) under sealed pool with 0 pool allocations!
            try sel_anchor.put(m, &sh);
            try mlx.check(mlx.mlx_array_eval(sh.topk[0]));
            const got_a = (mlx.mlx_array_data_int32(sh.topk[0]) orelse return error.InvalidDsv41Input)[0..4];
            try testing.expectEqualSlices(i32, &a_vals, got_a);

            try sel_coda.put(m, &sh);
            try mlx.check(mlx.mlx_array_eval(sh.topk[0]));
            const got_c = (mlx.mlx_array_data_int32(sh.topk[0]) orelse return error.InvalidDsv41Input)[0..4];
            try testing.expectEqualSlices(i32, &c_vals, got_c);
        }
    }
}

/// Independent host/FP64 reference matching upstream `vllm_loop/dsv41_loop/math_ops.py:68-73`:
/// `ns = prev / rms(prev)`, `na = anchor / rms(anchor)`, `s_hat = ns * (rms(anchor) / rms(ns))`,
/// `delta = [ns, na] @ a @ b`,
/// `gm_term = tanh(gm) * (delta * (rms(anchor) / rms(delta)))` if `delta_rms_match` (0 when `delta == 0`),
/// else `gm * delta`,
/// `out = anchor + tanh(gs) * (s_hat - anchor) + gm_term`.
fn refEntryHost(
    gpa: std.mem.Allocator,
    anchor: []const f32,
    prev: []const f32,
    e: dsv41_loop.Entry,
    L: usize,
    hc: usize,
    D: usize,
    r: usize,
    delta_rms_match: bool,
) ![]f32 {
    const eps: f64 = 1e-6;
    const out = try gpa.alloc(f32, L * hc * D);
    errdefer gpa.free(out);
    const ns_buf = try gpa.alloc(f64, D);
    defer gpa.free(ns_buf);
    const na_buf = try gpa.alloc(f64, D);
    defer gpa.free(na_buf);
    const mid = try gpa.alloc(f64, r);
    defer gpa.free(mid);
    const delta = try gpa.alloc(f64, D);
    defer gpa.free(delta);

    const d_f: f64 = @floatFromInt(D);
    for (0..L) |row| {
        for (0..hc) |h| {
            const base = (row * hc + h) * D;
            var ss_s: f64 = 0;
            var ss_a: f64 = 0;
            for (0..D) |d| {
                const sv: f64 = prev[base + d];
                const av: f64 = anchor[base + d];
                ss_s += sv * sv;
                ss_a += av * av;
            }
            const rms_s = @sqrt(ss_s / d_f + eps);
            const rms_a = @sqrt(ss_a / d_f + eps);
            var ss_ns: f64 = 0;
            for (0..D) |d| {
                const ns = @as(f64, prev[base + d]) / rms_s;
                const na = @as(f64, anchor[base + d]) / rms_a;
                ns_buf[d] = ns;
                na_buf[d] = na;
                ss_ns += ns * ns;
            }
            const s_scale = rms_a / @sqrt(ss_ns / d_f + eps);

            for (0..r) |k| {
                var acc: f64 = 0;
                for (0..D) |d| acc += ns_buf[d] * @as(f64, e.a[d * r + k]);
                for (0..D) |d| acc += na_buf[d] * @as(f64, e.a[(D + d) * r + k]);
                mid[k] = acc;
            }

            var ss_d: f64 = 0;
            for (0..D) |d| {
                var acc: f64 = 0;
                for (0..r) |k| acc += mid[k] * @as(f64, e.b[k * D + d]);
                delta[d] = acc;
                ss_d += acc * acc;
            }
            const d_scale: f64 = if (delta_rms_match)
                (if (ss_d > 0.0) rms_a / @sqrt(ss_d / d_f + eps) else 0.0)
            else
                1.0;

            for (0..D) |d| {
                const af: f64 = anchor[base + d];
                const s_hat = ns_buf[d] * s_scale;
                const gs_t = std.math.tanh(@as(f64, e.gs[h * D + d]));
                const gm_raw: f64 = e.gm[h * D + d];
                const gm_eff = if (delta_rms_match) std.math.tanh(gm_raw) else gm_raw;
                const val = af + gs_t * (s_hat - af) + gm_eff * (delta[d] * d_scale);
                out[base + d] = @floatCast(val);
            }
        }
    }
    return out;
}

test "dsv41 loop wire: manifest-driven delta_rms_match parity, zero-delta guard, scopeKey/digest isolation, and sealed 0 late pipelines (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const model_dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dsv41_flags = @import("dsv41_flags.zig");

    var base_cfg = try model_parse.parseConfig(io, gpa, model_dir);
    defer base_cfg.deinit(gpa);
    const c = dsv41_config.ofPtr(&base_cfg).?;
    const D: usize = c.dim;
    const hc: usize = c.hc_mult;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // 4 exports sharing the exact same seed & weights:
    //  - absent: `delta_rms_match` omitted from loop.json (legacy default false)
    //  - explicit_false: `"delta_rms_match": false`
    //  - drm_true: `"delta_rms_match": true`
    //  - drm_zero_b: `"delta_rms_match": true` with entry `b == 0` (delta == 0 zero-guard, non-zero gs/gm)
    const dir_absent = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_absent", c, .{
        .passes = 3,
        .delta_rms_match = null,
        .seed = 0xD410,
    });
    defer gpa.free(dir_absent);
    const dir_false = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_false", c, .{
        .passes = 3,
        .delta_rms_match = false,
        .seed = 0xD410,
    });
    defer gpa.free(dir_false);
    const dir_true = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_true", c, .{
        .passes = 3,
        .delta_rms_match = true,
        .seed = 0xD410,
    });
    defer gpa.free(dir_true);
    const dir_zero_b = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_zero_b", c, .{
        .passes = 3,
        .delta_rms_match = true,
        .zero_entry_b = true,
        .seed = 0xD410,
    });
    defer gpa.free(dir_zero_b);

    // 1. Pre-load `probeLoop` stamps `delta_rms_match` and isolates `scopeKey` even for the same spec.dir.
    var probe_false = try model_parse.parseConfig(io, gpa, model_dir);
    defer probe_false.deinit(gpa);
    probe_false.loop.spec = .{ .enabled = true, .dir = dir_false, .depth = 3, .cd_omega_given = true };
    dsv41_flags.probeLoop(io, &probe_false, model_dir, true);
    try testing.expect(probe_false.loop.probed);
    try testing.expect(!probe_false.loop.delta_rms_match);

    var probe_true = try model_parse.parseConfig(io, gpa, model_dir);
    defer probe_true.deinit(gpa);
    probe_true.loop.spec = .{ .enabled = true, .dir = dir_true, .depth = 3, .cd_omega_given = true };
    dsv41_flags.probeLoop(io, &probe_true, model_dir, true);
    try testing.expect(probe_true.loop.probed);
    try testing.expect(probe_true.loop.delta_rms_match);

    // Same spec.dir (baked-style swap): scopeKey MUST differ when only `delta_rms_match` flips.
    var scope_cmp_false = probe_false;
    scope_cmp_false.loop.spec.dir = null;
    var scope_cmp_true = probe_true;
    scope_cmp_true.loop.spec.dir = null;
    try testing.expect(!std.mem.eql(u8, &dsv41_pipelines.scopeKey(&scope_cmp_false), &dsv41_pipelines.scopeKey(&scope_cmp_true)));

    const prompt = [_]u32{ 3, 11, 27, 41 };
    const step_tok = [_]u32{19};

    // 2. Absent vs explicit `delta_rms_match: false` -> identical digest and 0-ULP bit-exact logits.
    var digest_absent: u64 = 0;
    const logits_absent = blk: {
        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = dir_absent, .depth = 3 }, false);
        defer srv.deinit();
        const m = srv.model();
        try testing.expect(!srv.config.loop.delta_rms_match);
        try testing.expect(!m.loop.?.meta.delta_rms_match);
        try testing.expect(!m.loop.?.entries[0].bufs.delta_rms_match);
        digest_absent = m.loop.?.digest;
        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        const l0 = try dsv41_model.extend(m, &prompt, .last);
        _ = mlx.mlx_array_free(l0);
        const l1 = try dsv41_model.extend(m, &step_tok, .last);
        defer _ = mlx.mlx_array_free(l1);
        break :blk try gpa.dupe(f32, try evalSlice(l1));
    };
    defer gpa.free(logits_absent);

    const logits_false = blk: {
        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = dir_false, .depth = 3 }, false);
        defer srv.deinit();
        const m = srv.model();
        try testing.expect(!srv.config.loop.delta_rms_match);
        try testing.expectEqual(digest_absent, m.loop.?.digest);
        probe_false.expert_streaming = srv.config.expert_streaming;
        probe_false.stream_mtp_head = srv.config.stream_mtp_head;
        probe_false.expert_cache_bytes = srv.config.expert_cache_bytes;
        try testing.expectEqualSlices(u8, &dsv41_pipelines.scopeKey(&probe_false), &dsv41_pipelines.scopeKey(&srv.config));
        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        const l0 = try dsv41_model.extend(m, &prompt, .last);
        _ = mlx.mlx_array_free(l0);
        const l1 = try dsv41_model.extend(m, &step_tok, .last);
        defer _ = mlx.mlx_array_free(l1);
        break :blk try gpa.dupe(f32, try evalSlice(l1));
    };
    defer gpa.free(logits_false);
    try testing.expectEqualSlices(f32, logits_absent, logits_false);

    // 3. `delta_rms_match: true`:
    //    - entry parity vs host FP64 reference across L = 1, 4, 36 (both entryApply & entryApplyInto),
    //    - distinct digest & logits vs false on identical weights,
    //    - pre-load vs post-load scopeKey identity,
    //    - warmKernelsFor + dsv41_plan.record + sealed pool & pipelines => 0 late pipelines.
    {
        var ex_true = try dsv41_loop.load(gpa, io, dir_true, dsv41_lora.Geometry.of(c));
        defer ex_true.deinit();
        try testing.expect(ex_true.meta.delta_rms_match);

        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = dir_true, .depth = 3 }, true);
        defer srv.deinit();
        const m = srv.model();
        try testing.expect(srv.config.loop.delta_rms_match);
        try testing.expect(m.loop.?.meta.delta_rms_match);
        try testing.expect(m.loop.?.entries[0].bufs.delta_rms_match);
        try testing.expect(m.loop.?.digest != digest_absent);
        // Verify pre-load `probeLoop` and post-load `srv.config` share the exact same `scopeKey`
        // (matching `expert_cache_bytes`/`stream_mtp_head` flags from TinyServed).
        probe_true.expert_streaming = srv.config.expert_streaming;
        probe_true.stream_mtp_head = srv.config.stream_mtp_head;
        probe_true.expert_cache_bytes = srv.config.expert_cache_bytes;
        try testing.expectEqualSlices(u8, &dsv41_pipelines.scopeKey(&probe_true), &dsv41_pipelines.scopeKey(&srv.config));

        const s = dsv41_model.stateStream(m);
        const act_tol: f32 = if (m.act == .float32) 1e-4 else 2e-2;
        for ([_]usize{ 1, 4, 36 }) |L| {
            const n_elems = L * hc * D;
            const a_host = try gpa.alloc(f32, n_elems);
            defer gpa.free(a_host);
            const p_host = try gpa.alloc(f32, n_elems);
            defer gpa.free(p_host);
            fillDet(a_host, 0xA100 + L, 1.25);
            fillDet(p_host, 0xB200 + L, 1.25);

            const host_scope = mlx.engine.enter(s);
            defer host_scope.end();
            const a_f32 = try mlx.newData(a_host.ptr, &.{ @intCast(L), @intCast(hc), @intCast(D) }, .float32);
            defer _ = mlx.mlx_array_free(a_f32);
            const p_f32 = try mlx.newData(p_host.ptr, &.{ @intCast(L), @intCast(hc), @intCast(D) }, .float32);
            defer _ = mlx.mlx_array_free(p_f32);
            var a_act = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(a_act);
            var p_act = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(p_act);
            try mlx.check(mlx.mlx_astype(&a_act, a_f32, m.act, s));
            try mlx.check(mlx.mlx_astype(&p_act, p_f32, m.act, s));

            // Round inputs to `m.act` before passing into FP64 reference so reference sees exact kernel inputs.
            var a_rt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(a_rt);
            var p_rt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(p_rt);
            try mlx.check(mlx.mlx_astype(&a_rt, a_act, .float32, s));
            try mlx.check(mlx.mlx_astype(&p_rt, p_act, .float32, s));
            const a_in = try evalSlice(a_rt);
            const p_in = try evalSlice(p_rt);

            const ref_out = try refEntryHost(gpa, a_in, p_in, ex_true.entries[0], L, hc, D, ex_true.meta.entry_rank, true);
            defer gpa.free(ref_out);

            const got_act = try loop_ops.entryApply(s, a_act, p_act, m.loop.?.entries[0].bufs);
            defer _ = mlx.mlx_array_free(got_act);
            var got_f32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_f32);
            try mlx.check(mlx.mlx_astype(&got_f32, got_act, .float32, s));
            const got_vals = try evalSlice(got_f32);
            for (got_vals) |v| try testing.expect(std.math.isFinite(v));
            try testing.expect(maxAbsDiff(ref_out, got_vals) <= act_tol);

            // `entryApplyInto` (in-place over sole prev buffer) must be 0-ULP bit-exact to `entryApply`.
            var p_inplace = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(p_inplace);
            try mlx.check(mlx.mlx_astype(&p_inplace, p_f32, m.act, s));
            try mlx.check(mlx.mlx_array_eval(p_inplace));
            try testing.expect(try loop_ops.entryApplyInto(s, p_inplace, a_act, p_inplace, m.loop.?.entries[0].bufs));
            var ip_f32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ip_f32);
            try mlx.check(mlx.mlx_astype(&ip_f32, p_inplace, .float32, s));
            try testing.expectEqualSlices(f32, got_vals, try evalSlice(ip_f32));
        }

        // End-to-end forward logits under `delta_rms_match = true` must be finite and distinct from `false`.
        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();

        const logits_true = blk: {
            const l0 = try dsv41_model.extend(m, &prompt, .last);
            _ = mlx.mlx_array_free(l0);
            const l1 = try dsv41_model.extend(m, &step_tok, .last);
            defer _ = mlx.mlx_array_free(l1);
            break :blk try gpa.dupe(f32, try evalSlice(l1));
        };
        defer gpa.free(logits_true);
        for (logits_true) |v| try testing.expect(std.math.isFinite(v));
        try testing.expect(maxAbsDiff(logits_true, logits_false) > 1e-4);

        // Sealed-pool + sealed-pipelines verification (L=36 wide prefill, L=1 decode, L=3 verify -> 0 late pipelines).
        dsv41_model.resetState(m);
        const reach: usize = @min(@as(usize, m.cfg.max_pos), 128);
        const wide_n: usize = @min(@as(usize, 36), reach -| 8);
        const wide_ids = try gpa.alloc(u32, wide_n);
        defer gpa.free(wide_ids);
        for (wide_ids, 0..) |*t, i| t.* = @intCast((i * 5 + 3) % m.cfg.vocab);

        const sealed_ref = blk: {
            try dsv41_model.reserveNew(m, reach);
            {
                const a_p = m.arm(.prefill);
                defer a_p.end();
                const lw = try dsv41_model.extendVision(m, wide_ids, .last, dsv41_weights.SPAN, null);
                _ = mlx.mlx_array_free(lw);
            }
            const a_s = m.arm(.step);
            defer a_s.end();
            const ls = try dsv41_model.extend(m, &step_tok, .last);
            defer _ = mlx.mlx_array_free(ls);
            break :blk try gpa.dupe(f32, try evalSlice(ls));
        };
        defer gpa.free(sealed_ref);
        dsv41_model.resetState(m);

        const plans = try dsv41_plan.record(m, gpa, reach, wide_n, 0);
        m.plans = plans;
        try dsv41_plan.makeArena(m, plans);
        try dsv41_warm.warmKernelsFor(m, .all);
        dsv41_model.resetState(m);

        const pool_was = core.poolGate();
        const late_before = mlx.engine.latePipelines();
        const pipelines_before = core.pipelines;
        mlx.engine.seal(true);
        defer mlx.engine.seal(false);
        try core.closePool(.refuse);
        defer core.closePool(pool_was) catch {};

        try dsv41_model.reserveNew(m, reach);
        {
            const lw = try dsv41_plan.wide(m, wide_ids, .last, null);
            _ = mlx.mlx_array_free(lw);
        }
        {
            const ls = try dsv41_plan.run(m, &step_tok, .last, null);
            defer _ = mlx.mlx_array_free(ls);
            try testing.expectEqualSlices(f32, sealed_ref, try evalSlice(ls));
        }
        {
            const lv = try dsv41_plan.runVerify(m, &.{ 11, 13, 15 });
            defer _ = mlx.mlx_array_free(lv);
            const v_vals = try evalSlice(lv);
            for (v_vals) |v| try testing.expect(std.math.isFinite(v));
            try dsv41_plan.runFinishVerify(m, 1);
        }
        try testing.expectEqual(late_before, mlx.engine.latePipelines());
        try testing.expectEqual(pipelines_before, core.pipelines);
    }

    // 4. Zero-delta guard (`delta == 0` via `b == 0` with non-zero `gs`/`gm` and `delta_rms_match = true`):
    //    must yield zero NaNs/Infs and match `anchor + tanh(gs) * (s_hat - anchor)` cleanly.
    {
        var ex_zb = try dsv41_loop.load(gpa, io, dir_zero_b, dsv41_lora.Geometry.of(c));
        defer ex_zb.deinit();
        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = dir_zero_b, .depth = 3 }, false);
        defer srv.deinit();
        const m = srv.model();
        const s = dsv41_model.stateStream(m);
        const L: usize = 2;
        const a_host = try gpa.alloc(f32, L * hc * D);
        defer gpa.free(a_host);
        const p_host = try gpa.alloc(f32, L * hc * D);
        defer gpa.free(p_host);
        fillDet(a_host, 0xC300, 1.0);
        fillDet(p_host, 0xD400, 1.0);

        const host_scope = mlx.engine.enter(s);
        defer host_scope.end();
        const a_f32 = try mlx.newData(a_host.ptr, &.{ L, @intCast(hc), @intCast(D) }, .float32);
        defer _ = mlx.mlx_array_free(a_f32);
        const p_f32 = try mlx.newData(p_host.ptr, &.{ L, @intCast(hc), @intCast(D) }, .float32);
        defer _ = mlx.mlx_array_free(p_f32);
        var a_act = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(a_act);
        var p_act = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(p_act);
        try mlx.check(mlx.mlx_astype(&a_act, a_f32, m.act, s));
        try mlx.check(mlx.mlx_astype(&p_act, p_f32, m.act, s));

        var a_rt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(a_rt);
        var p_rt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(p_rt);
        try mlx.check(mlx.mlx_astype(&a_rt, a_act, .float32, s));
        try mlx.check(mlx.mlx_astype(&p_rt, p_act, .float32, s));
        const ref_out = try refEntryHost(gpa, try evalSlice(a_rt), try evalSlice(p_rt), ex_zb.entries[0], L, hc, D, ex_zb.meta.entry_rank, true);
        defer gpa.free(ref_out);

        const got_act = try loop_ops.entryApply(s, a_act, p_act, m.loop.?.entries[0].bufs);
        defer _ = mlx.mlx_array_free(got_act);
        var got_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(got_f32);
        try mlx.check(mlx.mlx_astype(&got_f32, got_act, .float32, s));
        const got_vals = try evalSlice(got_f32);
        for (got_vals) |v| try testing.expect(std.math.isFinite(v));
        const act_tol: f32 = if (m.act == .float32) 1e-4 else 2e-2;
        try testing.expect(maxAbsDiff(ref_out, got_vals) <= act_tol);
    }
}

test "dsv41 loop wire: calibrated LDLQ fold-dspark produces verified folded_dspark.safetensors, swaps cleanly on --loop T>1 with 0 leaks, leaves T=1 stock untouched, and honors SUSHI_LOOP_DSPARK_OFF=1 / hash mismatch fallback (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const dspark_fold = @import("sushi_bento").dsv41_dspark_fold;
    const enc_pack = @import("sushi_bento").pack;

    _ = unsetenv("SUSHI_LOOP_LIVE");
    _ = unsetenv("SUSHI_LOOP_DSPARK_OFF");
    defer _ = unsetenv("SUSHI_LOOP_LIVE");
    defer _ = unsetenv("SUSHI_LOOP_DSPARK_OFF");

    const dcfg = try dsv41_config.readFile(io, gpa, dir);
    if (dcfg.n_mtp == 0 or dcfg.dspark.block == 0) return error.SkipZigTest;
    const geom = dsv41_lora.Geometry.of(&dcfg);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const exp_path = try writeSyntheticLoopExport(gpa, io, tmp.dir, "loop_dspark_e2e", &dcfg, .{
        .core = .{ 6, 7 },
        .coda_layers = &.{7},
        .passes = 3,
        .lora_rank = 4,
        .lora_alpha = 2.0,
        .round = .trainer,
        .seed = 0xD5A0,
    });
    defer gpa.free(exp_path);

    // 1. Build synthetic dspark_lora.safetensors + dspark_markov.safetensors + mixed F64/F32 grams.safetensors.
    try tmp.dir.createDirPath(io, "dspark_adapter");
    var ad_dir = try tmp.dir.openDir(io, "dspark_adapter", .{});
    defer ad_dir.close(io);
    const rank: usize = 4;
    const main_in: usize = @as(usize, dcfg.dspark.n_targets) * geom.dim;
    var seed: u64 = 0xD5A1;
    {
        var lb = enc_pack.ShardBuilder.init(gpa);
        defer lb.deinit();

        const addPair = struct {
            fn put(alloc: std.mem.Allocator, b: *enc_pack.ShardBuilder, pfx: []const u8, in_d: usize, out_d: usize, r: usize, s: *u64) !void {
                const a_d = try alloc.alloc(f32, in_d * r);
                defer alloc.free(a_d);
                const b_d = try alloc.alloc(f32, r * out_d);
                defer alloc.free(b_d);
                s.* +%= 0x9E37_79B9;
                fillDet(a_d, s.*, 0.15);
                s.* +%= 0x85EB_CA6B;
                fillDet(b_d, s.*, 0.15);
                var ka: [160]u8 = undefined;
                var kb: [160]u8 = undefined;
                try b.add(try std.fmt.bufPrint(&ka, "{s}.lora_a", .{pfx}), "F32", &.{ in_d, r }, std.mem.sliceAsBytes(a_d));
                try b.add(try std.fmt.bufPrint(&kb, "{s}.lora_b", .{pfx}), "F32", &.{ r, out_d }, std.mem.sliceAsBytes(b_d));
            }
        }.put;

        try addPair(gpa, &lb, "mtp.0.main_proj", main_in, geom.dim, rank, &seed);
        for (0..dcfg.n_mtp) |si| {
            var pb: [128]u8 = undefined;
            try addPair(gpa, &lb, try std.fmt.bufPrint(&pb, "mtp.{d}.attn.linears.wq_a", .{si}), geom.dim, geom.q_lora, rank, &seed);
            try addPair(gpa, &lb, try std.fmt.bufPrint(&pb, "mtp.{d}.attn.linears.wq_b", .{si}), geom.q_lora, geom.q_out, rank, &seed);
            try addPair(gpa, &lb, try std.fmt.bufPrint(&pb, "mtp.{d}.attn.linears.wkv", .{si}), geom.dim, geom.kv_out, rank, &seed);
            try addPair(gpa, &lb, try std.fmt.bufPrint(&pb, "mtp.{d}.attn.linears.wo_b", .{si}), geom.o_in, geom.dim, rank, &seed);
            for (0..geom.o_groups) |g| {
                try addPair(gpa, &lb, try std.fmt.bufPrint(&pb, "mtp.{d}.attn.linears.wo_a.g{d}", .{ si, g }), geom.gin, geom.o_lora, rank, &seed);
            }
            try addPair(gpa, &lb, try std.fmt.bufPrint(&pb, "mtp.{d}.ffn.shared_experts.w1", .{si}), geom.dim, geom.inter, rank, &seed);
            try addPair(gpa, &lb, try std.fmt.bufPrint(&pb, "mtp.{d}.ffn.shared_experts.w3", .{si}), geom.dim, geom.inter, rank, &seed);
            try addPair(gpa, &lb, try std.fmt.bufPrint(&pb, "mtp.{d}.ffn.shared_experts.w2", .{si}), geom.inter, geom.dim, rank, &seed);
        }
        try lb.flush(io, ad_dir, dspark_fold.lora_filename, &.{
            .{ "format", dspark_fold.lora_adapter_format },
            .{ "rank", "4" },
            .{ "alpha", "8.0" },
            .{ "scale", "2.0" },
        });
    }
    // Optional merged Markov head [vocab, rank] BF16 on final stage (n_mtp - 1)
    {
        var mb = enc_pack.ShardBuilder.init(gpa);
        defer mb.deinit();
        const mk_n: usize = @as(usize, dcfg.vocab) * dcfg.dspark.rank;
        const me = try gpa.alloc(u16, mk_n);
        defer gpa.free(me);
        const mh = try gpa.alloc(u16, mk_n);
        defer gpa.free(mh);
        for (me, mh, 0..) |*ev, *hv, i| {
            // Distinct BF16 values (~0.25 / ~-0.125 pattern) so merged markov visibly shifts draft logits.
            ev.* = if (i % 2 == 0) 0x3E80 else 0xBE00;
            hv.* = if (i % 3 == 0) 0x3E00 else 0xBE80;
        }
        var ke: [96]u8 = undefined;
        var kh: [96]u8 = undefined;
        const last = dcfg.n_mtp - 1;
        try mb.add(try std.fmt.bufPrint(&ke, "mtp.{d}.markov_head.embed.weight", .{last}), "BF16", &.{ dcfg.vocab, dcfg.dspark.rank }, std.mem.sliceAsBytes(me));
        try mb.add(try std.fmt.bufPrint(&kh, "mtp.{d}.markov_head.head.weight", .{last}), "BF16", &.{ dcfg.vocab, dcfg.dspark.rank }, std.mem.sliceAsBytes(mh));
        try mb.flush(io, ad_dir, dspark_fold.markov_filename, &.{
            .{ "format", "sushi-dsv41-dspark-markov-v1" },
            .{ "mode", "lora" },
        });
    }
    // Mixed F64 + F32 Grams (intentionally omit shared_act to exercise identity fallback cleanly).
    const grams_path = blk: {
        var gb = enc_pack.ShardBuilder.init(gpa);
        defer gb.deinit();
        const diag64 = try gpa.alloc(f64, geom.dim * geom.dim);
        defer gpa.free(diag64);
        @memset(diag64, 0);
        for (0..geom.dim) |i| diag64[i * geom.dim + i] = 10.0 + @as(f64, @floatFromInt(i % 7));
        const diag32 = try gpa.alloc(f32, geom.q_lora * geom.q_lora);
        defer gpa.free(diag32);
        @memset(diag32, 0);
        for (0..geom.q_lora) |i| diag32[i * geom.q_lora + i] = 4.0 + @as(f32, @floatFromInt(i % 5));
        for (0..dcfg.n_mtp) |si| {
            var k1: [96]u8 = undefined;
            var k2: [96]u8 = undefined;
            try gb.add(try std.fmt.bufPrint(&k1, "mtp.{d}.attn_in.gram", .{si}), "F64", &.{ geom.dim, geom.dim }, std.mem.sliceAsBytes(diag64));
            try gb.add(try std.fmt.bufPrint(&k2, "mtp.{d}.q_lora.gram", .{si}), "F32", &.{ geom.q_lora, geom.q_lora }, std.mem.sliceAsBytes(diag32));
        }
        try gb.flush(io, tmp.dir, "dspark_grams.safetensors", &.{});
        break :blk try tmp.dir.realPathFileAlloc(io, "dspark_grams.safetensors", gpa);
    };
    defer gpa.free(grams_path);

    const adapter_path = try tmp.dir.realPathFileAlloc(io, "dspark_adapter", gpa);
    defer gpa.free(adapter_path);

    const prompt = [_]u32{ 3, 11, 19, 27, 35, 43, 51, 59, 67, 75, 83, 91 };
    const t1: u32 = 17;

    // 2. Capture stock looped DSpark baseline BEFORE folded_dspark.safetensors exists.
    var stock_loop_owned_len: usize = 0;
    var stock_loop_audit: @import("../owned_weights.zig").Audit = .{};
    var stock_loop_digest: u64 = 0;
    var stock_loop_env_key: [32]u8 = undefined;
    var stock_loop_prefix_key: []u8 = undefined;
    var stock_loop_draft_logits: []f32 = undefined;
    {
        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_path, .depth = 3 }, true);
        defer srv.deinit();
        const m = srv.model();
        const lp = m.loop.?;
        try testing.expect(!lp.folded_dspark_active);
        try testing.expectEqual(@as(u32, 0), lp.folded_dspark_rate_n);
        try testing.expectEqual(@as(u32, 0), srv.config.loop.folded_dspark_rate_n);
        stock_loop_owned_len = m.owned.items.len;
        stock_loop_audit = try dsv41_model.memoryAudit(m);
        stock_loop_digest = lp.digest;
        const mk = @import("../pipeline_manifest.zig").Key{ .build = @splat('a'), .scope = @splat('b') };
        stock_loop_env_key = dsv41_plan.envelopeKeyFor(mk, m, null, 128, 32, 1, false, false, 0, false);
        stock_loop_prefix_key = (try dsv41_prefix.diskLayoutKey(gpa, &srv.config, dir, &srv.xfm)).?;

        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        const lg = try dsv41_model.extend(m, &prompt, .last);
        _ = mlx.mlx_array_free(lg);
        var dr = try dsv41_forward.draft(m, t1, true);
        defer dr.deinit();
        stock_loop_draft_logits = try gpa.dupe(f32, dr.logits);
    }
    defer gpa.free(stock_loop_prefix_key);
    defer gpa.free(stock_loop_draft_logits);

    // 3. Run real calibrated LDLQ fold-dspark encoder -> writes `<exp_path>/folded_dspark.safetensors`.
    const summary = try dspark_fold.run(gpa, io, .{
        .pack_dir = dir,
        .adapter_dir = adapter_path,
        .loop_dir = exp_path,
        .grams_path = grams_path,
        .rate = .{ .n = 80 },
    }, null);
    try testing.expectEqual(@as(usize, dcfg.n_mtp), summary.n_mtp);
    try testing.expectEqual(@as(usize, 1 + dcfg.n_mtp * 8), summary.matrices_quantized);
    try testing.expect(summary.lora_pairs_applied > 0);
    try testing.expect(summary.has_markov);
    try testing.expect(summary.used_grams);
    try testing.expect(summary.identity_grams > 0);
    try testing.expectEqual(@as(u32, 80), summary.rate_n);
    try testing.expect(summary.out_bytes > 0);

    // 4. Stock T=1 (--loop off) MUST stay 100% untouched even with folded_dspark.safetensors present.
    {
        var srv = try TinyServed.open(gpa, .{}, true);
        defer srv.deinit();
        const m = srv.model();
        try testing.expect(m.loop == null);
        try testing.expectEqual(@as(u32, 0), srv.config.loop.folded_dspark_rate_n);
        try testing.expect(m.widthExact());
    }

    // 5. Open served model on --loop T=3 with DSpark on: verify folded_dspark swaps cleanly, 0 leaked arrays,
    //    memoryAudit/widthExact sound, pre-load probeLoop scopeKey matches post-load, and draft logits change cleanly.
    {
        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_path, .depth = 3 }, true);
        defer srv.deinit();
        const m = srv.model();
        const lp = m.loop.?;
        try testing.expect(lp.folded_dspark_active);
        try testing.expect(lp.folded_dspark_has_markov);
        try testing.expectEqual(@as(u32, 80), lp.folded_dspark_rate_n);
        try testing.expect(lp.folded_dspark_digest != 0);
        try testing.expectEqual(@as(u32, 80), srv.config.loop.folded_dspark_rate_n);
        try testing.expect(lp.digest != stock_loop_digest);

        // Zero leaked weight arrays and zero new pool/MLX allocations: every folded DSpark array
        // lives in sushi's owned weight regions, matching the stock looped baseline 1:1.
        try testing.expectEqual(stock_loop_owned_len, m.owned.items.len);
        try testing.expect(m.widthExactLinears());
        try testing.expect(m.widthExact());
        const audit = try dsv41_model.memoryAudit(m);
        try testing.expectEqual(stock_loop_audit.pool_arrays, audit.pool_arrays);
        try testing.expectEqual(stock_loop_audit.mlx_arrays, audit.mlx_arrays);
        try testing.expectEqual(stock_loop_audit.owned_arrays, audit.owned_arrays);
        try testing.expect(audit.owned_arrays > 0);

        // Pre-load `probeLoop` runs BEFORE `stream_mtp_head` is resolved in production (`model_load.zig`,
        // `memory_bill.zig`, `model_lifecycle.zig`, `cli_serve.zig`), so verify it still probes
        // `folded_dspark_rate_n = 80` when `stream_mtp_head == false`, then matches post-load `scopeKey`
        // once `stream_mtp_head` is enabled, and preserves `--no-mtp` parity when `stream_mtp_head == false`.
        var pre_cfg = srv.config;
        pre_cfg.stream_mtp_head = false;
        pre_cfg.loop = .{ .spec = .{ .enabled = true, .dir = exp_path, .depth = 3, .cd_omega_given = true } };
        @import("dsv41_flags.zig").probeLoop(io, &pre_cfg, dir, true);
        try testing.expectEqual(@as(u32, 80), pre_cfg.loop.folded_dspark_rate_n);
        var no_mtp_post = pre_cfg;
        no_mtp_post.loop.folded_dspark_rate_n = 0;
        try testing.expectEqualSlices(u8, &dsv41_pipelines.scopeKey(&pre_cfg), &dsv41_pipelines.scopeKey(&no_mtp_post));
        pre_cfg.stream_mtp_head = true;
        try testing.expectEqualSlices(u8, &dsv41_pipelines.scopeKey(&pre_cfg), &dsv41_pipelines.scopeKey(&srv.config));

        // Prefix-cache key and sealed plan envelope key isolate folded DSpark from stock DSpark.
        const mk = @import("../pipeline_manifest.zig").Key{ .build = @splat('a'), .scope = @splat('b') };
        const fold_env_key = dsv41_plan.envelopeKeyFor(mk, m, null, 128, 32, 1, false, false, 0, false);
        try testing.expect(!std.mem.eql(u8, &stock_loop_env_key, &fold_env_key));
        const fold_prefix_key = (try dsv41_prefix.diskLayoutKey(gpa, &srv.config, dir, &srv.xfm)).?;
        defer gpa.free(fold_prefix_key);
        try testing.expect(!std.mem.eql(u8, stock_loop_prefix_key, fold_prefix_key));

        // Run a real draft pass with folded DSpark + merged Markov head and check finite, shifted logits.
        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        const lg = try dsv41_model.extend(m, &prompt, .last);
        _ = mlx.mlx_array_free(lg);
        var dr = try dsv41_forward.draft(m, t1, true);
        defer dr.deinit();
        for (dr.logits) |v| try testing.expect(std.math.isFinite(v));
        for (dr.conf) |v| try testing.expect(std.math.isFinite(v));
        try testing.expect(maxAbsDiff(stock_loop_draft_logits, dr.logits) > 1e-3);
    }

    // 6. SUSHI_LOOP_DSPARK_OFF=1 bypasses folded_dspark.safetensors and reproduces stock looped DSpark 0-ULP bit-exact.
    {
        try testing.expectEqual(@as(c_int, 0), setenv("SUSHI_LOOP_DSPARK_OFF", "1", 1));
        defer _ = unsetenv("SUSHI_LOOP_DSPARK_OFF");

        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_path, .depth = 3 }, true);
        defer srv.deinit();
        const m = srv.model();
        const lp = m.loop.?;
        try testing.expect(!lp.folded_dspark_active);
        try testing.expectEqual(@as(u32, 0), lp.folded_dspark_rate_n);
        try testing.expectEqual(stock_loop_digest, lp.digest);

        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        const lg = try dsv41_model.extend(m, &prompt, .last);
        _ = mlx.mlx_array_free(lg);
        var dr = try dsv41_forward.draft(m, t1, true);
        defer dr.deinit();
        try testing.expectEqualSlices(f32, stock_loop_draft_logits, dr.logits);
    }

    // 7. Corrupting base_dspark_sha256 falls back cleanly to stock DSpark without crashing.
    {
        const fd_path = try std.fs.path.join(gpa, &.{ exp_path, dsv41_loop.folded_dspark_filename });
        defer gpa.free(fd_path);
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, fd_path, gpa, .limited(64 << 20));
        defer gpa.free(raw);
        const needle = "\"base_dspark_sha256\":\"";
        const idx = std.mem.indexOf(u8, raw, needle) orelse return error.TestUnexpectedResult;
        const pos = idx + needle.len;
        raw[pos] = if (raw[pos] == '0') '1' else '0';
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = fd_path, .data = raw });

        var srv = try TinyServed.open(gpa, .{ .enabled = true, .dir = exp_path, .depth = 3 }, true);
        defer srv.deinit();
        const m = srv.model();
        const lp = m.loop.?;
        try testing.expect(!lp.folded_dspark_active);
        try testing.expectEqual(@as(u32, 0), lp.folded_dspark_rate_n);
        try testing.expectEqual(stock_loop_digest, lp.digest);

        const own = dsv41_model.ownBegin(m);
        defer dsv41_model.ownEnd(m, own);
        const lent = dsv41_model.lendOwn(m);
        defer lent.end();
        const lg = try dsv41_model.extend(m, &prompt, .last);
        _ = mlx.mlx_array_free(lg);
        var dr = try dsv41_forward.draft(m, t1, true);
        defer dr.deinit();
        try testing.expectEqualSlices(f32, stock_loop_draft_logits, dr.logits);
    }
}
