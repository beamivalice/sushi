//! GPU parity and integration tests for Qwen3.8-Flash-Next Cooler-native looped reasoning
//! (`src/qwen4/qwen4_loop.zig`, `src/qwen4/qwen4_loop_rt.zig`, `src/tensor/loop_ops.zig`).
//! Uses tiny synthetic in-test adapters (zero binary blobs) on `QWEN4_STQ_TINY`.

const std = @import("std");
const testing = std.testing;
const mlx = @import("../mlx.zig");
const tensor_core = @import("../tensor/core.zig");
const loop_ops = @import("../tensor/loop_ops.zig");
const loop_spec = @import("../loop_spec.zig");
const model_mod = @import("../model.zig");
const trunk_mod = @import("../trunk.zig");
const arch_handle = @import("../arch/handle.zig");
const arch_sched = @import("../arch/sched.zig");
const prefix_arch = @import("../arch/prefix.zig");
const pc = @import("../prefix_cache.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const contract = @import("../cooler_contract_test.zig");
const test_support = @import("../test_support.zig");
const qwen4_loop = @import("qwen4_loop.zig");
const qwen4_state = @import("qwen4_state.zig");
const qwen4_loop_rt = @import("qwen4_loop_rt.zig");
const qwen4_forward = @import("qwen4_forward.zig");
const qwen4_plan = @import("qwen4_plan.zig");
const qwen4_prefix = @import("qwen4_prefix.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const qwen4_sched = @import("qwen4_sched.zig");
const expectError = @import("../test_expect.zig").expectError;
const Slot = @import("qwen4_test_support.zig").Qwen4TestSlot;

const io = std.Io.Threaded.global_single_threaded.io();

fn bf16FromF32(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const round = bits + 0x7FFF + ((bits >> 16) & 1);
    return @truncate(round >> 16);
}

fn f32FromBf16(w: u16) f32 {
    return @bitCast(@as(u32, w) << 16);
}

fn f16FromF32(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn f32FromF16(w: u16) f32 {
    return @floatCast(@as(f16, @bitCast(w)));
}

fn wordFromF32(wdt: qwen4_loop.WeightDtype, v: f32) u16 {
    return switch (wdt) {
        .bfloat16 => bf16FromF32(v),
        .float16 => f16FromF32(v),
    };
}

fn f32FromWord(wdt: qwen4_loop.WeightDtype, w: u16) f32 {
    return switch (wdt) {
        .bfloat16 => f32FromBf16(w),
        .float16 => f32FromF16(w),
    };
}

fn nextUnit(rng: *std.Random.SplitMix64, scale: f32) f32 {
    const u = rng.next();
    const frac: f32 = @as(f32, @floatFromInt(u & 0xFFFF)) / 65536.0;
    return (frac * 2.0 - 1.0) * scale;
}

fn patternedF32Bytes(gpa: std.mem.Allocator, n: usize, rng: *std.Random.SplitMix64, base: f32, scale: f32) ![]u8 {
    const out = try gpa.alloc(u8, n * 4);
    for (0..n) |i| {
        const v: f32 = base + nextUnit(rng, scale);
        std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(v), .little);
    }
    return out;
}

fn patternedWordBytes(gpa: std.mem.Allocator, n: usize, wdt: qwen4_loop.WeightDtype, rng: *std.Random.SplitMix64, scale: f32) ![]u8 {
    const out = try gpa.alloc(u8, n * 2);
    for (0..n) |i| {
        const w = wordFromF32(wdt, nextUnit(rng, scale));
        std.mem.writeInt(u16, out[i * 2 ..][0..2], w, .little);
    }
    return out;
}

fn zeroWordBytes(gpa: std.mem.Allocator, n: usize) ![]u8 {
    const out = try gpa.alloc(u8, n * 2);
    @memset(out, 0);
    return out;
}

const SyntheticOpts = struct {
    seed: u64 = 0x51A5_7001,
    num_passes: u32 = 2,
    core_start: u32 = 3,
    core_end: u32 = 6,
    mixer_layers: []const u32 = &.{ 3, 4, 5 },
    mixer_source: qwen4_loop.MixerSource = .core_exit,
    s_hat_mode: qwen4_loop.SHatMode = .mul_ref_rms,
    coda_lora_layers: u32 = 2,
    coda_has_gate_lora: bool = true,
    zero_router_lora: bool = false,
    cd_omega: f32 = 0.25,
    cd_ref: loop_spec.CdRef = .prev,
    cd_rms_mode: qwen4_loop.CdRmsMode = .global,
    has_dflash_bridges: bool = true,
    delta_rms_match: bool = false,
    sushi_compat: bool = false,
    emit_tanh_keys: bool = false,
    zero_loras: bool = false,
    zero_proj_b: bool = false,
    wdt: qwen4_loop.WeightDtype = .bfloat16,
    rank_entry: usize = 4,
    rank_mixer: usize = 4,
    rank_lora: usize = 2,
};

fn geomOfConfig(cfg: *const model_mod.ModelConfig) qwen4_loop.Geometry {
    return .{
        .layers = cfg.num_hidden_layers,
        .full_attention_interval = cfg.full_attention_interval,
        .hidden_size = cfg.hidden_size,
        .hc_count = cfg.hc_count,
        .num_attention_heads = cfg.num_attention_heads,
        .num_key_value_heads = cfg.num_key_value_heads,
        .head_dim = cfg.head_dim,
        .linear_num_key_heads = cfg.linear_num_key_heads,
        .linear_num_value_heads = cfg.linear_num_value_heads,
        .linear_key_head_dim = cfg.linear_key_head_dim,
        .linear_value_head_dim = cfg.linear_value_head_dim,
        .num_experts = cfg.num_experts,
        .shared_expert_intermediate_size = cfg.shared_expert_intermediate_size,
    };
}

fn writeSyntheticAdapterDir(
    gpa: std.mem.Allocator,
    dir: std.Io.Dir,
    sub: []const u8,
    geom: qwen4_loop.Geometry,
    opts: SyntheticOpts,
) ![]u8 {
    try dir.createDirPath(io, sub);
    var sub_dir = try dir.openDir(io, sub, .{});
    defer sub_dir.close(io);

    var rng = std.Random.SplitMix64.init(opts.seed);
    var owned_names = std.ArrayList([]u8).empty;
    defer {
        for (owned_names.items) |s| gpa.free(s);
        owned_names.deinit(gpa);
    }
    var owned_bufs = std.ArrayList([]u8).empty;
    defer {
        for (owned_bufs.items) |b| gpa.free(b);
        owned_bufs.deinit(gpa);
    }
    var owned_shapes = std.ArrayList([2]usize).empty;
    defer owned_shapes.deinit(gpa);
    var tensors = std.ArrayList(qwen4_loop.TestTensor).empty;
    defer tensors.deinit(gpa);

    const addF32 = struct {
        fn f(g: std.mem.Allocator, names: *std.ArrayList([]u8), bufs: *std.ArrayList([]u8), shapes: *std.ArrayList([2]usize), ts: *std.ArrayList(qwen4_loop.TestTensor), r: *std.Random.SplitMix64, name: []const u8, d0: usize, d1: usize, base: f32, scale: f32) !void {
            const n = try g.dupe(u8, name);
            try names.append(g, n);
            const b = try patternedF32Bytes(g, d0 * d1, r, base, scale);
            try bufs.append(g, b);
            try shapes.append(g, .{ d0, d1 });
            try ts.append(g, .{ .name = n, .dtype = "F32", .shape = &.{ d0, d1 }, .bytes = b });
        }
    }.f;

    const addW = struct {
        fn f(g: std.mem.Allocator, names: *std.ArrayList([]u8), bufs: *std.ArrayList([]u8), shapes: *std.ArrayList([2]usize), ts: *std.ArrayList(qwen4_loop.TestTensor), r: *std.Random.SplitMix64, name: []const u8, dt: qwen4_loop.WeightDtype, d0: usize, d1: usize, scale: f32, force_zero: bool) !void {
            const n = try g.dupe(u8, name);
            try names.append(g, n);
            const b = if (force_zero) try zeroWordBytes(g, d0 * d1) else try patternedWordBytes(g, d0 * d1, dt, r, scale);
            try bufs.append(g, b);
            try shapes.append(g, .{ d0, d1 });
            try ts.append(g, .{ .name = n, .dtype = dt.safetensorsTag(), .shape = &.{ d0, d1 }, .bytes = b });
        }
    }.f;

    const addF32Slice = struct {
        fn f(g: std.mem.Allocator, names: *std.ArrayList([]u8), bufs: *std.ArrayList([]u8), shapes: *std.ArrayList([2]usize), ts: *std.ArrayList(qwen4_loop.TestTensor), name: []const u8, d0: usize, d1: usize, vals: []const f32) !void {
            const n = try g.dupe(u8, name);
            try names.append(g, n);
            const b = try g.alloc(u8, vals.len * 4);
            for (vals, 0..) |v, i| std.mem.writeInt(u32, b[i * 4 ..][0..4], @bitCast(v), .little);
            try bufs.append(g, b);
            try shapes.append(g, .{ d0, d1 });
            try ts.append(g, .{ .name = n, .dtype = "F32", .shape = &.{ d0, d1 }, .bytes = b });
        }
    }.f;

    const hc: usize = geom.hc_count;
    const d: usize = geom.hidden_size;

    try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng, "workspace_entry.norm_s.weight", hc, d, 0.0, 0.15);
    try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng, "workspace_entry.norm_a.weight", hc, d, 0.0, 0.15);
    try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng, "workspace_entry.entry_a_t", opts.wdt, 2 * hc * d, opts.rank_entry, 0.08, false);
    try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng, "workspace_entry.entry_b_t", opts.wdt, opts.rank_entry, hc * d, 0.08, opts.zero_proj_b);

    var p: u32 = 1;
    while (p < opts.num_passes) : (p += 1) {
        var kb: [128]u8 = undefined;
        try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng, std.fmt.bufPrint(&kb, "pass.{d}.workspace_entry.gs_tanh", .{p}) catch unreachable, hc, d, 0.25, 0.1);
        if (opts.delta_rms_match) {
            const raw_vals = try gpa.alloc(f32, hc * d);
            defer gpa.free(raw_vals);
            const tanh_vals = try gpa.alloc(f32, hc * d);
            defer gpa.free(tanh_vals);
            for (raw_vals, tanh_vals) |*rv, *tv| {
                const v = 0.2 + nextUnit(&rng, 0.15);
                rv.* = v;
                tv.* = std.math.tanh(v);
            }
            try addF32Slice(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.workspace_entry.gm", .{p}) catch unreachable, hc, d, if (opts.sushi_compat) tanh_vals else raw_vals);
            if (opts.emit_tanh_keys) {
                try addF32Slice(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.workspace_entry.gm_tanh", .{p}) catch unreachable, hc, d, tanh_vals);
            }
        } else {
            try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng, std.fmt.bufPrint(&kb, "pass.{d}.workspace_entry.gm", .{p}) catch unreachable, hc, d, 0.15, 0.05);
        }
    }

    for (opts.mixer_layers) |lid| {
        var kb: [128]u8 = undefined;
        try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng, std.fmt.bufPrint(&kb, "mixer.{d}.norm.weight", .{lid}) catch unreachable, hc, d, 0.0, 0.15);
        try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng, std.fmt.bufPrint(&kb, "mixer.{d}.mix_a_t", .{lid}) catch unreachable, opts.wdt, hc * d, opts.rank_mixer, 0.08, false);
        try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng, std.fmt.bufPrint(&kb, "mixer.{d}.mix_b_t", .{lid}) catch unreachable, opts.wdt, opts.rank_mixer, hc * d, 0.08, opts.zero_proj_b);
        p = 1;
        while (p < opts.num_passes) : (p += 1) {
            if (opts.delta_rms_match) {
                const raw_dk = try gpa.alloc(f32, hc * d);
                defer gpa.free(raw_dk);
                const tanh_dk = try gpa.alloc(f32, hc * d);
                defer gpa.free(tanh_dk);
                for (raw_dk, tanh_dk) |*rv, *tv| {
                    const dk = nextUnit(&rng, 0.2);
                    rv.* = 1.0 + dk;
                    tv.* = 1.0 + std.math.tanh(dk);
                }
                const raw_gm = try gpa.alloc(f32, hc * d);
                defer gpa.free(raw_gm);
                const tanh_gm = try gpa.alloc(f32, hc * d);
                defer gpa.free(tanh_gm);
                for (raw_gm, tanh_gm) |*rv, *tv| {
                    const v = 0.18 + nextUnit(&rng, 0.12);
                    rv.* = v;
                    tv.* = std.math.tanh(v);
                }
                try addF32Slice(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.one_plus_dkappa", .{ p, lid }) catch unreachable, hc, d, if (opts.sushi_compat) tanh_dk else raw_dk);
                try addF32Slice(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.gamma", .{ p, lid }) catch unreachable, hc, d, if (opts.sushi_compat) tanh_gm else raw_gm);
                if (opts.emit_tanh_keys) {
                    try addF32Slice(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.one_plus_dkappa_tanh", .{ p, lid }) catch unreachable, hc, d, tanh_dk);
                    try addF32Slice(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.gamma_tanh", .{ p, lid }) catch unreachable, hc, d, tanh_gm);
                }
            } else {
                try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.one_plus_dkappa", .{ p, lid }) catch unreachable, hc, d, 1.0, 0.1);
                try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.gamma", .{ p, lid }) catch unreachable, hc, d, 0.12, 0.05);
            }
        }
    }

    if (!opts.zero_loras) {
        p = 1;
        while (p < opts.num_passes) : (p += 1) {
            var lid = opts.core_start;
            while (lid < opts.core_end) : (lid += 1) {
                const full = geom.isFullAttn(lid);
                for (std.enums.values(qwen4_loop.Target)) |tgt| {
                    if (tgt.isGdn() and full) continue;
                    if (tgt.isFullAttn() and !full) continue;
                    const dims = try geom.dimsForTarget(tgt);
                    var kb: [160]u8 = undefined;
                    const is_router = (tgt == .moe_gate);
                    const scale: f32 = if (is_router) 0.45 else 0.05;
                    // Advance RNG identically whether zero_router_lora is set or not so non-router tensors match bit-for-bit!
                    var rng_copy = rng;
                    if (is_router and opts.zero_router_lora) {
                        const tmp_a = try patternedWordBytes(gpa, dims[0] * opts.rank_lora, opts.wdt, &rng, scale);
                        gpa.free(tmp_a);
                        const tmp_b = try patternedWordBytes(gpa, opts.rank_lora * dims[1], opts.wdt, &rng, scale);
                        gpa.free(tmp_b);
                        try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng_copy, std.fmt.bufPrint(&kb, "pass.{d}.layers.{d}.{s}.a_t", .{ p, lid, tgt.suffix() }) catch unreachable, opts.wdt, dims[0], opts.rank_lora, scale, true);
                        try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng_copy, std.fmt.bufPrint(&kb, "pass.{d}.layers.{d}.{s}.b_eff_t", .{ p, lid, tgt.suffix() }) catch unreachable, opts.wdt, opts.rank_lora, dims[1], scale, true);
                    } else {
                        try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng, std.fmt.bufPrint(&kb, "pass.{d}.layers.{d}.{s}.a_t", .{ p, lid, tgt.suffix() }) catch unreachable, opts.wdt, dims[0], opts.rank_lora, scale, false);
                        try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng, std.fmt.bufPrint(&kb, "pass.{d}.layers.{d}.{s}.b_eff_t", .{ p, lid, tgt.suffix() }) catch unreachable, opts.wdt, opts.rank_lora, dims[1], scale, false);
                    }
                }
            }
        }
    }

    if (!opts.zero_loras) {
        var lid = opts.core_end;
        while (lid < opts.core_end + opts.coda_lora_layers) : (lid += 1) {
            const full = geom.isFullAttn(lid);
            for (std.enums.values(qwen4_loop.Target)) |tgt| {
                if (tgt.isGdn() and full) continue;
                if (tgt.isFullAttn() and !full) continue;
                if (tgt == .moe_gate and !opts.coda_has_gate_lora) continue;
                const dims = try geom.dimsForTarget(tgt);
                var kb: [160]u8 = undefined;
                const is_router = (tgt == .moe_gate);
                const scale: f32 = if (is_router) 0.45 else 0.05;
                var rng_copy = rng;
                if (is_router and opts.zero_router_lora) {
                    const tmp_a = try patternedWordBytes(gpa, dims[0] * opts.rank_lora, opts.wdt, &rng, scale);
                    gpa.free(tmp_a);
                    const tmp_b = try patternedWordBytes(gpa, opts.rank_lora * dims[1], opts.wdt, &rng, scale);
                    gpa.free(tmp_b);
                    try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng_copy, std.fmt.bufPrint(&kb, "coda.layers.{d}.{s}.a_t", .{ lid, tgt.suffix() }) catch unreachable, opts.wdt, dims[0], opts.rank_lora, scale, true);
                    try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng_copy, std.fmt.bufPrint(&kb, "coda.layers.{d}.{s}.b_eff_t", .{ lid, tgt.suffix() }) catch unreachable, opts.wdt, opts.rank_lora, dims[1], scale, true);
                } else {
                    try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng, std.fmt.bufPrint(&kb, "coda.layers.{d}.{s}.a_t", .{ lid, tgt.suffix() }) catch unreachable, opts.wdt, dims[0], opts.rank_lora, scale, false);
                    try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng, std.fmt.bufPrint(&kb, "coda.layers.{d}.{s}.b_eff_t", .{ lid, tgt.suffix() }) catch unreachable, opts.wdt, opts.rank_lora, dims[1], scale, false);
                }
            }
        }
    }

    if (opts.has_dflash_bridges) {
        try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, &rng, "dflash_bridges.0.weight", opts.wdt, d, d, 0.05, false);
    }

    for (tensors.items, 0..) |*t, idx| t.shape = &owned_shapes.items[idx];

    const st = try qwen4_loop.buildSafetensors(gpa, tensors.items);
    defer gpa.free(st);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(st, &sha, .{});
    const sha_hex = std.fmt.bytesToHex(sha, .lower);

    var jbuf = std.ArrayList(u8).empty;
    defer jbuf.deinit(gpa);
    try jbuf.print(gpa,
        \\{{"format":"{s}","sha256":"{s}","num_passes":{d},"core_start":{d},"core_end":{d},"hc_count":{d},"hidden_size":{d},"mixer_layers":[
    , .{ qwen4_loop.format, sha_hex, opts.num_passes, opts.core_start, opts.core_end, geom.hc_count, geom.hidden_size });
    for (opts.mixer_layers, 0..) |m, idx| {
        if (idx > 0) try jbuf.append(gpa, ',');
        try jbuf.print(gpa, "{d}", .{m});
    }
    try jbuf.print(gpa,
        \\],"mixer_source":"{s}","s_hat_mode":"{s}","delta_rms_match":{s},"sushi_compat":{s},"coda_lora_layers":{d},"loop_cd_omega":{d},"loop_cd_ref":"{s}","loop_cd_rms_mode":"{s}","has_dflash_bridges":{s},"dtype":"{s}","tensor_count":{d}}}
    , .{
        if (opts.mixer_source == .core_exit) "core_exit" else "layer_tap",
        if (opts.s_hat_mode == .mul_ref_rms) "mul_ref_rms" else "rms_match",
        if (opts.delta_rms_match) "true" else "false",
        if (opts.sushi_compat) "true" else "false",
        opts.coda_lora_layers,
        opts.cd_omega,
        if (opts.cd_ref == .prev) "prev" else "first",
        if (opts.cd_rms_mode == .global) "global" else "per_stream",
        if (opts.has_dflash_bridges) "true" else "false",
        if (opts.wdt == .bfloat16) "bfloat16" else "float16",
        tensors.items.len,
    });

    try sub_dir.writeFile(io, .{ .sub_path = qwen4_loop.manifest_filename, .data = jbuf.items });
    try sub_dir.writeFile(io, .{ .sub_path = qwen4_loop.weights_filename, .data = st });

    var rp_buf: [512]u8 = undefined;
    const rp = rp_buf[0..try sub_dir.realPath(io, &rp_buf)];
    return gpa.dupe(u8, rp);
}

fn readF32Owned(gpa: std.mem.Allocator, arr: mlx.mlx_array, s: mlx.mlx_stream) ![]f32 {
    const owned_wide = mlx.engine.widePhase();
    defer owned_wide.end();
    var wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wide);
    try mlx.check(mlx.mlx_astype(&wide, arr, .float32, s));
    try mlx.check(mlx.mlx_array_eval(wide));
    const n: usize = @intCast(mlx.mlx_array_size(wide));
    const out = try gpa.alloc(f32, n);
    @memcpy(out, mlx.mlx_array_data_float32(wide).?[0..n]);
    return out;
}

fn readBf16BitsHash(arr: mlx.mlx_array, s: mlx.mlx_stream) !u64 {
    const owned_wide = mlx.engine.widePhase();
    defer owned_wide.end();
    var wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wide);
    try mlx.check(mlx.mlx_astype(&wide, arr, .float32, s));
    try mlx.check(mlx.mlx_array_eval(wide));
    const n: usize = @intCast(mlx.mlx_array_size(wide));
    const slice = mlx.mlx_array_data_float32(wide).?[0..n];
    for (slice) |v| try testing.expect(std.math.isFinite(v));
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(slice));
}

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

fn expectArraysClose(gpa: std.mem.Allocator, expected: mlx.mlx_array, actual: mlx.mlx_array, s: mlx.mlx_stream, tol: f32) !void {
    const a = try readF32Owned(gpa, expected, s);
    defer gpa.free(a);
    const b = try readF32Owned(gpa, actual, s);
    defer gpa.free(b);
    try testing.expectEqual(a.len, b.len);
    for (a, b) |x, y| {
        try testing.expect(std.math.isFinite(x));
        try testing.expect(std.math.isFinite(y));
    }
    const diff = maxAbsDiff(a, b);
    try testing.expect(diff <= tol);
}

fn makeArrFromF32(s: mlx.mlx_stream, data: []const f32, shape: []const c_int, dt: mlx.mlx_dtype) !mlx.mlx_array {
    const host = mlx.engine.enter(s);
    defer host.end();
    const f = try mlx.newData(data.ptr, shape, .float32);
    if (dt == .float32) return f;
    defer _ = mlx.mlx_array_free(f);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, f, dt, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// Independent CPU F32 reference for `FourStreamWorkspaceEntry` (`entry_a_t: [2*hc*D, r]` with
/// rows `0..hc*D = ns`, `hc*D..2*hc*D = na`, `entry_b_t: [r, hc*D]`, `gs_tanh`, `gm`).
fn refWorkspaceEntry(
    gpa: std.mem.Allocator,
    loaded: *const qwen4_loop.Loaded,
    anchor: []const f32,
    prev: []const f32,
    rows: usize,
    pass: usize,
) ![]f32 {
    const hc: usize = loaded.meta.hc_count;
    const d: usize = loaded.meta.hidden_size;
    const r: usize = loaded.entry.rank;
    const wdt = loaded.meta.dtype;
    const p_slot = loaded.meta.passSlot(pass);
    const eps: f32 = 1e-6;

    const out = try gpa.alloc(f32, rows * hc * d);
    errdefer gpa.free(out);
    const ns_flat = try gpa.alloc(f32, hc * d);
    defer gpa.free(ns_flat);
    const na_flat = try gpa.alloc(f32, hc * d);
    defer gpa.free(na_flat);
    const s_hat_buf = try gpa.alloc(f32, hc * d);
    defer gpa.free(s_hat_buf);
    const rms_a_buf = try gpa.alloc(f32, hc);
    defer gpa.free(rms_a_buf);
    const acc_buf = try gpa.alloc(f32, hc * d);
    defer gpa.free(acc_buf);
    const mid = try gpa.alloc(f32, r);
    defer gpa.free(mid);

    for (0..rows) |row| {
        const base = row * hc * d;
        for (0..hc) |h| {
            const off = h * d;
            var ss_a: f32 = 0;
            var ss_p: f32 = 0;
            for (0..d) |i| {
                const av = anchor[base + off + i];
                const pv = prev[base + off + i];
                ss_a += av * av;
                ss_p += pv * pv;
            }
            const rms_a = @sqrt(ss_a / @as(f32, @floatFromInt(d)) + eps);
            rms_a_buf[h] = rms_a;
            const rms_p = @sqrt(ss_p / @as(f32, @floatFromInt(d)) + eps);
            var ss_ns: f32 = 0;
            for (0..d) |i| {
                const av = anchor[base + off + i];
                const pv = prev[base + off + i];
                const nsv = (pv / rms_p) * (1.0 + loaded.entry.norm_s[off + i]);
                const nav = (av / rms_a) * (1.0 + loaded.entry.norm_a[off + i]);
                ns_flat[off + i] = f32FromWord(wdt, wordFromF32(wdt, nsv));
                na_flat[off + i] = f32FromWord(wdt, wordFromF32(wdt, nav));
                s_hat_buf[off + i] = nsv;
                ss_ns += nsv * nsv;
            }
            const s_scale: f32 = switch (loaded.meta.s_hat_mode) {
                .mul_ref_rms => rms_a,
                .rms_match => rms_a / @sqrt(ss_ns / @as(f32, @floatFromInt(d)) + eps),
            };
            for (0..d) |i| {
                const av = anchor[base + off + i];
                const gs = loaded.entry.gs_tanh[p_slot][off + i];
                const sh = s_hat_buf[off + i] * s_scale;
                s_hat_buf[off + i] = av + gs * (sh - av);
            }
        }
        // mid = [ns_flat, na_flat] @ entry_a_t
        for (0..r) |k| {
            var acc: f32 = 0;
            for (0..hc * d) |j| {
                acc += ns_flat[j] * f32FromWord(wdt, loaded.entry.entry_a_t[j * r + k]);
            }
            for (0..hc * d) |j| {
                acc += na_flat[j] * f32FromWord(wdt, loaded.entry.entry_a_t[(hc * d + j) * r + k]);
            }
            mid[k] = acc;
        }
        // acc = mid @ entry_b_t
        for (0..hc * d) |j| {
            var delta: f32 = 0;
            for (0..r) |k| {
                delta += mid[k] * f32FromWord(wdt, loaded.entry.entry_b_t[k * hc * d + j]);
            }
            acc_buf[j] = delta;
        }
        // v4 delta_rms_match scales acc per stream by rms_a / sqrt(mean(acc^2) + eps).
        if (loaded.meta.delta_rms_match) {
            for (0..hc) |h| {
                const off = h * d;
                var ss_acc: f32 = 0;
                for (0..d) |i| ss_acc += acc_buf[off + i] * acc_buf[off + i];
                const scale = rms_a_buf[h] / @sqrt(ss_acc / @as(f32, @floatFromInt(d)) + eps);
                for (0..d) |i| {
                    out[base + off + i] = s_hat_buf[off + i] + loaded.entry.gm[p_slot][off + i] * (acc_buf[off + i] * scale);
                }
            }
        } else {
            for (0..hc * d) |j| {
                out[base + j] = s_hat_buf[j] + loaded.entry.gm[p_slot][j] * acc_buf[j];
            }
        }
    }
    return out;
}

/// Independent CPU F32 reference for `GroupedCrossPassMixer`.
fn refCrossMix(
    gpa: std.mem.Allocator,
    loaded: *const qwen4_loop.Loaded,
    h_cur: []const f32,
    m_src: []const f32,
    rows: usize,
    lid: u32,
    pass: usize,
) ![]f32 {
    const midx = loaded.meta.mixerIndexOf(lid).?;
    const mx = &loaded.mixers[midx];
    const hc: usize = loaded.meta.hc_count;
    const d: usize = loaded.meta.hidden_size;
    const r: usize = mx.rank;
    const wdt = loaded.meta.dtype;
    const p_slot = loaded.meta.passSlot(pass);
    const eps: f32 = 1e-6;

    const out = try gpa.alloc(f32, rows * hc * d);
    errdefer gpa.free(out);
    const u_flat = try gpa.alloc(f32, hc * d);
    defer gpa.free(u_flat);
    const acc_buf = try gpa.alloc(f32, hc * d);
    defer gpa.free(acc_buf);
    const mid = try gpa.alloc(f32, r);
    defer gpa.free(mid);

    for (0..rows) |row| {
        const base = row * hc * d;
        for (0..hc) |h| {
            const off = h * d;
            var ss: f32 = 0;
            for (0..d) |i| {
                const v = m_src[base + off + i];
                ss += v * v;
            }
            const rms = @sqrt(ss / @as(f32, @floatFromInt(d)) + eps);
            for (0..d) |i| {
                const u = (m_src[base + off + i] / rms) * (1.0 + mx.norm[off + i]);
                u_flat[off + i] = f32FromWord(wdt, wordFromF32(wdt, u));
            }
        }
        for (0..r) |k| {
            var acc: f32 = 0;
            for (0..hc * d) |j| acc += u_flat[j] * f32FromWord(wdt, mx.mix_a_t[j * r + k]);
            mid[k] = acc;
        }
        for (0..hc * d) |j| {
            var delta: f32 = 0;
            for (0..r) |k| delta += mid[k] * f32FromWord(wdt, mx.mix_b_t[k * hc * d + j]);
            acc_buf[j] = delta;
        }
        if (loaded.meta.delta_rms_match) {
            for (0..hc) |h| {
                const off = h * d;
                var ss_x: f32 = 0;
                var ss_acc: f32 = 0;
                for (0..d) |i| {
                    const xv = h_cur[base + off + i];
                    ss_x += xv * xv;
                    ss_acc += acc_buf[off + i] * acc_buf[off + i];
                }
                const scale = @sqrt(ss_x / @as(f32, @floatFromInt(d)) + eps) / @sqrt(ss_acc / @as(f32, @floatFromInt(d)) + eps);
                for (0..d) |i| {
                    out[base + off + i] = mx.one_plus_dkappa[p_slot][off + i] * h_cur[base + off + i] + mx.gamma[p_slot][off + i] * (acc_buf[off + i] * scale);
                }
            }
        } else {
            for (0..hc * d) |j| {
                out[base + j] = mx.one_plus_dkappa[p_slot][j] * h_cur[base + j] + mx.gamma[p_slot][j] * acc_buf[j];
            }
        }
    }
    return out;
}

/// Independent CPU F32 reference for `LoopCD-Hidden` (`.global` and `.per_stream`).
fn refLoopCd(
    gpa: std.mem.Allocator,
    final_h: []const f32,
    ref_h: []const f32,
    rows: usize,
    hc: usize,
    d: usize,
    omega: f32,
    thinking_mask: u32,
    mode: qwen4_loop.CdRmsMode,
) ![]f32 {
    const out = try gpa.alloc(f32, rows * hc * d);
    const eps: f32 = 1e-6;
    const s_dim: usize = if (mode == .per_stream) hc else 1;
    const w_dim: usize = if (mode == .per_stream) d else hc * d;
    for (0..rows) |row| {
        const apply = (omega != 0.0) and (thinking_mask == 0xFFFF_FFFF or (row < 32 and (((thinking_mask >> @intCast(row)) & 1) != 0)));
        for (0..s_dim) |s_i| {
            const base = (row * s_dim + s_i) * w_dim;
            if (!apply) {
                @memcpy(out[base..][0..w_dim], final_h[base..][0..w_dim]);
                continue;
            }
            var ss_f: f32 = 0;
            var ss_c: f32 = 0;
            for (0..w_dim) |j| {
                const fv = final_h[base + j];
                const rv = ref_h[base + j];
                const cv = fv + omega * (fv - rv);
                out[base + j] = cv;
                ss_f += fv * fv;
                ss_c += cv * cv;
            }
            const ratio = @sqrt(ss_f / @as(f32, @floatFromInt(w_dim)) + eps) / @sqrt(ss_c / @as(f32, @floatFromInt(w_dim)) + eps);
            for (0..w_dim) |j| out[base + j] *= ratio;
        }
    }
    return out;
}

test "qwen4 loop ops: warmCrossDtypeLoopPsos warms split-K loraDown for (bf16,f16) and (f16,f16) with 0 late pipelines" {
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    mlx.engine.hold();
    defer arch_handle.engineHoldEnd();

    const s = mlx.engine.stream();
    try qwen4_loop_rt.warmCrossDtypeLoopPsos(s, .bfloat16, .float16);

    const late_before = tensor_core.pipelines_late;
    const was_sealed = tensor_core.sealed;
    tensor_core.sealed = true;
    defer tensor_core.sealed = was_sealed;

    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_zeros(&x_bf16, &[_]c_int{ 1, 1024 }, 2, .bfloat16, s));
    var x_f16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_f16);
    try mlx.check(mlx.mlx_zeros(&x_f16, &[_]c_int{ 1, 1024 }, 2, .float16, s));
    var a_f16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_f16);
    try mlx.check(mlx.mlx_zeros(&a_f16, &[_]c_int{ 4, 1024 }, 2, .float16, s));

    const y_bf16 = try loop_ops.loraDown(s, x_bf16, a_f16);
    defer _ = mlx.mlx_array_free(y_bf16);
    const y_f16 = try loop_ops.loraDown(s, x_f16, a_f16);
    defer _ = mlx.mlx_array_free(y_f16);
    try mlx.check(mlx.mlx_array_eval(y_f16));

    try testing.expectEqual(late_before, tensor_core.pipelines_late);
}

test "qwen4 loop ops: crossUpMix and crossUpMixInto match crossMix across bf16/f16 decode and wide prefill" {
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    mlx.engine.hold();
    defer arch_handle.engineHoldEnd();

    const a = testing.allocator;
    const s = mlx.engine.stream();
    const hc: usize = 4;
    const d: usize = 32;
    const r: usize = 4;

    var rng = std.Random.SplitMix64.init(0xC055_0111);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        for ([_]usize{ 1, 2, 36 }) |l| {
            const h_f32 = try a.alloc(f32, l * hc * d);
            defer a.free(h_f32);
            const m_f32 = try a.alloc(f32, l * hc * d);
            defer a.free(m_f32);
            const nw_f32 = try a.alloc(f32, hc * d);
            defer a.free(nw_f32);
            const k_f32 = try a.alloc(f32, hc * d);
            defer a.free(k_f32);
            const g_f32 = try a.alloc(f32, hc * d);
            defer a.free(g_f32);
            const at_f32 = try a.alloc(f32, hc * r * d);
            defer a.free(at_f32);
            const b_f32 = try a.alloc(f32, hc * r * d);
            defer a.free(b_f32);

            for (h_f32) |*v| v.* = nextUnit(&rng, 1.0);
            for (m_f32) |*v| v.* = nextUnit(&rng, 1.0);
            for (nw_f32) |*v| v.* = nextUnit(&rng, 0.2);
            for (k_f32) |*v| v.* = 1.0 + nextUnit(&rng, 0.15);
            for (g_f32) |*v| v.* = 0.2 + nextUnit(&rng, 0.1);
            for (at_f32) |*v| v.* = nextUnit(&rng, 0.15);
            for (b_f32) |*v| v.* = nextUnit(&rng, 0.15);

            const sh_x = [_]c_int{ @intCast(l), @intCast(hc), @intCast(d) };
            const sh_hd = [_]c_int{ @intCast(hc), @intCast(d) };
            const sh_w = [_]c_int{ @intCast(hc), @intCast(r), @intCast(d) };

            const h_arr = try makeArrFromF32(s, h_f32, &sh_x, dt);
            defer _ = mlx.mlx_array_free(h_arr);
            const m_arr = try makeArrFromF32(s, m_f32, &sh_x, dt);
            defer _ = mlx.mlx_array_free(m_arr);
            const nw_arr = try makeArrFromF32(s, nw_f32, &sh_hd, .float32);
            defer _ = mlx.mlx_array_free(nw_arr);
            const k_arr = try makeArrFromF32(s, k_f32, &sh_hd, .float32);
            defer _ = mlx.mlx_array_free(k_arr);
            const g_arr = try makeArrFromF32(s, g_f32, &sh_hd, .float32);
            defer _ = mlx.mlx_array_free(g_arr);
            const at_arr = try makeArrFromF32(s, at_f32, &sh_w, dt);
            defer _ = mlx.mlx_array_free(at_arr);
            const b_arr = try makeArrFromF32(s, b_f32, &sh_w, dt);
            defer _ = mlx.mlx_array_free(b_arr);

            const ref_out = try loop_ops.crossMix(s, h_arr, m_arr, .{
                .one_plus_dk = k_arr,
                .gamma = g_arr,
                .a_t = at_arr,
                .b = b_arr,
                .norm_w = nw_arr,
                .eps = 1e-6,
            });
            defer _ = mlx.mlx_array_free(ref_out);

            const u = try loop_ops.rmsNormOnePlus(s, m_arr, nw_arr, dt, 1e-6, k_arr);
            defer _ = mlx.mlx_array_free(u);
            const mid = try loop_ops.loraDownStream(s, u, at_arr);
            defer _ = mlx.mlx_array_free(mid);

            const up_out = try loop_ops.crossUpMix(s, h_arr, mid, b_arr, k_arr, g_arr);
            defer _ = mlx.mlx_array_free(up_out);
            try expectArraysClose(a, ref_out, up_out, s, 1e-5);

            const h_copy = try makeArrFromF32(s, h_f32, &sh_x, dt);
            defer _ = mlx.mlx_array_free(h_copy);
            const into_out = try loop_ops.crossUpMixInto(s, h_copy, mid, b_arr, k_arr, g_arr);
            defer _ = mlx.mlx_array_free(into_out);
            try expectArraysClose(a, ref_out, into_out, s, 1e-5);
        }
    }
}

test "qwen4 loop: T=1 stock parity, T=2 default_t2 math/router/joined/MTP-rollback/prefix-SSD, and 0 late pipelines (QWEN4_STQ_TINY)" {
    try contract.qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();

            // 1. Stock load (loop off) -> baseline prefill + 4 decode steps + diskLayoutKey == null.
            var stock_prefill_hash: u64 = 0;
            var stock_decode_hashes: [4]u64 = undefined;
            var geom: qwen4_loop.Geometry = undefined;
            const prompt_len: usize = @min(ids.len, 16);
            const prompt = try a.alloc(i32, prompt_len);
            defer a.free(prompt);
            for (prompt, ids[0..prompt_len]) |*d, t| d.* = @intCast(t);
            const dec_toks = [4]i32{ prompt[1 % prompt_len], prompt[3 % prompt_len], prompt[5 % prompt_len], prompt[7 % prompt_len] };

            {
                var ld: contract.Load = undefined;
                try ld.prepare(Q, dir, true);
                geom = geomOfConfig(&ld.config);
                try ld.loadServed(dir);
                defer _ = ld.close();

                try testing.expect(!ld.config.loop.active);
                try testing.expectEqual(@as(u32, 1), ld.config.loop.depth);
                const stock_key = try prefix_arch.diskLayoutKey(a, &ld.config, dir, ld.xfm);
                defer if (stock_key) |k| a.free(k);
                try testing.expect(stock_key == null);

                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);

                const slot = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer slot.deinit(a);
                slot.ctx.skip_lm_head = true;
                const h = try slot.forward(ld.xfm, prompt);
                defer _ = mlx.mlx_array_free(h);
                stock_prefill_hash = try readBf16BitsHash(h, ld.xfm.s);
                slot.ctx.skip_lm_head = false;
                for (dec_toks, 0..) |tok, i| {
                    const logits = try slot.forward(ld.xfm, &.{tok});
                    defer _ = mlx.mlx_array_free(logits);
                    stock_decode_hashes[i] = try readBf16BitsHash(logits, ld.xfm.s);
                }
            }

            // Write synthetic default_t2 adapter (full router LoRA) + zero-router-LoRA control adapter.
            const adapter_dir = try writeSyntheticAdapterDir(a, tmp.dir, "default_t2", geom, .{});
            defer a.free(adapter_dir);
            const adapter_no_router_dir = try writeSyntheticAdapterDir(a, tmp.dir, "default_t2_norouter", geom, .{ .zero_router_lora = true });
            defer a.free(adapter_no_router_dir);

            // 2. T=1 bypass (`depth = 1`) -> BIT-EXACT stock prefill & decode!
            {
                var ld: contract.Load = undefined;
                try ld.prepare(Q, dir, true);
                ld.config.loop.spec = .{ .dir = adapter_dir, .depth = 1 };
                ld.config.loop.source = .flag;
                try ld.loadServed(dir);
                defer _ = ld.close();

                try testing.expect(!ld.config.loop.active);
                try testing.expectEqual(@as(u32, 1), ld.config.loop.depth);

                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);

                const slot = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer slot.deinit(a);
                slot.ctx.skip_lm_head = true;
                const h = try slot.forward(ld.xfm, prompt);
                defer _ = mlx.mlx_array_free(h);
                try testing.expectEqual(stock_prefill_hash, try readBf16BitsHash(h, ld.xfm.s));
                slot.ctx.skip_lm_head = false;
                for (dec_toks, 0..) |tok, i| {
                    const logits = try slot.forward(ld.xfm, &.{tok});
                    defer _ = mlx.mlx_array_free(logits);
                    try testing.expectEqual(stock_decode_hashes[i], try readBf16BitsHash(logits, ld.xfm.s));
                }
            }

            // 3. T=2 zero-router-LoRA control -> grab decode hash to verify router LoRA shifts logits.
            var norouter_decode0_hash: u64 = 0;
            var norouter_key: []u8 = &.{};
            defer a.free(norouter_key);
            {
                var ld: contract.Load = undefined;
                try ld.prepare(Q, dir, true);
                ld.config.loop.spec = .{ .dir = adapter_no_router_dir, .depth = 2 };
                ld.config.loop.source = .flag;
                try ld.loadServed(dir);
                defer _ = ld.close();

                norouter_key = (try prefix_arch.diskLayoutKey(a, &ld.config, dir, ld.xfm)).?;
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);

                const slot = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer slot.deinit(a);
                slot.ctx.enable_thinking = true;
                slot.ctx.skip_lm_head = true;
                const h = try slot.forward(ld.xfm, prompt);
                _ = mlx.mlx_array_free(h);
                slot.ctx.skip_lm_head = false;
                const logits = try slot.forward(ld.xfm, &.{dec_toks[0]});
                defer _ = mlx.mlx_array_free(logits);
                norouter_decode0_hash = try readBf16BitsHash(logits, ld.xfm.s);
            }

            // 4. Full T=2 default_t2 served Cooler load (with warmLoad + sealLedger!).
            var ld: contract.Load = undefined;
            try ld.prepare(Q, dir, true);
            ld.config.loop.spec = .{ .dir = adapter_dir, .depth = 2 };
            ld.config.loop.source = .flag;
            try ld.loadServed(dir);
            var closed = false;
            defer if (!closed) {
                _ = ld.close();
            };

            try testing.expect(ld.onEngine());
            try testing.expect(ld.config.loop.active);
            try testing.expectEqual(@as(u32, 2), ld.config.loop.depth);
            try testing.expectEqual(@as(u32, 2), ld.config.loop.trained_passes);
            try testing.expectApproxEqAbs(@as(f32, 0.25), ld.config.loop.cd_omega, 1e-6);
            try testing.expectEqual(loop_spec.CdRef.prev, ld.config.loop.cd_ref);

            const t2_key = (try prefix_arch.diskLayoutKey(a, &ld.config, dir, ld.xfm)).?;
            defer a.free(t2_key);
            try testing.expect(!std.mem.eql(u8, t2_key, norouter_key));

            const late_before = tensor_core.pipelines_late;

            // 4a. Independent CPU F32 reference parity for workspace entry, cross-mix, and LoopCD!
            {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                const wp = mlx.engine.widePhase();
                defer wp.end();
                const lp = qwen4_state.ofConst(ld.xfm).loop.?;
                var loaded = try qwen4_loop.load(a, io, adapter_dir, geom);
                defer loaded.deinit();

                const rows: usize = 2;
                const hc: usize = geom.hc_count;
                const d: usize = geom.hidden_size;
                var rng = std.Random.SplitMix64.init(0xBEEF_0001);
                const anc_f32 = try a.alloc(f32, rows * hc * d);
                defer a.free(anc_f32);
                const prv_f32 = try a.alloc(f32, rows * hc * d);
                defer a.free(prv_f32);
                for (anc_f32) |*v| v.* = f32FromBf16(bf16FromF32(nextUnit(&rng, 1.0)));
                for (prv_f32) |*v| v.* = f32FromBf16(bf16FromF32(nextUnit(&rng, 1.0)));

                const sh = [_]c_int{ @intCast(rows), 1, @intCast(hc * d) };
                const anc_arr = try makeArrFromF32(ld.xfm.s, anc_f32, &sh, .bfloat16);
                defer _ = mlx.mlx_array_free(anc_arr);
                const prv_arr = try makeArrFromF32(ld.xfm.s, prv_f32, &sh, .bfloat16);
                defer _ = mlx.mlx_array_free(prv_arr);

                const gpu_entry = try lp.applyEntry(ld.xfm.s, anc_arr, prv_arr, 1);
                defer _ = mlx.mlx_array_free(gpu_entry);
                const cpu_entry = try refWorkspaceEntry(a, &loaded, anc_f32, prv_f32, rows, 1);
                defer a.free(cpu_entry);
                const gpu_entry_f32 = try readF32Owned(a, gpu_entry, ld.xfm.s);
                defer a.free(gpu_entry_f32);
                try testing.expect(maxAbsDiff(cpu_entry, gpu_entry_f32) < 2.5e-2);

                var gpu_mix = try makeArrFromF32(ld.xfm.s, anc_f32, &sh, .bfloat16);
                defer _ = mlx.mlx_array_free(gpu_mix);
                try lp.applyCrossMixInto(ld.xfm.s, &gpu_mix, prv_arr, 3, 1);
                const cpu_mix = try refCrossMix(a, &loaded, anc_f32, prv_f32, rows, 3, 1);
                defer a.free(cpu_mix);
                const gpu_mix_f32 = try readF32Owned(a, gpu_mix, ld.xfm.s);
                defer a.free(gpu_mix_f32);
                try testing.expect(maxAbsDiff(cpu_mix, gpu_mix_f32) < 2.5e-2);

                // Mixed thinking_mask: row 0 thinking (bit 0 = 1), row 1 non-thinking (bit 1 = 0).
                const gpu_cd = try lp.applyLoopCd(ld.xfm.s, anc_arr, prv_arr, 0b01);
                defer _ = mlx.mlx_array_free(gpu_cd);
                const cpu_cd = try refLoopCd(a, anc_f32, prv_f32, rows, hc, d, lp.cd_omega, 0b01, lp.meta.loop_cd_rms_mode);
                defer a.free(cpu_cd);
                const gpu_cd_f32 = try readF32Owned(a, gpu_cd, ld.xfm.s);
                defer a.free(gpu_cd_f32);
                try testing.expect(maxAbsDiff(cpu_cd, gpu_cd_f32) < 2e-2);
            }

            // 4b. Solo decode (thinking=true & thinking=false) + router LoRA shift + joined mixed-mask decode!
            var solo_think_f32: [2][]f32 = .{ &.{}, &.{} };
            defer for (solo_think_f32) |sl| if (sl.len > 0) a.free(sl);
            var solo_nothink_f32: [2][]f32 = .{ &.{}, &.{} };
            defer for (solo_nothink_f32) |sl| if (sl.len > 0) a.free(sl);
            var cold_after_prompt_hashes: [3]u64 = undefined;

            {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);

                // Solo row A (enable_thinking = true)
                const sl_t = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer sl_t.deinit(a);
                sl_t.ctx.enable_thinking = true;
                sl_t.ctx.skip_lm_head = true;
                const h_t = try sl_t.forward(ld.xfm, prompt);
                const t2_prefill_hash = try readBf16BitsHash(h_t, ld.xfm.s);
                _ = mlx.mlx_array_free(h_t);
                try testing.expect(t2_prefill_hash != stock_prefill_hash);
                sl_t.ctx.skip_lm_head = false;

                // Continue solo row A for 3 decode steps (always free logits promptly to release decode_logits_fixed ring!)
                for (0..3) |step| {
                    const logits = try sl_t.forward(ld.xfm, &.{dec_toks[step]});
                    defer _ = mlx.mlx_array_free(logits);
                    cold_after_prompt_hashes[step] = try readBf16BitsHash(logits, ld.xfm.s);
                    if (step < 2) {
                        solo_think_f32[step] = try readF32Owned(a, logits, ld.xfm.s);
                    }
                }
                // Prove router LoRA (`mlp.gate.lora_proj`) actually shifted logits vs zero-router control!
                try testing.expect(cold_after_prompt_hashes[0] != norouter_decode0_hash);
                try testing.expect(cold_after_prompt_hashes[0] != stock_decode_hashes[0]);

                // Solo row B (enable_thinking = false)
                const sl_nt = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer sl_nt.deinit(a);
                sl_nt.ctx.enable_thinking = false;
                sl_nt.ctx.skip_lm_head = true;
                const h_nt = try sl_nt.forward(ld.xfm, prompt);
                _ = mlx.mlx_array_free(h_nt);
                sl_nt.ctx.skip_lm_head = false;
                var nothink0_hash: u64 = 0;
                for (0..2) |step| {
                    const logits = try sl_nt.forward(ld.xfm, &.{dec_toks[step]});
                    defer _ = mlx.mlx_array_free(logits);
                    if (step == 0) nothink0_hash = try readBf16BitsHash(logits, ld.xfm.s);
                    solo_nothink_f32[step] = try readF32Owned(a, logits, ld.xfm.s);
                }
                // Thinking vs non-thinking must differ (LoopCD-Hidden gated by thinking_mask)!
                try testing.expect(cold_after_prompt_hashes[0] != nothink0_hash);

                // Joined 2-row decode (`forwardQwen4DecodeRows`) with MIXED thinking_mask (row 0 = true, row 1 = false)!
                const j0 = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer j0.deinit(a);
                const j1 = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer j1.deinit(a);
                j0.ctx.enable_thinking = true;
                j1.ctx.enable_thinking = false;
                j0.ctx.skip_lm_head = true;
                j1.ctx.skip_lm_head = true;
                const jh0 = try j0.forward(ld.xfm, prompt);
                _ = mlx.mlx_array_free(jh0);
                const jh1 = try j1.forward(ld.xfm, prompt);
                _ = mlx.mlx_array_free(jh1);
                j0.ctx.skip_lm_head = false;
                j1.ctx.skip_lm_head = false;

                for (0..2) |step| {
                    j0.bindPass(1);
                    j1.bindPass(1);
                    const next_toks = [_]u32{ @intCast(dec_toks[step]), @intCast(dec_toks[step]) };
                    const ctxs = [_]*trunk_mod.ForwardCtx{ &j0.ctx, &j1.ctx };
                    const joined_out = try qwen4_forward.forwardQwen4DecodeRows(ld.xfm, &next_toks, &ctxs, null);
                    defer {
                        for (joined_out) |v| _ = mlx.mlx_array_free(v);
                        a.free(joined_out);
                    }
                    const j0_f32 = try readF32Owned(a, joined_out[0], ld.xfm.s);
                    defer a.free(j0_f32);
                    const j1_f32 = try readF32Owned(a, joined_out[1], ld.xfm.s);
                    defer a.free(j1_f32);
                    try testing.expect(maxAbsDiff(solo_think_f32[step], j0_f32) <= 1e-3);
                    try testing.expect(maxAbsDiff(solo_nothink_f32[step], j1_f32) <= 1e-3);
                }

                // 4c. Prefix-cache RAM (`HotPrefixCache.commitWithSsm` + `lookupAndRestore`: latest cp AND earlier cp
                //     with non-zero `pos % qsa_ratio`) & SSD `DiskTier` restore -> match unsplit cold forward!
                {
                    // Build a 24-token sequence (`pos1 = 15` has `15 % 4 = 3` QSA leftover rows; `pos2 = 24` has `24 % 4 = 0`).
                    const pos1: usize = 15;
                    const pos2: usize = 24;
                    var seq24_i32: [pos2]i32 = undefined;
                    var seq24_u32: [pos2]u32 = undefined;
                    for (0..pos2) |i| {
                        const tok = ids[i % ids.len];
                        seq24_u32[i] = tok;
                        seq24_i32[i] = @intCast(tok);
                    }
                    // Cold baseline after pos1 = 15 (decode 2 tokens) and after pos2 = 24 (decode 2 tokens).
                    var cold15_hashes: [2]u64 = undefined;
                    {
                        const c15 = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                        defer c15.deinit(a);
                        c15.ctx.enable_thinking = true;
                        c15.ctx.skip_lm_head = true;
                        _ = mlx.mlx_array_free(try c15.forward(ld.xfm, seq24_i32[0..pos1]));
                        c15.ctx.skip_lm_head = false;
                        for (0..2) |step| {
                            const logits = try c15.forward(ld.xfm, &.{dec_toks[step]});
                            defer _ = mlx.mlx_array_free(logits);
                            cold15_hashes[step] = try readBf16BitsHash(logits, ld.xfm.s);
                        }
                    }

                    // 4c-1. Latest-checkpoint RAM `HotPrefixCache.restore` (`cps.len == 1`, `pos1 = 15`,
                    //       `qsaHistorySource == null` -> `applyQsaHistoryAt` NOT called -> `unpackPendingLoopExtra`
                    //       must split stacked `[1+E, ...]` `aux_state` and `qsa_pooled`!).
                    {
                        const snap15 = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                        defer snap15.deinit(a);
                        snap15.ctx.enable_thinking = true;
                        snap15.ctx.skip_lm_head = true;
                        _ = mlx.mlx_array_free(try snap15.forward(ld.xfm, seq24_i32[0..pos1]));

                        const cps1 = try a.alloc(trunk_mod.SSMCheckpoint, 1);
                        cps1[0] = (try qwen4_prefix.captureCheckpoint(a, ld.xfm, &snap15.ctx, pos1, false)).?;
                        try qwen4_qsa_state.attachQsaHistoryToLatest(cps1, snap15.entries, ld.xfm.s);

                        var hc_ram = pc.HotPrefixCache.initWithMem(a, 128, 0);
                        defer hc_ram.deinit();
                        hc_ram.qsa_history_required = true;
                        {
                            const wp = mlx.engine.widePhase();
                            defer wp.end();
                            _ = try hc_ram.commitWithSsm(&snap15.cache, seq24_u32[0..pos1], false, cps1, null, null);
                        }
                        try testing.expectEqual(@as(usize, 1), hc_ram.entries.items.len);

                        var q15_plus: [pos1 + 1]u32 = undefined;
                        @memcpy(q15_plus[0..pos1], seq24_u32[0..pos1]);
                        q15_plus[pos1] = @intCast(dec_toks[0]);

                        const ram_latest = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                        defer ram_latest.deinit(a);
                        ram_latest.ctx.enable_thinking = true;
                        const hit = blk_lu: {
                            const wp = mlx.engine.widePhase();
                            defer wp.end();
                            break :blk_lu try hc_ram.lookupAndRestore(&ram_latest.cache, &ram_latest.off, ram_latest.entries, ld.xfm.s, &q15_plus, false, 0, null, null);
                        };
                        try testing.expectEqual(pos1, hit.matched);
                        for (0..2) |step| {
                            const logits = try ram_latest.forward(ld.xfm, &.{dec_toks[step]});
                            defer _ = mlx.mlx_array_free(logits);
                            try testing.expectEqual(cold15_hashes[step], try readBf16BitsHash(logits, ld.xfm.s));
                        }
                    }

                    // 4c-2. Earlier-checkpoint RAM `HotPrefixCache.restore` (`cps = [cp@15, cp@24]`, restoring at
                    //       `pos1 = 15` with non-zero `15 % 4 = 3` while `cp@24` has `24 % 4 = 0` leftover rows so
                    //       `from_src == null` and `applyQsaHistoryAt` must split stacked `own` across passes!).
                    {
                        const snap24 = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                        defer snap24.deinit(a);
                        snap24.ctx.enable_thinking = true;
                        snap24.ctx.skip_lm_head = true;
                        _ = mlx.mlx_array_free(try snap24.forward(ld.xfm, seq24_i32[0..pos1]));
                        var cp15 = (try qwen4_prefix.captureCheckpoint(a, ld.xfm, &snap24.ctx, pos1, false)).?;
                        errdefer cp15.deinit(a);
                        _ = mlx.mlx_array_free(try snap24.forward(ld.xfm, seq24_i32[pos1..pos2]));
                        var cp24 = (try qwen4_prefix.captureCheckpoint(a, ld.xfm, &snap24.ctx, pos2, false)).?;
                        errdefer cp24.deinit(a);

                        const cps2 = try a.alloc(trunk_mod.SSMCheckpoint, 2);
                        cps2[0] = cp15;
                        cps2[1] = cp24;
                        try qwen4_qsa_state.attachQsaHistoryToLatest(cps2, snap24.entries, ld.xfm.s);

                        var hc_ram2 = pc.HotPrefixCache.initWithMem(a, 128, 0);
                        defer hc_ram2.deinit();
                        hc_ram2.qsa_history_required = true;
                        {
                            const wp = mlx.engine.widePhase();
                            defer wp.end();
                            _ = try hc_ram2.commitWithSsm(&snap24.cache, &seq24_u32, false, cps2, null, null);
                        }
                        try testing.expectEqual(@as(usize, 1), hc_ram2.entries.items.len);

                        // Query diverging at index 15 (`seq24_u32[15] ^ 1`) forces restore at earlier checkpoint `pos1 = 15`!
                        var q_div: [pos1 + 1]u32 = undefined;
                        @memcpy(q_div[0..pos1], seq24_u32[0..pos1]);
                        q_div[pos1] = seq24_u32[pos1] ^ 1;

                        const ram_early = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                        defer ram_early.deinit(a);
                        ram_early.ctx.enable_thinking = true;
                        const hit = blk_lu: {
                            const wp = mlx.engine.widePhase();
                            defer wp.end();
                            break :blk_lu try hc_ram2.lookupAndRestore(&ram_early.cache, &ram_early.off, ram_early.entries, ld.xfm.s, &q_div, false, 0, null, null);
                        };
                        try testing.expectEqual(pos1, hit.matched);
                        for (0..2) |step| {
                            const logits = try ram_early.forward(ld.xfm, &.{dec_toks[step]});
                            defer _ = mlx.mlx_array_free(logits);
                            try testing.expectEqual(cold15_hashes[step], try readBf16BitsHash(logits, ld.xfm.s));
                        }
                    }

                    // 4c-3. Corrupt/truncated quantized-KV U8 pack header must be rejected cleanly with `error.MlxError`.
                    {
                        const wp = mlx.engine.widePhase();
                        defer wp.end();
                        var bad_entry = trunk_mod.SSMCacheEntry{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
                        defer qwen4_qsa_state.ssmFreeQsaState(&bad_entry);
                        const le = try qwen4_qsa_state.ensureLoopLayerExtra(&bad_entry, a, 1, ld.xfm.cache.config);
                        var bad_hdr: [24]u8 = @splat(0);
                        std.mem.writeInt(u32, bad_hdr[0..4], 0x51344B56, .little);
                        std.mem.writeInt(u32, bad_hdr[4..8], 1, .little); // e_cnt = 1
                        std.mem.writeInt(u32, bad_hdr[8..12], 2, .little); // kv_h = 2
                        std.mem.writeInt(u32, bad_hdr[12..16], 16, .little); // pos = 16
                        std.mem.writeInt(u32, bad_hdr[16..20], 64, .little); // hd_q = 64
                        std.mem.writeInt(u32, bad_hdr[20..24], 4, .little); // ng = 4 -> requires > 24 bytes!
                        const host = mlx.engine.enter(ld.xfm.s);
                        le.pending_a = try mlx.newData(&bad_hdr, &[_]c_int{24}, .uint8);
                        le.pending_b = try mlx.newData(&bad_hdr, &[_]c_int{24}, .uint8);
                        host.end();
                        le.pending_is_qsa = true;
                        try expectError(error.MlxError, qwen4_qsa_state.unpackPendingLoopExtra(&bad_entry, ld.xfm.s));
                    }

                    // SSD DiskTier round-trip at MIN_PERSIST_TOKENS (512): also exercises wide-prefill loop kernels!
                    const ssd_len: usize = kv_disk_cache.MIN_PERSIST_TOKENS;
                    const p512_i32 = try a.alloc(i32, ssd_len);
                    defer a.free(p512_i32);
                    const p512_u32 = try a.alloc(u32, ssd_len);
                    defer a.free(p512_u32);
                    for (0..ssd_len) |i| {
                        const tok = ids[i % ids.len];
                        p512_u32[i] = tok;
                        p512_i32[i] = @intCast(tok);
                    }
                    const cold512 = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                    defer cold512.deinit(a);
                    cold512.ctx.enable_thinking = true;
                    cold512.ctx.skip_lm_head = true;
                    const pf_chunk: usize = @max(@as(usize, ld.config.static_prefill_chunk), 1);
                    var pf_off: usize = 0;
                    while (pf_off < ssd_len) {
                        const step = @min(pf_chunk, ssd_len - pf_off);
                        _ = mlx.mlx_array_free(try cold512.forward(ld.xfm, p512_i32[pf_off .. pf_off + step]));
                        pf_off += step;
                    }
                    cold512.ctx.skip_lm_head = false;

                    var cps512 = [_]trunk_mod.SSMCheckpoint{(try qwen4_prefix.captureCheckpoint(a, ld.xfm, &cold512.ctx, ssd_len, false)).?};
                    defer cps512[0].deinit(a);
                    try qwen4_qsa_state.attachQsaHistoryToLatest(&cps512, cold512.entries, ld.xfm.s);

                    var ssd_tmp = testing.tmpDir(.{ .iterate = true });
                    defer ssd_tmp.cleanup();
                    var ssd_buf: [512]u8 = undefined;
                    const ssd_base = ssd_buf[0..try ssd_tmp.dir.realPath(io, &ssd_buf)];
                    var hc_cache = pc.HotPrefixCache.initWithMem(a, 0, 0);
                    hc_cache.ssd_first = true;
                    hc_cache.disk = try kv_disk_cache.DiskTier.init(a, io, ssd_base, t2_key, 0, 128);
                    defer hc_cache.deinit();
                    hc_cache.disk.?.arrays_on = ld.xfm.s;
                    hc_cache.disk.?.ssd_first = true;
                    hc_cache.disk.?.ssm_max_per_entry = kv_disk_cache.SSM_DISK_MAX_PER_ENTRY;
                    hc_cache.disk.?.armTestSpace(256 << 30, 1 << 40);
                    {
                        const wp = mlx.engine.widePhase();
                        defer wp.end();
                        _ = try hc_cache.disk.?.appendCommit(cold512.cache.entries, ssd_len, cold512.cache.config, p512_u32, false, &cps512, ld.xfm.s);
                    }
                    try testing.expectEqual(@as(u64, 0), hc_cache.disk.?.writeErrors());
                    try testing.expectEqual(@as(usize, 1), hc_cache.disk.?.entries.items.len);

                    var cold512_hashes: [2]u64 = undefined;
                    for (0..2) |step| {
                        const logits = try cold512.forward(ld.xfm, &.{dec_toks[step]});
                        defer _ = mlx.mlx_array_free(logits);
                        cold512_hashes[step] = try readBf16BitsHash(logits, ld.xfm.s);
                    }

                    const ssd_slot = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                    defer ssd_slot.deinit(a);
                    ssd_slot.ctx.enable_thinking = true;
                    const restored_pos = blk_rst: {
                        const wp = mlx.engine.widePhase();
                        defer wp.end();
                        break :blk_rst try hc_cache.disk.?.restoreIntoHybrid(&ssd_slot.cache, ssd_slot.entries, 0, @intCast(ssd_len), ld.xfm.s);
                    };
                    try testing.expectEqual(@as(u32, @intCast(ssd_len)), restored_pos);
                    ssd_slot.off = ssd_len;
                    for (0..2) |step| {
                        const logits = try ssd_slot.forward(ld.xfm, &.{dec_toks[step]});
                        defer _ = mlx.mlx_array_free(logits);
                        try testing.expectEqual(cold512_hashes[step], try readBf16BitsHash(logits, ld.xfm.s));
                    }
                }

                // 4d. MTP verify block (4 tokens, capture_ssm_seq = true) + partial-accept rollback (accepted = 1)
                //     -> subsequent decode matches fresh sequential decode over `prompt + dec_toks[0..2]`!
                {
                    const v_slot = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                    defer v_slot.deinit(a);
                    v_slot.ctx.enable_thinking = true;
                    v_slot.ctx.skip_lm_head = true;
                    const vh = try v_slot.forward(ld.xfm, prompt);
                    _ = mlx.mlx_array_free(vh);
                    v_slot.ctx.skip_lm_head = false;

                    // Verify block of 4 tokens (`dec_toks[0..4]`) with SSM capture enabled.
                    v_slot.ctx.capture_ssm_seq = true;
                    const v_logits = try v_slot.forward(ld.xfm, &dec_toks);
                    _ = mlx.mlx_array_free(v_logits);
                    v_slot.ctx.capture_ssm_seq = false;

                    // Accept 1 draft token (keep 2 tokens: dec_toks[0], dec_toks[1]; roll back dec_toks[2], dec_toks[3]).
                    const accepted: u32 = 1;
                    const verify_len: u32 = 4;
                    const keep_len: usize = prompt_len + 1 + accepted;
                    {
                        const wp = mlx.engine.widePhase();
                        defer wp.end();
                        try v_slot.cache.truncate(keep_len, ld.xfm.s);
                        for (v_slot.entries) |*e| {
                            try trunk_mod.ssm_cache.ssmRollbackFromCaptureWith(e, accepted, verify_len, ld.xfm.s, &qwen4_qsa_state.ssm_hooks);
                        }
                    }
                    v_slot.off = keep_len;

                    // Decode dec_toks[2] after rollback -> must match cold sequential decode step 2 (`cold_after_prompt_hashes[2]`)!
                    const after_rb = try v_slot.forward(ld.xfm, &.{dec_toks[2]});
                    defer _ = mlx.mlx_array_free(after_rb);
                    try testing.expectEqual(cold_after_prompt_hashes[2], try readBf16BitsHash(after_rb, ld.xfm.s));
                }
            }

            // 4e. Solo (`joined <= 1`) plan recording with active loop (Issue #424 regression):
            //     must skip `.decode_padded` even when `qwen4_sched.batches` is true, recording
            //     cleanly with `joined <= 1`, 0 PlanEscape, and 0 late pipelines.
            {
                try testing.expect(qwen4_sched.batches(&ld.xfm.config));
                const solo_plans = try qwen4_plan.record(ld.xfm, a, 128, ld.xfm.cache.config, 1);
                defer {
                    solo_plans.deinit();
                    a.destroy(solo_plans);
                }
                try testing.expect(solo_plans.joined <= 1);
                try testing.expect(solo_plans.narrow.scratch > 0);
            }

            // 4f. Assert 0 late pipelines after sealLedger and 0 MLX calls on teardown!
            try testing.expectEqual(late_before, tensor_core.pipelines_late);
            closed = true;
            const mlx_calls = ld.close();
            try testing.expectEqual(@as(u64, 0), mlx_calls);
        }
    }.run);
}

test "qwen4 loop: T=3 sft_v21_t3 (rms_match + layer_tap + per_stream + F16 adapter) & depth>trained_passes clamping (QWEN4_STQ_TINY)" {
    try contract.qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();

            const prompt_len: usize = @min(ids.len, 12);
            const prompt = try a.alloc(i32, prompt_len);
            defer a.free(prompt);
            for (prompt, ids[0..prompt_len]) |*d, t| d.* = @intCast(t);
            const tok0 = prompt[2 % prompt_len];

            var geom: qwen4_loop.Geometry = undefined;
            {
                var probe: contract.Load = undefined;
                try probe.prepare(Q, dir, true);
                geom = geomOfConfig(&probe.config);
                probe.config.deinit(a);
            }

            const adapter_dir = try writeSyntheticAdapterDir(a, tmp.dir, "sft_v21_t3", geom, .{
                .seed = 0x5F72_1733,
                .num_passes = 3,
                .core_start = 3,
                .core_end = 6,
                .mixer_layers = &.{ 3, 5 },
                .mixer_source = .layer_tap,
                .s_hat_mode = .rms_match,
                .coda_lora_layers = 2,
                .coda_has_gate_lora = false,
                .cd_omega = 0.35,
                .cd_ref = .first,
                .cd_rms_mode = .per_stream,
                .has_dflash_bridges = false,
                .wdt = .float16,
            });
            defer a.free(adapter_dir);

            var t3_key: []u8 = &.{};
            defer a.free(t3_key);
            var t3_decode_hash: u64 = 0;

            // T = 3 served Cooler load with F16 adapter on BF16 model!
            {
                var ld: contract.Load = undefined;
                try ld.prepare(Q, dir, true);
                ld.config.loop.spec = .{ .dir = adapter_dir, .depth = 3 };
                ld.config.loop.source = .flag;
                try ld.loadServed(dir);
                var closed = false;
                defer if (!closed) {
                    _ = ld.close();
                };

                try testing.expect(ld.onEngine());
                try testing.expect(ld.config.loop.active);
                try testing.expectEqual(@as(u32, 3), ld.config.loop.depth);
                try testing.expectEqual(@as(u32, 3), ld.config.loop.trained_passes);
                try testing.expectApproxEqAbs(@as(f32, 0.35), ld.config.loop.cd_omega, 1e-6);
                try testing.expectEqual(loop_spec.CdRef.first, ld.config.loop.cd_ref);

                t3_key = (try prefix_arch.diskLayoutKey(a, &ld.config, dir, ld.xfm)).?;
                const late_before = tensor_core.pipelines_late;

                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);

                // CPU reference parity for `rms_match` + `per_stream` LoopCD + F16 adapter weights on BF16 streams!
                {
                    const wp = mlx.engine.widePhase();
                    defer wp.end();
                    const lp = qwen4_state.ofConst(ld.xfm).loop.?;
                    var loaded = try qwen4_loop.load(a, io, adapter_dir, geom);
                    defer loaded.deinit();

                    const rows: usize = 2;
                    const hc: usize = geom.hc_count;
                    const d: usize = geom.hidden_size;
                    var rng = std.Random.SplitMix64.init(0xCAFE_0003);
                    const anc_f32 = try a.alloc(f32, rows * hc * d);
                    defer a.free(anc_f32);
                    const prv_f32 = try a.alloc(f32, rows * hc * d);
                    defer a.free(prv_f32);
                    for (anc_f32) |*v| v.* = f32FromBf16(bf16FromF32(nextUnit(&rng, 1.0)));
                    for (prv_f32) |*v| v.* = f32FromBf16(bf16FromF32(nextUnit(&rng, 1.0)));

                    const sh = [_]c_int{ @intCast(rows), 1, @intCast(hc * d) };
                    const anc_arr = try makeArrFromF32(ld.xfm.s, anc_f32, &sh, .bfloat16);
                    defer _ = mlx.mlx_array_free(anc_arr);
                    const prv_arr = try makeArrFromF32(ld.xfm.s, prv_f32, &sh, .bfloat16);
                    defer _ = mlx.mlx_array_free(prv_arr);

                    const gpu_entry = try lp.applyEntry(ld.xfm.s, anc_arr, prv_arr, 2);
                    defer _ = mlx.mlx_array_free(gpu_entry);
                    const cpu_entry = try refWorkspaceEntry(a, &loaded, anc_f32, prv_f32, rows, 2);
                    defer a.free(cpu_entry);
                    const gpu_entry_f32 = try readF32Owned(a, gpu_entry, ld.xfm.s);
                    defer a.free(gpu_entry_f32);
                    try testing.expect(maxAbsDiff(cpu_entry, gpu_entry_f32) < 2.5e-2);

                    const gpu_cd = try lp.applyLoopCd(ld.xfm.s, anc_arr, prv_arr, 0b10);
                    defer _ = mlx.mlx_array_free(gpu_cd);
                    const cpu_cd = try refLoopCd(a, anc_f32, prv_f32, rows, hc, d, lp.cd_omega, 0b10, .per_stream);
                    defer a.free(cpu_cd);
                    const gpu_cd_f32 = try readF32Owned(a, gpu_cd, ld.xfm.s);
                    defer a.free(gpu_cd_f32);
                    try testing.expect(maxAbsDiff(cpu_cd, gpu_cd_f32) < 2e-2);
                }

                // Solo prefill + decode + joined mixed-mask decode.
                const sl0 = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer sl0.deinit(a);
                sl0.ctx.enable_thinking = true;
                sl0.ctx.skip_lm_head = true;
                const h0 = try sl0.forward(ld.xfm, prompt);
                _ = mlx.mlx_array_free(h0);
                sl0.ctx.skip_lm_head = false;
                const solo0 = try sl0.forward(ld.xfm, &.{tok0});
                defer _ = mlx.mlx_array_free(solo0);
                t3_decode_hash = try readBf16BitsHash(solo0, ld.xfm.s);

                const sl1 = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer sl1.deinit(a);
                sl1.ctx.enable_thinking = false;
                sl1.ctx.skip_lm_head = true;
                const h1 = try sl1.forward(ld.xfm, prompt);
                _ = mlx.mlx_array_free(h1);
                sl1.ctx.skip_lm_head = false;
                const solo1 = try sl1.forward(ld.xfm, &.{tok0});
                defer _ = mlx.mlx_array_free(solo1);

                const j0 = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer j0.deinit(a);
                const j1 = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer j1.deinit(a);
                j0.ctx.enable_thinking = true;
                j1.ctx.enable_thinking = false;
                j0.ctx.skip_lm_head = true;
                j1.ctx.skip_lm_head = true;
                _ = mlx.mlx_array_free(try j0.forward(ld.xfm, prompt));
                _ = mlx.mlx_array_free(try j1.forward(ld.xfm, prompt));
                j0.ctx.skip_lm_head = false;
                j1.ctx.skip_lm_head = false;

                j0.bindPass(1);
                j1.bindPass(1);
                const next_toks = [_]u32{ @intCast(tok0), @intCast(tok0) };
                const ctxs = [_]*trunk_mod.ForwardCtx{ &j0.ctx, &j1.ctx };
                const joined = try qwen4_forward.forwardQwen4DecodeRows(ld.xfm, &next_toks, &ctxs, null);
                defer {
                    for (joined) |v| _ = mlx.mlx_array_free(v);
                    a.free(joined);
                }
                try expectArraysClose(a, solo0, joined[0], ld.xfm.s, 1e-3);
                try expectArraysClose(a, solo1, joined[1], ld.xfm.s, 1e-3);

                try testing.expectEqual(late_before, tensor_core.pipelines_late);
                closed = true;
                try testing.expectEqual(@as(u64, 0), ld.close());
            }

            // T = 4 (> trained_passes = 3): pass weights clamp to pass 2, distinct diskLayoutKey, distinct output!
            {
                var ld: contract.Load = undefined;
                try ld.prepare(Q, dir, true);
                ld.config.loop.spec = .{ .dir = adapter_dir, .depth = 4 };
                ld.config.loop.source = .flag;
                try ld.loadServed(dir);
                defer _ = ld.close();

                try testing.expectEqual(@as(u32, 4), ld.config.loop.depth);
                try testing.expectEqual(@as(u32, 3), ld.config.loop.trained_passes);
                const t4_key = (try prefix_arch.diskLayoutKey(a, &ld.config, dir, ld.xfm)).?;
                defer a.free(t4_key);
                try testing.expect(!std.mem.eql(u8, t3_key, t4_key));

                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);

                const sl = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer sl.deinit(a);
                sl.ctx.enable_thinking = true;
                sl.ctx.skip_lm_head = true;
                _ = mlx.mlx_array_free(try sl.forward(ld.xfm, prompt));
                sl.ctx.skip_lm_head = false;
                const logits = try sl.forward(ld.xfm, &.{tok0});
                defer _ = mlx.mlx_array_free(logits);
                try testing.expect(try readBf16BitsHash(logits, ld.xfm.s) != t3_decode_hash);
            }
        }
    }.run);
}

test "qwen4 loop: v4 delta_rms_match entry/mixer parity (L=1, L=4, L=36), acc==0 zero-guard, sushi vs mlx bit-exact served logits, and 0 late pipelines (QWEN4_STQ_TINY)" {
    try contract.qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();

            const prompt_len: usize = @min(ids.len, 12);
            const prompt = try a.alloc(i32, prompt_len);
            defer a.free(prompt);
            for (prompt, ids[0..prompt_len]) |*d, t| d.* = @intCast(t);
            const tok0 = prompt[2 % prompt_len];

            var geom: qwen4_loop.Geometry = undefined;
            {
                var probe: contract.Load = undefined;
                try probe.prepare(Q, dir, true);
                geom = geomOfConfig(&probe.config);
                probe.config.deinit(a);
            }

            // Build paired v4 zero-LoRA adapters (`coda_lora_layers = 0`, 0 LoRA pairs):
            //   1. `sushi/default_t3` (`sushi_compat = true`, pre-folded raw keys)
            //   2. `mlx/default_t3`   (`sushi_compat = false`, raw + `*_tanh` keys)
            //   3. `zero_b`           (`delta_rms_match = true`, `entry_b_t == 0` / `mix_b_t == 0` for acc==0 zero-guard)
            const base_opts: SyntheticOpts = .{
                .seed = 0x0004_35BA,
                .num_passes = 3,
                .core_start = 3,
                .core_end = 6,
                .mixer_layers = &.{ 3, 5 },
                .mixer_source = .core_exit,
                .s_hat_mode = .rms_match,
                .coda_lora_layers = 0,
                .cd_omega = 0.0,
                .cd_ref = .first,
                .cd_rms_mode = .per_stream,
                .has_dflash_bridges = false,
                .delta_rms_match = true,
                .zero_loras = true,
                .wdt = .bfloat16,
            };
            var sushi_opts = base_opts;
            sushi_opts.sushi_compat = true;
            sushi_opts.emit_tanh_keys = false;
            var mlx_opts = base_opts;
            mlx_opts.sushi_compat = false;
            mlx_opts.emit_tanh_keys = true;
            var zero_opts = sushi_opts;
            zero_opts.zero_proj_b = true;

            const sushi_dir = try writeSyntheticAdapterDir(a, tmp.dir, "sushi_t3", geom, sushi_opts);
            defer a.free(sushi_dir);
            const mlx_dir = try writeSyntheticAdapterDir(a, tmp.dir, "mlx_t3", geom, mlx_opts);
            defer a.free(mlx_dir);
            const zero_dir = try writeSyntheticAdapterDir(a, tmp.dir, "zero_b_t3", geom, zero_opts);
            defer a.free(zero_dir);

            // 1. Resident byte estimates must match loaded.residentBytes() and be identical across sushi/ vs mlx/.
            var loaded_sushi = try qwen4_loop.load(a, io, sushi_dir, geom);
            defer loaded_sushi.deinit();
            var loaded_mlx = try qwen4_loop.load(a, io, mlx_dir, geom);
            defer loaded_mlx.deinit();
            try testing.expect(loaded_sushi.meta.delta_rms_match);
            try testing.expect(loaded_mlx.meta.delta_rms_match);
            try testing.expectEqual(loaded_sushi.residentBytes(), loaded_mlx.residentBytes());
            try testing.expectEqual(loaded_sushi.residentBytes(), try qwen4_loop.estimateResidentBytesFromDir(a, io, sushi_dir));
            try testing.expectEqual(loaded_mlx.residentBytes(), try qwen4_loop.estimateResidentBytesFromDir(a, io, mlx_dir));

            // 2. Served Cooler load on `sushi/default_t3`: verify CPU f32 parity at L=1, L=4, L=36,
            //    L=1 vs joined L=4 parity, solo & joined forward, 0 late pipelines, 0 MLX calls.
            var sushi_prefill_hash: u64 = 0;
            var sushi_decode_hash: u64 = 0;
            {
                var ld: contract.Load = undefined;
                try ld.prepare(Q, dir, true);
                ld.config.loop.spec = .{ .dir = sushi_dir, .depth = 3 };
                ld.config.loop.source = .flag;
                try ld.loadServed(dir);
                var closed = false;
                defer if (!closed) {
                    _ = ld.close();
                };

                try testing.expect(ld.onEngine());
                try testing.expect(ld.config.loop.active);
                try testing.expectEqual(@as(u32, 3), ld.config.loop.depth);
                const late_before = tensor_core.pipelines_late;

                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);

                // 2a. Explicit CPU F32 v4 reference parity at L=1, L=4 (decode arm) and L=36 (prefill arm) + L=1 vs L=4 parity!
                {
                    const wp = mlx.engine.widePhase();
                    defer wp.end();
                    const lp = qwen4_state.ofConst(ld.xfm).loop.?;
                    const hc: usize = geom.hc_count;
                    const d: usize = geom.hidden_size;

                    var l1_entry_f32: []f32 = &.{};
                    defer if (l1_entry_f32.len > 0) a.free(l1_entry_f32);
                    var l1_mix_f32: []f32 = &.{};
                    defer if (l1_mix_f32.len > 0) a.free(l1_mix_f32);

                    for ([_]usize{ 1, 4, 8, 36 }) |rows| {
                        var rng_a = std.Random.SplitMix64.init(0xD400_0001);
                        var rng_p = std.Random.SplitMix64.init(0xD400_0002);
                        const anc_f32 = try a.alloc(f32, rows * hc * d);
                        defer a.free(anc_f32);
                        const prv_f32 = try a.alloc(f32, rows * hc * d);
                        defer a.free(prv_f32);
                        for (anc_f32) |*v| v.* = f32FromBf16(bf16FromF32(nextUnit(&rng_a, 1.0)));
                        for (prv_f32) |*v| v.* = f32FromBf16(bf16FromF32(nextUnit(&rng_p, 1.0)));

                        const sh = [_]c_int{ @intCast(rows), 1, @intCast(hc * d) };
                        const anc_arr = try makeArrFromF32(ld.xfm.s, anc_f32, &sh, .bfloat16);
                        defer _ = mlx.mlx_array_free(anc_arr);
                        const prv_arr = try makeArrFromF32(ld.xfm.s, prv_f32, &sh, .bfloat16);
                        defer _ = mlx.mlx_array_free(prv_arr);

                        const gpu_entry = try lp.applyEntry(ld.xfm.s, anc_arr, prv_arr, 2);
                        defer _ = mlx.mlx_array_free(gpu_entry);
                        const cpu_entry = try refWorkspaceEntry(a, &loaded_sushi, anc_f32, prv_f32, rows, 2);
                        defer a.free(cpu_entry);
                        const gpu_entry_f32 = try readF32Owned(a, gpu_entry, ld.xfm.s);
                        defer a.free(gpu_entry_f32);
                        try testing.expect(maxAbsDiff(cpu_entry, gpu_entry_f32) < 2.5e-2);

                        var gpu_mix = try makeArrFromF32(ld.xfm.s, anc_f32, &sh, .bfloat16);
                        defer _ = mlx.mlx_array_free(gpu_mix);
                        try lp.applyCrossMixInto(ld.xfm.s, &gpu_mix, prv_arr, 3, 2);
                        const cpu_mix = try refCrossMix(a, &loaded_sushi, anc_f32, prv_f32, rows, 3, 2);
                        defer a.free(cpu_mix);
                        const gpu_mix_f32 = try readF32Owned(a, gpu_mix, ld.xfm.s);
                        defer a.free(gpu_mix_f32);
                        try testing.expect(maxAbsDiff(cpu_mix, gpu_mix_f32) < 2.5e-2);

                        if (rows == 1) {
                            l1_entry_f32 = try a.dupe(f32, gpu_entry_f32);
                            l1_mix_f32 = try a.dupe(f32, gpu_mix_f32);
                        } else if (rows == 4 or rows == 8) {
                            // Row 0 of joined L=4 and L=8 (crossing reduce.zig's 32-row threshold) must match solo L=1 bit-for-bit!
                            try testing.expectEqualSlices(f32, l1_entry_f32, gpu_entry_f32[0 .. hc * d]);
                            try testing.expectEqualSlices(f32, l1_mix_f32, gpu_mix_f32[0 .. hc * d]);
                        }
                    }
                }

                // 2b. Full solo prefill + decode + joined 2-row decode parity.
                const sl = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer sl.deinit(a);
                sl.ctx.enable_thinking = true;
                sl.ctx.skip_lm_head = true;
                const h0 = try sl.forward(ld.xfm, prompt);
                sushi_prefill_hash = try readBf16BitsHash(h0, ld.xfm.s);
                _ = mlx.mlx_array_free(h0);
                sl.ctx.skip_lm_head = false;
                const solo0 = try sl.forward(ld.xfm, &.{tok0});
                defer _ = mlx.mlx_array_free(solo0);
                sushi_decode_hash = try readBf16BitsHash(solo0, ld.xfm.s);

                const j0 = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer j0.deinit(a);
                const j1 = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer j1.deinit(a);
                j0.ctx.enable_thinking = true;
                j1.ctx.enable_thinking = true;
                j0.ctx.skip_lm_head = true;
                j1.ctx.skip_lm_head = true;
                _ = mlx.mlx_array_free(try j0.forward(ld.xfm, prompt));
                _ = mlx.mlx_array_free(try j1.forward(ld.xfm, prompt));
                j0.ctx.skip_lm_head = false;
                j1.ctx.skip_lm_head = false;
                j0.bindPass(1);
                j1.bindPass(1);
                const next_toks = [_]u32{ @intCast(tok0), @intCast(tok0) };
                const ctxs = [_]*trunk_mod.ForwardCtx{ &j0.ctx, &j1.ctx };
                const joined = try qwen4_forward.forwardQwen4DecodeRows(ld.xfm, &next_toks, &ctxs, null);
                defer {
                    for (joined) |v| _ = mlx.mlx_array_free(v);
                    a.free(joined);
                }
                try expectArraysClose(a, solo0, joined[0], ld.xfm.s, 1e-3);
                try expectArraysClose(a, solo0, joined[1], ld.xfm.s, 1e-3);

                try testing.expectEqual(late_before, tensor_core.pipelines_late);
                closed = true;
                try testing.expectEqual(@as(u64, 0), ld.close());
            }

            // 3. Served Cooler load on `mlx/default_t3`: MUST match `sushi/default_t3` BIT-FOR-BIT!
            {
                var ld: contract.Load = undefined;
                try ld.prepare(Q, dir, true);
                ld.config.loop.spec = .{ .dir = mlx_dir, .depth = 3 };
                ld.config.loop.source = .flag;
                try ld.loadServed(dir);
                var closed = false;
                defer if (!closed) {
                    _ = ld.close();
                };

                const late_before = tensor_core.pipelines_late;
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);

                const sl = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer sl.deinit(a);
                sl.ctx.enable_thinking = true;
                sl.ctx.skip_lm_head = true;
                const h0 = try sl.forward(ld.xfm, prompt);
                try testing.expectEqual(sushi_prefill_hash, try readBf16BitsHash(h0, ld.xfm.s));
                _ = mlx.mlx_array_free(h0);
                sl.ctx.skip_lm_head = false;
                const logits = try sl.forward(ld.xfm, &.{tok0});
                defer _ = mlx.mlx_array_free(logits);
                try testing.expectEqual(sushi_decode_hash, try readBf16BitsHash(logits, ld.xfm.s));

                try testing.expectEqual(late_before, tensor_core.pipelines_late);
                closed = true;
                try testing.expectEqual(@as(u64, 0), ld.close());
            }

            // 4. Zero-guard (`acc == 0` via `entry_b_t == 0` / `mix_b_t == 0`): zero NaN/Inf and exact CPU reference match!
            {
                var ld: contract.Load = undefined;
                try ld.prepare(Q, dir, true);
                ld.config.loop.spec = .{ .dir = zero_dir, .depth = 3 };
                ld.config.loop.source = .flag;
                try ld.loadServed(dir);
                var closed = false;
                defer if (!closed) {
                    _ = ld.close();
                };

                {
                    const turn = arch_handle.turnFor(ld.h, &ld.config);
                    defer turn.end();
                    const wp = mlx.engine.widePhase();
                    defer wp.end();
                    const lp = qwen4_state.ofConst(ld.xfm).loop.?;
                    var loaded_zero = try qwen4_loop.load(a, io, zero_dir, geom);
                    defer loaded_zero.deinit();

                    const rows: usize = 2;
                    const hc: usize = geom.hc_count;
                    const d: usize = geom.hidden_size;
                    var rng = std.Random.SplitMix64.init(0x2E80_0004);
                    const anc_f32 = try a.alloc(f32, rows * hc * d);
                    defer a.free(anc_f32);
                    const prv_f32 = try a.alloc(f32, rows * hc * d);
                    defer a.free(prv_f32);
                    for (anc_f32) |*v| v.* = f32FromBf16(bf16FromF32(nextUnit(&rng, 1.0)));
                    for (prv_f32) |*v| v.* = f32FromBf16(bf16FromF32(nextUnit(&rng, 1.0)));

                    const sh = [_]c_int{ @intCast(rows), 1, @intCast(hc * d) };
                    const anc_arr = try makeArrFromF32(ld.xfm.s, anc_f32, &sh, .bfloat16);
                    defer _ = mlx.mlx_array_free(anc_arr);
                    const prv_arr = try makeArrFromF32(ld.xfm.s, prv_f32, &sh, .bfloat16);
                    defer _ = mlx.mlx_array_free(prv_arr);

                    const gpu_entry = try lp.applyEntry(ld.xfm.s, anc_arr, prv_arr, 1);
                    defer _ = mlx.mlx_array_free(gpu_entry);
                    const cpu_entry = try refWorkspaceEntry(a, &loaded_zero, anc_f32, prv_f32, rows, 1);
                    defer a.free(cpu_entry);
                    const gpu_entry_f32 = try readF32Owned(a, gpu_entry, ld.xfm.s);
                    defer a.free(gpu_entry_f32);
                    for (gpu_entry_f32) |v| try testing.expect(std.math.isFinite(v));
                    try testing.expect(maxAbsDiff(cpu_entry, gpu_entry_f32) < 2e-2);

                    var gpu_mix = try makeArrFromF32(ld.xfm.s, anc_f32, &sh, .bfloat16);
                    defer _ = mlx.mlx_array_free(gpu_mix);
                    try lp.applyCrossMixInto(ld.xfm.s, &gpu_mix, prv_arr, 3, 1);
                    const cpu_mix = try refCrossMix(a, &loaded_zero, anc_f32, prv_f32, rows, 3, 1);
                    defer a.free(cpu_mix);
                    const gpu_mix_f32 = try readF32Owned(a, gpu_mix, ld.xfm.s);
                    defer a.free(gpu_mix_f32);
                    for (gpu_mix_f32) |v| try testing.expect(std.math.isFinite(v));
                    try testing.expect(maxAbsDiff(cpu_mix, gpu_mix_f32) < 2e-2);
                }
                closed = true;
                try testing.expectEqual(@as(u64, 0), ld.close());
            }
        }
    }.run);
}

test "MTP partial-accept rollback rewinds extra-pass GDN and extra_kv when indexer_budget == 0" {
    const ssm_cache = @import("../ssm_cache.zig");
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    mlx.engine.hold();
    defer arch_handle.engineHoldEnd();

    const a = testing.allocator;
    const s = mlx.engine.stream();
    const wp = mlx.engine.widePhase();
    defer wp.end();

    var entries: [2]trunk_mod.SSMCacheEntry = .{
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true },
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
    };
    defer for (&entries) |*e| {
        ssm_cache.ssmFreeSpecCapture(e);
        ssm_cache.ssmFreeFixed(e);
        if (e.conv_state.ctx != null) _ = mlx.mlx_array_free(e.conv_state);
        if (e.ssm_state.ctx != null) _ = mlx.mlx_array_free(e.ssm_state);
        qwen4_qsa_state.ssmFreeQsaState(e);
    };

    // Layer 0: core GDN layer with extra-pass recurrent state + spec_state_seq [verify_len=4, 1, 2, 4, 4]
    // where step t holds value (10 + t). Current ssm_state sits at step 3 (13.0).
    const zeros_conv: [24]f32 = @splat(0);
    const zeros_ssm: [32]f32 = @splat(0);
    entries[0].conv_state = try makeArrFromF32(s, &zeros_conv, &.{ 1, 3, 8 }, .bfloat16);
    entries[0].ssm_state = try makeArrFromF32(s, &zeros_ssm, &.{ 1, 2, 4, 4 }, .float32);

    const le_gdn = try qwen4_qsa_state.ensureLoopLayerExtra(&entries[0], a, 1, null);
    var xs = &le_gdn.extra_ssm[0];
    xs.initialized = true;
    xs.conv_state = try makeArrFromF32(s, &zeros_conv, &.{ 1, 3, 8 }, .bfloat16);
    const ssm_end: [32]f32 = @splat(13.0);
    xs.ssm_state = try makeArrFromF32(s, &ssm_end, &.{ 1, 2, 4, 4 }, .float32);
    var seq_buf: [4 * 32]f32 = undefined;
    for (0..4) |t| {
        @memset(seq_buf[t * 32 ..][0..32], 10.0 + @as(f32, @floatFromInt(t)));
    }
    xs.spec_state_seq = try makeArrFromF32(s, &seq_buf, &.{ 4, 1, 2, 4, 4 }, .float32);
    const conv_in_buf: [7 * 8]f32 = @splat(0);
    xs.spec_conv_input = try makeArrFromF32(s, &conv_in_buf, &.{ 1, 7, 8 }, .bfloat16);

    // Layer 1: core full-attention layer with indexer_budget == 0 (no QSA aux_state / qsa_pooled),
    // holding extra_kv at offset 8 (4 prefix + 4 verify tokens).
    const le_attn = try qwen4_qsa_state.ensureLoopLayerExtra(&entries[1], a, 1, .{ .scheme = .off, .bits = 8, .group_size = 64 });
    le_attn.extra_kv.?.bound(16);
    const kv_buf: [1 * 2 * 8 * 16]f32 = @splat(1.0);
    const k_arr = try makeArrFromF32(s, &kv_buf, &.{ 1, 2, 8, 16 }, .bfloat16);
    defer _ = mlx.mlx_array_free(k_arr);
    const v_arr = try makeArrFromF32(s, &kv_buf, &.{ 1, 2, 8, 16 }, .bfloat16);
    defer _ = mlx.mlx_array_free(v_arr);
    var view = try le_attn.extra_kv.?.update(0, k_arr, v_arr, s, 0);
    view.deinit();
    try testing.expectEqual(@as(usize, 8), le_attn.extra_kv.?.entries[0].offset);

    try qwen4_qsa_state.linkLoopRollbackPeers(&entries, a, 1, 0, 2);
    const accepted: u32 = 1;
    const verify_len: u32 = 4;
    for (&entries) |*e| {
        try ssm_cache.ssmRollbackFromCaptureWith(e, accepted, verify_len, s, &qwen4_qsa_state.ssm_hooks);
    }

    const got_ssm = try readF32Owned(a, xs.ssm_state, s);
    defer a.free(got_ssm);
    try testing.expectEqual(@as(usize, 6), le_attn.extra_kv.?.entries[0].offset);
    try testing.expect(@abs(got_ssm[0] - 11.0) < 1e-3);
}

test "ensureQsaLayerFixed preserves live entry.qsa_pooled and qa.pooled_blocks on fault" {
    try mlx.requireGpu();
    const mlx_pages = @import("../mlx_pages.zig");
    const qwen4_store = @import("qwen4_store.zig");

    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer test_support.restoreEngine(eng_was);
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const wide = tensor_core.widePhase();
    defer wide.end();

    const cfg: model_mod.ModelConfig = .{
        .model_type = "qwen4_exp",
        .indexer_head_dim = 128,
        .indexer_n_heads = 4,
        .indexer_compress_ratio = 4,
        .indexer_budget = 256,
    };
    var entries: [1]trunk_mod.SSMCacheEntry = .{.{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = false,
        .qsa_ratio = 4,
    }};
    defer qwen4_qsa_state.ssmFreeQsaState(&entries[0]);

    // Seed 64 pooled blocks and initialize `pooled_buf` via a first `ensureQsaLayerFixed` call.
    {
        var pooled = try mlx_pages.inPlaceBuffer(&.{ 1, 64, 128 }, .bfloat16, s);
        errdefer pooled.deinit();
        try mlx.check(mlx.mlx_array_eval(pooled.array));
        entries[0].qsa_pooled = pooled.array;
        pooled = .none;
        var aux = try mlx_pages.ringBuffer(&.{ 1, 4, 128 }, .bfloat16, s);
        errdefer aux.deinit();
        try mlx.check(mlx.mlx_array_eval(aux.array));
        entries[0].aux_state = aux.array;
        aux = .none;
    }
    qwen4_qsa_state.reserveQsaHistory(&entries, .{ .reserve = 1024, .end = 1024 });
    try qwen4_store.ensureQsaLayerFixed(&entries[0], 1, 128, 4, 4, 1024, &cfg, false, s);
    const qa = qwen4_qsa_state.qsaAccel(&entries[0]);
    try testing.expect(entries[0].qsa_pooled.ctx != null);
    try testing.expectEqual(@as(c_int, 64), mlx.getShape(entries[0].qsa_pooled)[1]);
    try testing.expectEqual(@as(c_int, 64), qa.pooled_blocks);

    // 1. Unshared steady-state call at same reach performs zero destructive frees/re-slices and leaves live state intact.
    {
        mlx.fault.arm(1);
        defer {
            mlx.fault.disarm();
            mlx.dropLatchedErrorUnless(false);
        }
        try qwen4_store.ensureQsaLayerFixed(&entries[0], 1, 128, 4, 4, 1024, &cfg, false, s);
        try testing.expect(!mlx.fault.didFire());
        try testing.expect(entries[0].qsa_pooled.ctx != null);
        try testing.expectEqual(@as(c_int, 64), mlx.getShape(entries[0].qsa_pooled)[1]);
        try testing.expectEqual(@as(c_int, 64), qa.pooled_blocks);
    }

    // 2. Externally-shared `pooled_buf` (simulating a RAM prefix-cache snapshot) triggers detach;
    //    injecting a Cooler pool fault must leave live `entry.qsa_pooled` and `qa.pooled_blocks` intact.
    var ext_snap = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ext_snap);
    try mlx.check(mlx.mlx_array_set(&ext_snap, entries[0].qsa_pooled));
    try testing.expect(!try mlx.engine.soleWithView(qa.pooled_buf.array, entries[0].qsa_pooled));

    {
        mlx.engine.fault.arm(1);
        defer {
            mlx.engine.fault.disarm();
            mlx.dropLatchedErrorUnless(false);
            mlx.engine.close();
            mlx.engine.trim();
        }
        const err_res = qwen4_store.ensureQsaLayerFixed(&entries[0], 1, 128, 4, 4, 1024, &cfg, false, s);
        try testing.expect(!mlx.engine.fault.armed());
        try expectError(error.MlxError, err_res);
        try testing.expect(entries[0].qsa_pooled.ctx != null);
        try testing.expectEqual(@as(c_int, 64), mlx.getShape(entries[0].qsa_pooled)[1]);
        try testing.expectEqual(@as(c_int, 64), qa.pooled_blocks);
    }

    // 3. Sweep `mlx.fault` across every fallible op in the detach path (including `mlx_slice` after
    //    `new_pooled.write`, catching any `updated` double-free) and verify live state stays intact,
    //    then let the final iteration succeed and detach cleanly onto a sole buffer.
    var fault_sites: usize = 0;
    for (1..10) |k| {
        mlx.fault.arm(@intCast(k));
        defer {
            mlx.fault.disarm();
            mlx.dropLatchedErrorUnless(false);
            mlx.engine.close();
            mlx.engine.trim();
        }
        const res = qwen4_store.ensureQsaLayerFixed(&entries[0], 1, 128, 4, 4, 1024, &cfg, false, s);
        if (!mlx.fault.didFire()) {
            try res;
            break;
        }
        fault_sites += 1;
        try expectError(error.MlxError, res);
        try testing.expect(entries[0].qsa_pooled.ctx != null);
        try testing.expectEqual(@as(c_int, 64), mlx.getShape(entries[0].qsa_pooled)[1]);
        try testing.expectEqual(@as(c_int, 64), qa.pooled_blocks);
    }
    try testing.expect(fault_sites >= 3);
    try testing.expect(entries[0].qsa_pooled.ctx != null);
    try testing.expectEqual(@as(c_int, 64), mlx.getShape(entries[0].qsa_pooled)[1]);
    try testing.expectEqual(@as(c_int, 64), qa.pooled_blocks);
    try testing.expect(try mlx.engine.soleWithView(qa.pooled_buf.array, entries[0].qsa_pooled));

    // 5. `soleWithView` self-alias and distinct-store soundness checks:
    //    - same handle unshared (`refs == 1`) -> true;
    //    - same handle externally shared (`refs == 2`) -> false;
    //    - distinct backing stores -> false.
    {
        var solo = try mlx_pages.inPlaceBuffer(&.{ 1, 8, 128 }, .bfloat16, s);
        defer solo.deinit();
        try mlx.check(mlx.mlx_array_eval(solo.array));
        try testing.expect(try mlx.engine.soleWithView(solo.array, solo.array));
        try testing.expect(!try mlx.engine.soleWithView(solo.array, qa.pooled_buf.array));

        var alias = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(alias);
        try mlx.check(mlx.mlx_array_set(&alias, solo.array));
        try testing.expect(!try mlx.engine.soleWithView(solo.array, solo.array));
    }
}

test "qwen4 loop checkpoint: lend/commit QSA history preserves captured core-GDN extra-pass states and populates handOverSsmCheckpoint end-point" {
    const ssm_cache = @import("../ssm_cache.zig");
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    mlx.engine.hold();
    defer arch_handle.engineHoldEnd();

    const a = testing.allocator;
    const s = mlx.engine.stream();
    const wp = mlx.engine.widePhase();
    defer wp.end();

    const pos_p: usize = 10;
    const pos_pk: usize = 14;
    const ratio: c_int = 4;
    const extra_cnt: usize = 2;

    var live: [2]trunk_mod.SSMCacheEntry = .{
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true },
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false, .qsa_ratio = ratio, .qsa_hist_rows = @intCast(pos_p) },
    };
    defer for (&live) |*e| {
        if (e.conv_state.ctx != null) _ = mlx.mlx_array_free(e.conv_state);
        if (e.ssm_state.ctx != null) _ = mlx.mlx_array_free(e.ssm_state);
        qwen4_qsa_state.ssmFreeQsaState(e);
    };

    // Layer 0: core GDN at pos = P with distinct pass-0 and extra-pass sentinel values.
    const conv0_p: [24]f32 = @splat(1.0);
    const ssm0_p: [32]f32 = @splat(10.0);
    live[0].conv_state = try makeArrFromF32(s, &conv0_p, &.{ 1, 3, 8 }, .bfloat16);
    live[0].ssm_state = try makeArrFromF32(s, &ssm0_p, &.{ 1, 2, 4, 4 }, .float32);
    const le_gdn = try qwen4_qsa_state.ensureLoopLayerExtra(&live[0], a, extra_cnt, null);
    for (le_gdn.extra_ssm, 0..) |*xs, i| {
        xs.initialized = true;
        const cv: [24]f32 = @splat(11.0 + @as(f32, @floatFromInt(i)));
        const sv: [32]f32 = @splat(101.0 + @as(f32, @floatFromInt(i)));
        xs.conv_state = try makeArrFromF32(s, &cv, &.{ 1, 3, 8 }, .bfloat16);
        xs.ssm_state = try makeArrFromF32(s, &sv, &.{ 1, 2, 4, 4 }, .float32);
    }

    // Layer 1: core QSA at pos = P (non-block-aligned so leftover rows > 0) with pooled bank + extra-pass KV & history.
    const qsa_aux_p: [1 * 10 * 16]f32 = @splat(3.0);
    const qsa_pool_p: [1 * 2 * 16]f32 = @splat(4.0);
    live[1].aux_state = try makeArrFromF32(s, &qsa_aux_p, &.{ 1, 10, 16 }, .float32);
    live[1].qsa_pooled = try makeArrFromF32(s, &qsa_pool_p, &.{ 1, 2, 16 }, .float32);
    const le_qsa = try qwen4_qsa_state.ensureLoopLayerExtra(&live[1], a, extra_cnt, .{ .scheme = .off, .bits = 8, .group_size = 64 });
    le_qsa.extra_kv.?.bound(16);
    for (le_qsa.extra_ssm, 0..) |*xs, i| {
        xs.qsa_ratio = ratio;
        xs.qsa_hist_rows = @intCast(pos_p);
        const ex_aux: [1 * 10 * 16]f32 = @splat(30.0 + @as(f32, @floatFromInt(i)));
        const ex_pool: [1 * 2 * 16]f32 = @splat(40.0 + @as(f32, @floatFromInt(i)));
        xs.aux_state = try makeArrFromF32(s, &ex_aux, &.{ 1, 10, 16 }, .float32);
        xs.qsa_pooled = try makeArrFromF32(s, &ex_pool, &.{ 1, 2, 16 }, .float32);
        const kv_p: [1 * 2 * 10 * 16]f32 = @splat(50.0 + @as(f32, @floatFromInt(i)));
        const k_arr = try makeArrFromF32(s, &kv_p, &.{ 1, 2, 10, 16 }, .bfloat16);
        defer _ = mlx.mlx_array_free(k_arr);
        const v_arr = try makeArrFromF32(s, &kv_p, &.{ 1, 2, 10, 16 }, .bfloat16);
        defer _ = mlx.mlx_array_free(v_arr);
        var vw = try le_qsa.extra_kv.?.update(@intCast(i), k_arr, v_arr, s, 0);
        vw.deinit();
    }

    // 1. Capture checkpoint at pos = P (mirroring `qwen4_prefix.captureCheckpoint`).
    var cps_p = [_]trunk_mod.SSMCheckpoint{
        try ssm_cache.captureSsmCheckpointWith(a, &live, pos_p, s, &qwen4_qsa_state.ssm_hooks),
    };
    defer cps_p[0].deinit(a);
    try qwen4_qsa_state.attachLoopExtraToCheckpoint(&cps_p[0], &live, s);

    // Record captured QSA extra-pass KV handles so we verify they are not redundantly re-packed.
    const saved_qsa_k_ctx = cps_p[0].layers[1].conv_state.ctx;
    const saved_qsa_v_ctx = cps_p[0].layers[1].ssm_state.ctx;
    try testing.expect(saved_qsa_k_ctx != null and saved_qsa_v_ctx != null);
    try testing.expectEqual(@as(c_int, 1 + extra_cnt), mlx.getShape(cps_p[0].layers[1].aux_state)[0]);

    // 2. Advance `live` from P = 10 to P + K = 14 with distinct future sentinel states!
    const conv0_pk: [24]f32 = @splat(2.0);
    const ssm0_pk: [32]f32 = @splat(20.0);
    _ = mlx.mlx_array_free(live[0].conv_state);
    _ = mlx.mlx_array_free(live[0].ssm_state);
    live[0].conv_state = try makeArrFromF32(s, &conv0_pk, &.{ 1, 3, 8 }, .bfloat16);
    live[0].ssm_state = try makeArrFromF32(s, &ssm0_pk, &.{ 1, 2, 4, 4 }, .float32);
    for (le_gdn.extra_ssm, 0..) |*xs, i| {
        _ = mlx.mlx_array_free(xs.conv_state);
        _ = mlx.mlx_array_free(xs.ssm_state);
        const cv: [24]f32 = @splat(21.0 + @as(f32, @floatFromInt(i)));
        const sv: [32]f32 = @splat(201.0 + @as(f32, @floatFromInt(i)));
        xs.conv_state = try makeArrFromF32(s, &cv, &.{ 1, 3, 8 }, .bfloat16);
        xs.ssm_state = try makeArrFromF32(s, &sv, &.{ 1, 2, 4, 4 }, .float32);
    }

    const qsa_aux_pk: [1 * 14 * 16]f32 = @splat(5.0);
    const qsa_pool_pk: [1 * 3 * 16]f32 = @splat(6.0);
    _ = mlx.mlx_array_free(live[1].aux_state);
    _ = mlx.mlx_array_free(live[1].qsa_pooled);
    live[1].aux_state = try makeArrFromF32(s, &qsa_aux_pk, &.{ 1, 14, 16 }, .float32);
    live[1].qsa_pooled = try makeArrFromF32(s, &qsa_pool_pk, &.{ 1, 3, 16 }, .float32);
    live[1].qsa_hist_rows = @intCast(pos_pk);
    for (le_qsa.extra_ssm, 0..) |*xs, i| {
        _ = mlx.mlx_array_free(xs.aux_state);
        _ = mlx.mlx_array_free(xs.qsa_pooled);
        xs.qsa_hist_rows = @intCast(pos_pk);
        const ex_aux: [1 * 14 * 16]f32 = @splat(35.0 + @as(f32, @floatFromInt(i)));
        const ex_pool: [1 * 3 * 16]f32 = @splat(45.0 + @as(f32, @floatFromInt(i)));
        xs.aux_state = try makeArrFromF32(s, &ex_aux, &.{ 1, 14, 16 }, .float32);
        xs.qsa_pooled = try makeArrFromF32(s, &ex_pool, &.{ 1, 3, 16 }, .float32);
        const kv_add: [1 * 2 * 4 * 16]f32 = @splat(60.0 + @as(f32, @floatFromInt(i)));
        const k_arr = try makeArrFromF32(s, &kv_add, &.{ 1, 2, 4, 16 }, .bfloat16);
        defer _ = mlx.mlx_array_free(k_arr);
        const v_arr = try makeArrFromF32(s, &kv_add, &.{ 1, 2, 4, 16 }, .bfloat16);
        defer _ = mlx.mlx_array_free(v_arr);
        var vw = try le_qsa.extra_kv.?.update(@intCast(i), k_arr, v_arr, s, 0);
        vw.deinit();
    }

    // 3. `lendQsaHistoryToLatest` + `dropQsaHistory` must keep `cp@P`'s extra-pass GDN states untouched (11/12, 101/102)
    //    and preserve packed QSA extra-pass KV handles while dropping only QSA pooled banks.
    try qwen4_qsa_state.lendQsaHistoryToLatest(&cps_p, &live, s);
    try testing.expectEqual(saved_qsa_k_ctx, cps_p[0].layers[1].conv_state.ctx);
    try testing.expectEqual(saved_qsa_v_ctx, cps_p[0].layers[1].ssm_state.ctx);
    qwen4_qsa_state.dropQsaHistory(&cps_p[0]);
    try testing.expect(cps_p[0].layers[0].aux_state.ctx != null);
    try testing.expect(cps_p[0].layers[0].qsa_pooled.ctx != null);
    try testing.expect(cps_p[0].layers[1].qsa_pooled.ctx == null);
    try testing.expectEqual(saved_qsa_k_ctx, cps_p[0].layers[1].conv_state.ctx);
    try testing.expectEqual(saved_qsa_v_ctx, cps_p[0].layers[1].ssm_state.ctx);

    {
        const got_c = try readF32Owned(a, cps_p[0].layers[0].aux_state, s);
        defer a.free(got_c);
        const got_s = try readF32Owned(a, cps_p[0].layers[0].qsa_pooled, s);
        defer a.free(got_s);
        try testing.expect(@abs(got_c[0] - 11.0) < 1e-3);
        try testing.expect(@abs(got_c[24] - 12.0) < 1e-3);
        try testing.expect(@abs(got_s[0] - 101.0) < 1e-3);
        try testing.expect(@abs(got_s[32] - 102.0) < 1e-3);
    }

    // 4. `commitQsaHistoryToLatest` on `cp@P` must ALSO preserve `cp@P`'s extra-pass GDN states (NOT P + K!).
    try qwen4_qsa_state.commitQsaHistoryToLatest(&cps_p, &live, s);
    try testing.expectEqual(saved_qsa_k_ctx, cps_p[0].layers[1].conv_state.ctx);
    try testing.expectEqual(saved_qsa_v_ctx, cps_p[0].layers[1].ssm_state.ctx);
    try testing.expect(cps_p[0].layers[1].qsa_pooled.ctx != null);
    try testing.expectEqual(@as(c_int, 2), mlx.getShape(cps_p[0].layers[1].qsa_pooled)[1]);
    {
        const got_c = try readF32Owned(a, cps_p[0].layers[0].aux_state, s);
        defer a.free(got_c);
        const got_s = try readF32Owned(a, cps_p[0].layers[0].qsa_pooled, s);
        defer a.free(got_s);
        try testing.expect(@abs(got_c[0] - 11.0) < 1e-3);
        try testing.expect(@abs(got_c[24] - 12.0) < 1e-3);
        try testing.expect(@abs(got_s[0] - 101.0) < 1e-3);
        try testing.expect(@abs(got_s[32] - 102.0) < 1e-3);
    }

    // 5. A fresh `handOverSsmCheckpoint` end-point at P + K (null extra-pass fields) MUST receive the P + K states!
    var cps_end = [_]trunk_mod.SSMCheckpoint{
        try ssm_cache.handOverSsmCheckpointWith(a, &live, pos_pk, s, &qwen4_qsa_state.ssm_hooks),
    };
    defer cps_end[0].deinit(a);
    try testing.expect(cps_end[0].layers[0].aux_state.ctx == null);
    try testing.expect(cps_end[0].layers[0].qsa_pooled.ctx == null);
    try testing.expect(cps_end[0].layers[1].conv_state.ctx == null);
    try testing.expect(cps_end[0].layers[1].ssm_state.ctx == null);
    try testing.expectEqual(@as(c_int, 1), mlx.getShape(cps_end[0].layers[1].aux_state)[0]);

    try qwen4_qsa_state.commitQsaHistoryToLatest(&cps_end, &live, s);
    try testing.expect(cps_end[0].layers[0].aux_state.ctx != null);
    try testing.expect(cps_end[0].layers[0].qsa_pooled.ctx != null);
    try testing.expect(cps_end[0].layers[1].conv_state.ctx != null);
    try testing.expect(cps_end[0].layers[1].ssm_state.ctx != null);
    try testing.expectEqual(@as(c_int, 1 + extra_cnt), mlx.getShape(cps_end[0].layers[1].aux_state)[0]);
    try testing.expectEqual(@as(c_int, 3), mlx.getShape(cps_end[0].layers[1].qsa_pooled)[1]);
    {
        const got_c = try readF32Owned(a, cps_end[0].layers[0].aux_state, s);
        defer a.free(got_c);
        const got_s = try readF32Owned(a, cps_end[0].layers[0].qsa_pooled, s);
        defer a.free(got_s);
        try testing.expect(@abs(got_c[0] - 21.0) < 1e-3);
        try testing.expect(@abs(got_c[24] - 22.0) < 1e-3);
        try testing.expect(@abs(got_s[0] - 201.0) < 1e-3);
        try testing.expect(@abs(got_s[32] - 202.0) < 1e-3);
    }
}

test "qwen4_moe: fused loraUpPairSwigluStacked / loraUpPairSwiglu matches unfused shared-expert LoRA across stacked, zero-slice, single-sided, and non-adjacent layouts" {
    const qwen4_common = @import("qwen4_common.zig");
    const qwen4_moe = @import("qwen4_moe.zig");

    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    mlx.engine.hold();
    defer arch_handle.engineHoldEnd();

    const a = testing.allocator;
    const s = mlx.engine.stream();
    const wp = mlx.engine.widePhase();
    defer wp.end();

    const D: c_int = 64;
    const SH: c_int = 128;
    const r_g: c_int = 4;
    const r_u: c_int = 4;
    const r_m: c_int = 4;

    var rng = std.Random.SplitMix64.init(0x5E4E_D001);
    const makeBf16 = struct {
        fn f(al: std.mem.Allocator, st: mlx.mlx_stream, r: *std.Random.SplitMix64, shape: []const c_int, scale: f32) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try al.alloc(f32, n);
            defer al.free(buf);
            for (buf) |*v| v.* = f32FromBf16(bf16FromF32(nextUnit(r, scale)));
            return makeArrFromF32(st, buf, shape, .bfloat16);
        }
    }.f;

    const sg_w = try makeBf16(a, s, &rng, &.{ D, SH }, 0.1);
    defer _ = mlx.mlx_array_free(sg_w);
    const su_w = try makeBf16(a, s, &rng, &.{ D, SH }, 0.1);
    defer _ = mlx.mlx_array_free(su_w);

    const a_full = try makeBf16(a, s, &rng, &.{ r_m + r_g + r_u, D }, 0.08);
    defer _ = mlx.mlx_array_free(a_full);
    const a_gu = try makeBf16(a, s, &rng, &.{ r_g + r_u, D }, 0.08);
    defer _ = mlx.mlx_array_free(a_gu);
    const b_g = try makeBf16(a, s, &rng, &.{ r_g, SH }, 0.08);
    defer _ = mlx.mlx_array_free(b_g);
    const b_u = try makeBf16(a, s, &rng, &.{ r_u, SH }, 0.08);
    defer _ = mlx.mlx_array_free(b_u);

    var tr = test_support.testTrunk("qwen4_exp");
    tr.allocator = a;
    tr.s = s;
    tr.config.hidden_size = @intCast(D);
    tr.config.shared_expert_intermediate_size = @intCast(SH);

    const Case = enum { stacked_with_router_off, zero_slice_coda, gate_only, up_only, non_adjacent };
    const prev_st = qwen4_common.qwen4_standin_override;
    defer qwen4_common.qwen4_standin_override = prev_st;
    qwen4_common.qwen4_standin_override = .{};

    // Test direct `applySharedGateUpSwiglu` parity against unfused `applyStackedMidUpInto(sg) + applyStackedMidUpInto(su) + swiglu(sg, su)`
    // across decode (`L=1`), verify (`L=8`), and joined 24-row (`L=24`) shapes.
    for ([_]c_int{ 1, 8, 24 }) |seq| {
        const x = try makeBf16(a, s, &rng, &.{ 1, seq, D }, 0.75);
        defer _ = mlx.mlx_array_free(x);
        var sg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sg);
        try mlx.check(mlx.mlx_matmul(&sg, x, sg_w, s));
        var su = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(su);
        try mlx.check(mlx.mlx_matmul(&su, x, su_w, s));

        for ([_]Case{ .stacked_with_router_off, .zero_slice_coda, .gate_only, .up_only, .non_adjacent }) |c| {
            var lora: qwen4_common.LayerLoraGpu = .{};
            switch (c) {
                .stacked_with_router_off => {
                    lora.moe_in_a_t = a_full;
                    lora.shared_gate = .{ .b = b_g, .rank = r_g, .r_off = r_m };
                    lora.shared_up = .{ .b = b_u, .rank = r_u, .r_off = r_m + r_g };
                },
                .zero_slice_coda => {
                    lora.moe_in_a_t = a_gu;
                    lora.shared_gate = .{ .b = b_g, .rank = r_g, .r_off = 0 };
                    lora.shared_up = .{ .b = b_u, .rank = r_u, .r_off = r_g };
                },
                .gate_only => {
                    lora.moe_in_a_t = a_gu;
                    lora.shared_gate = .{ .b = b_g, .rank = r_g, .r_off = 0 };
                },
                .up_only => {
                    lora.moe_in_a_t = a_gu;
                    lora.shared_up = .{ .b = b_u, .rank = r_u, .r_off = r_g };
                },
                .non_adjacent => {
                    lora.moe_in_a_t = a_full;
                    lora.shared_gate = .{ .b = b_g, .rank = r_g, .r_off = 0 };
                    lora.shared_up = .{ .b = b_u, .rank = r_u, .r_off = r_m + r_g };
                },
            }
            const mid = try qwen4_common.computeStackedMid(s, x, lora.moe_in_a_t);
            defer _ = mlx.mlx_array_free(mid);

            // Reference unfused path: `applyStackedMidUpInto(sg)` + `applyStackedMidUpInto(su)` + `swiglu(sg, su)`.
            var ref_sg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_sg);
            try mlx.check(mlx.mlx_array_set(&ref_sg, sg));
            var ref_su = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_su);
            try mlx.check(mlx.mlx_array_set(&ref_su, su));
            try qwen4_common.applyStackedMidUpInto(s, &ref_sg, mid, lora.shared_gate);
            try qwen4_common.applyStackedMidUpInto(s, &ref_su, mid, lora.shared_up);
            const ref_act = try tr.swiglu(ref_sg, ref_su);
            defer _ = mlx.mlx_array_free(ref_act);

            const got_act = try qwen4_moe.applySharedGateUpSwiglu(&tr, sg, su, mid, &lora);
            defer _ = mlx.mlx_array_free(got_act);

            const ref_f = try readF32Owned(a, ref_act, s);
            defer a.free(ref_f);
            const got_f = try readF32Owned(a, got_act, s);
            defer a.free(got_f);
            try testing.expect(maxAbsDiff(ref_f, got_f) < 1e-2);
        }

        // Negative or out-of-bounds LoRA rank offsets and null `mid` must fail with `error.TensorShape` (never wrap).
        const mid_gu = try qwen4_common.computeStackedMid(s, x, a_gu);
        defer _ = mlx.mlx_array_free(mid_gu);
        var bad_neg: qwen4_common.LayerLoraGpu = .{};
        bad_neg.shared_gate = .{ .b = b_g, .rank = r_g, .r_off = -1 };
        bad_neg.shared_up = .{ .b = b_u, .rank = r_u, .r_off = r_g };
        try expectError(error.TensorShape, qwen4_moe.applySharedGateUpSwiglu(&tr, sg, su, mid_gu, &bad_neg));

        var bad_oob: qwen4_common.LayerLoraGpu = .{};
        bad_oob.shared_gate = .{ .b = b_g, .rank = r_g, .r_off = r_g + 1 };
        try expectError(error.TensorShape, qwen4_moe.applySharedGateUpSwiglu(&tr, sg, su, mid_gu, &bad_oob));

        var ok_pair: qwen4_common.LayerLoraGpu = .{};
        ok_pair.shared_gate = .{ .b = b_g, .rank = r_g, .r_off = 0 };
        try expectError(error.TensorShape, qwen4_moe.applySharedGateUpSwiglu(&tr, sg, su, .{ .ctx = null }, &ok_pair));
    }
}

test "qwen4 loop: direct-dest applyEntryIntoPrev & applyLoopCdInto (global + per_stream) are bit-exact and 0-B in-place, and batched verify rows match solo across mixed seq=1+7, 17..32 rows, and mixed thinking masks (QWEN4_STQ_TINY)" {
    const qwen4_common = @import("qwen4_common.zig");
    try contract.qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();

            const prompt_len: usize = @min(ids.len, 12);
            const prompt = try a.alloc(i32, prompt_len);
            defer a.free(prompt);
            for (prompt, ids[0..prompt_len]) |*d, t| d.* = @intCast(t);

            var geom: qwen4_loop.Geometry = undefined;
            {
                var probe: contract.Load = undefined;
                try probe.prepare(Q, dir, true);
                geom = geomOfConfig(&probe.config);
                probe.config.deinit(a);
            }

            // Build L3 adapter matching Qwen3.8-Flash-Next production config (`num_passes=3`, `cd_omega=0.15`,
            // `coda_lora_layers=2`, full LoRAs on core+coda), plus a v4 `per_stream` adapter for `*Into` checks.
            const v3_dir = try writeSyntheticAdapterDir(a, tmp.dir, "l3_v3", geom, .{
                .seed = 0x38F1_0001,
                .num_passes = 3,
                .core_start = 3,
                .core_end = 6,
                .mixer_layers = &.{ 3, 4, 5 },
                .mixer_source = .core_exit,
                .s_hat_mode = .mul_ref_rms,
                .coda_lora_layers = 2,
                .cd_omega = 0.15,
                .cd_ref = .prev,
                .cd_rms_mode = .global,
                .wdt = .bfloat16,
            });
            defer a.free(v3_dir);

            const v4_dir = try writeSyntheticAdapterDir(a, tmp.dir, "l3_v4_f16", geom, .{
                .seed = 0x38F1_0002,
                .num_passes = 3,
                .core_start = 3,
                .core_end = 6,
                .mixer_layers = &.{ 3, 5 },
                .mixer_source = .layer_tap,
                .s_hat_mode = .rms_match,
                .coda_lora_layers = 2,
                .cd_omega = 0.15,
                .cd_ref = .first,
                .cd_rms_mode = .per_stream,
                .delta_rms_match = true,
                .sushi_compat = true,
                .wdt = .float16,
            });
            defer a.free(v4_dir);

            // 1. Direct-dest `applyEntryIntoPrev` + `applyLoopCdInto` bit-exact parity & 0-B in-place check
            //    on both v3 (`.global` RMS, BF16) and v4 (`.per_stream` RMS, F16 cross-dtype + 0 late PSOs).
            for ([_][]const u8{ v3_dir, v4_dir }) |adir| {
                var ld: contract.Load = undefined;
                try ld.prepare(Q, dir, true);
                ld.config.loop.spec = .{ .dir = adir, .depth = 3 };
                ld.config.loop.source = .flag;
                try ld.loadServed(dir);
                var closed = false;
                defer if (!closed) {
                    _ = ld.close();
                };

                const late_before = tensor_core.pipelines_late;
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                {
                    const wp = mlx.engine.widePhase();
                    defer wp.end();
                    const lp = qwen4_state.ofConst(ld.xfm).loop.?;
                    const hc: usize = geom.hc_count;
                    const d: usize = geom.hidden_size;
                    const rows: usize = 6;
                    var rng = std.Random.SplitMix64.init(0x1117_0001);
                    const a_buf = try a.alloc(f32, rows * hc * d);
                    defer a.free(a_buf);
                    const p_buf = try a.alloc(f32, rows * hc * d);
                    defer a.free(p_buf);
                    for (a_buf) |*v| v.* = f32FromBf16(bf16FromF32(nextUnit(&rng, 1.0)));
                    for (p_buf) |*v| v.* = f32FromBf16(bf16FromF32(nextUnit(&rng, 1.0)));

                    const sh = [_]c_int{ 1, @intCast(rows), @intCast(hc * d) };
                    const anc = try makeArrFromF32(ld.xfm.s, a_buf, &sh, .bfloat16);
                    defer _ = mlx.mlx_array_free(anc);
                    const prv = try makeArrFromF32(ld.xfm.s, p_buf, &sh, .bfloat16);
                    defer _ = mlx.mlx_array_free(prv);

                    // `applyEntryIntoPrev` on sole-owned buffer must preserve store key (0-B in-place) and match `applyEntry` bit-for-bit.
                    const ref_e = try lp.applyEntry(ld.xfm.s, anc, prv, 2);
                    defer _ = mlx.mlx_array_free(ref_e);
                    var dst_e = try makeArrFromF32(ld.xfm.s, p_buf, &sh, .bfloat16);
                    defer if (dst_e.ctx != null) {
                        _ = mlx.mlx_array_free(dst_e);
                    };
                    const e_key_before = mlx.engine.storeKey(dst_e);
                    try lp.applyEntryIntoPrev(ld.xfm.s, anc, &dst_e, 2);
                    try testing.expectEqual(e_key_before, mlx.engine.storeKey(dst_e));
                    try testing.expectEqual(try readBf16BitsHash(ref_e, ld.xfm.s), try readBf16BitsHash(dst_e, ld.xfm.s));

                    // `applyLoopCdInto` on sole-owned buffer must preserve store key (0-B in-place) and match `applyLoopCd` bit-for-bit
                    // across both `.global` and `.per_stream` modes with mixed `thinking_mask`.
                    const mask: u32 = 0b010101;
                    const ref_cd = try lp.applyLoopCd(ld.xfm.s, anc, prv, mask);
                    defer _ = mlx.mlx_array_free(ref_cd);
                    var dst_cd = try makeArrFromF32(ld.xfm.s, a_buf, &sh, .bfloat16);
                    defer if (dst_cd.ctx != null) {
                        _ = mlx.mlx_array_free(dst_cd);
                    };
                    const cd_key_before = mlx.engine.storeKey(dst_cd);
                    try lp.applyLoopCdInto(ld.xfm.s, &dst_cd, prv, mask);
                    try testing.expectEqual(cd_key_before, mlx.engine.storeKey(dst_cd));
                    try testing.expectEqual(try readBf16BitsHash(ref_cd, ld.xfm.s), try readBf16BitsHash(dst_cd, ld.xfm.s));
                }

                // Also run a decode step on the F16 cross-dtype adapter to verify fused `loraUpPairSwiglu` had 0 late PSOs!
                const sl = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer sl.deinit(a);
                sl.ctx.enable_thinking = true;
                sl.ctx.skip_lm_head = true;
                _ = mlx.mlx_array_free(try sl.forward(ld.xfm, prompt));
                sl.ctx.skip_lm_head = false;
                const d_out = try sl.forward(ld.xfm, &.{prompt[0]});
                _ = mlx.mlx_array_free(d_out);

                try testing.expectEqual(late_before, tensor_core.pipelines_late);
                closed = true;
                try testing.expectEqual(@as(u64, 0), ld.close());
            }

            // 2. Batched `forwardQwen4VerifyRows` with L3 `omega=0.15`:
            //    - Scenario A: mixed `seq = 1, 7, 4, 5` (total = 17 > 16!) with mixed `enable_thinking = { true, false, true, false }`
            //    - Scenario B: wide `seq = 8, 8, 8, 8` (total = 32, last bit of the mixed LoopCD mask) with mixed `enable_thinking`
            //    Both must match independent solo `forwardQwen4With` runs AND engage joined projections with 0 late pipelines!
            {
                var ld: contract.Load = undefined;
                try ld.prepare(Q, dir, true);
                ld.config.loop.spec = .{ .dir = v3_dir, .depth = 3 };
                ld.config.loop.source = .flag;
                try ld.loadServed(dir);
                var closed = false;
                defer if (!closed) {
                    _ = ld.close();
                };

                const late_before = tensor_core.pipelines_late;
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);

                const Scenario = struct {
                    widths: []const usize,
                    thinking: []const bool,
                };
                const scenarios = [_]Scenario{
                    .{ .widths = &.{ 1, 7, 2, 4 }, .thinking = &.{ true, false, true, false } },
                    .{ .widths = &.{ 1, 7, 4, 5 }, .thinking = &.{ true, false, true, false } },
                    .{ .widths = &.{ 6, 6, 6, 6 }, .thinking = &.{ false, true, false, true } },
                    .{ .widths = &.{ 8, 8, 8, 8 }, .thinking = &.{ false, true, false, true } },
                };

                for (scenarios, 0..) |sc, sc_idx| {
                    const n_slots = sc.widths.len;
                    var solo_slots: [4]*Slot = undefined;
                    var batch_slots: [4]*Slot = undefined;
                    var inited: usize = 0;
                    defer for (0..inited) |i| {
                        solo_slots[i].deinit(a);
                        batch_slots[i].deinit(a);
                    };

                    var solo_logits: [4]mlx.mlx_array = @splat(.{ .ctx = null });
                    defer for (solo_logits[0..n_slots]) |v| if (v.ctx != null) {
                        _ = mlx.mlx_array_free(v);
                    };
                    var tok_rows: [4]mlx.mlx_array = @splat(.{ .ctx = null });
                    defer for (tok_rows[0..n_slots]) |v| if (v.ctx != null) {
                        _ = mlx.mlx_array_free(v);
                    };
                    var ctxs: [4]*trunk_mod.ForwardCtx = undefined;

                    for (0..n_slots) |i| {
                        solo_slots[i] = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                        batch_slots[i] = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                        inited += 1;

                        solo_slots[i].ctx.enable_thinking = sc.thinking[i];
                        batch_slots[i].ctx.enable_thinking = sc.thinking[i];
                        solo_slots[i].ctx.skip_lm_head = true;
                        batch_slots[i].ctx.skip_lm_head = true;
                        _ = mlx.mlx_array_free(try solo_slots[i].forward(ld.xfm, prompt));
                        _ = mlx.mlx_array_free(try batch_slots[i].forward(ld.xfm, prompt));
                        solo_slots[i].ctx.skip_lm_head = false;
                        batch_slots[i].ctx.skip_lm_head = false;

                        var verify_toks: [9]i32 = undefined;
                        for (0..sc.widths[i]) |t| {
                            verify_toks[t] = prompt[(i + t + sc_idx) % prompt_len];
                        }
                        solo_slots[i].ctx.capture_ssm_seq = sc.widths[i] >= 2;
                        qwen4_state.ctxOf(&solo_slots[i].ctx).verify_rows = true;
                        solo_logits[i] = try solo_slots[i].forward(ld.xfm, verify_toks[0..sc.widths[i]]);

                        const tok_shape = [_]c_int{ 1, @intCast(sc.widths[i]) };
                        tok_rows[i] = try @import("../generate.zig").idsArray(ld.xfm, @ptrCast(verify_toks[0..sc.widths[i]].ptr), &tok_shape);
                        batch_slots[i].bindPass(sc.widths[i]);
                        ctxs[i] = &batch_slots[i].ctx;
                    }

                    var total_rows: usize = 0;
                    for (sc.widths) |w| total_rows += w;
                    const want_eligible = (total_rows * ld.xfm.config.num_experts_per_tok) / ld.xfm.config.num_experts < 4;
                    try testing.expectEqual(want_eligible, qwen4_forward.qwen4VerifyRowsEligible(ld.xfm, tok_rows[0..n_slots], ctxs[0..n_slots]));

                    const gdn_before = qwen4_common.mtp_verify_gdn_rows_calls;
                    const attn_before = qwen4_common.mtp_verify_attn_rows_calls;
                    const lm_before = qwen4_common.mtp_verify_lmhead_rows_calls;

                    var out_logits: [4]mlx.mlx_array = @splat(.{ .ctx = null });
                    var out_last: [4]mlx.mlx_array = @splat(.{ .ctx = null });
                    var out_all: [4]mlx.mlx_array = @splat(.{ .ctx = null });
                    defer {
                        for (0..n_slots) |i| {
                            if (out_logits[i].ctx != null) _ = mlx.mlx_array_free(out_logits[i]);
                            if (out_last[i].ctx != null) _ = mlx.mlx_array_free(out_last[i]);
                            if (out_all[i].ctx != null) _ = mlx.mlx_array_free(out_all[i]);
                        }
                        if (ld.xfm.spec.verify_joined_logits.ctx != null) {
                            _ = mlx.mlx_array_free(ld.xfm.spec.verify_joined_logits);
                            ld.xfm.spec.verify_joined_logits = .{ .ctx = null };
                        }
                    }

                    try qwen4_forward.forwardQwen4VerifyRows(
                        ld.xfm,
                        tok_rows[0..n_slots],
                        ctxs[0..n_slots],
                        out_logits[0..n_slots],
                        out_last[0..n_slots],
                        out_all[0..n_slots],
                    );

                    errdefer std.debug.print("[loop verify] widths={any} joined GDN/attention/head={d}/{d}/{d}\n", .{
                        sc.widths,
                        qwen4_common.mtp_verify_gdn_rows_calls -% gdn_before,
                        qwen4_common.mtp_verify_attn_rows_calls -% attn_before,
                        qwen4_common.mtp_verify_lmhead_rows_calls -% lm_before,
                    });
                    try testing.expect(qwen4_common.mtp_verify_gdn_rows_calls > gdn_before);
                    try testing.expect(qwen4_common.mtp_verify_attn_rows_calls > attn_before);
                    try testing.expect(qwen4_common.mtp_verify_lmhead_rows_calls > lm_before);

                    // For `total <= 16` (BF16 joined arm): MUST match solo BIT-FOR-BIT across mixed `seq=1+7` and mixed thinking masks!
                    // For `total in 17..32` (`projectRowsI8` INT8 activation quant + prefill-arm MoE):
                    //   - `width <= 7` (`total=17, 24`): `cos > 0.995` and `maxAbsDiff < 0.15` on every slot;
                    //   - `width == 8` (`total=32`, solo also crosses `affine_int8.MIN_M=8`): `cos > 0.95` and finite on every slot.
                    for (0..n_slots) |i| {
                        if (total_rows <= 16) {
                            try testing.expectEqual(try readBf16BitsHash(solo_logits[i], ld.xfm.s), try readBf16BitsHash(out_logits[i], ld.xfm.s));
                        } else {
                            const sf = try readF32Owned(a, solo_logits[i], ld.xfm.s);
                            defer a.free(sf);
                            const bf = try readF32Owned(a, out_logits[i], ld.xfm.s);
                            defer a.free(bf);
                            const d = maxAbsDiff(sf, bf);
                            var dot: f64 = 0;
                            var ns: f64 = 0;
                            var nb: f64 = 0;
                            for (sf, bf) |sv, bv| {
                                try testing.expect(std.math.isFinite(bv));
                                dot += @as(f64, sv) * @as(f64, bv);
                                ns += @as(f64, sv) * @as(f64, sv);
                                nb += @as(f64, bv) * @as(f64, bv);
                            }
                            const cos = dot / (@sqrt(ns) * @sqrt(nb));
                            errdefer std.debug.print("[loop verify] slot={d} cosine={d} max diff={d}\n", .{ i, cos, d });
                            if (sc.widths[i] <= 7) {
                                try testing.expect(cos > 0.995 and d < 0.15);
                            } else {
                                try testing.expect(cos > 0.95);
                            }
                        }
                    }
                }

                try testing.expectEqual(late_before, tensor_core.pipelines_late);
                closed = true;
                try testing.expectEqual(@as(u64, 0), ld.close());
            }
        }
    }.run);
}
