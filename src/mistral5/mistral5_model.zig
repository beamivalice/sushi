//! Per-request recurrent state and the target/MTP boundary.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const state = @import("mistral5_state.zig");
const types = @import("mistral5_types.zig");
const config = @import("mistral5_config.zig");
const schema = @import("mistral5_weights.zig");
const mtp = @import("mistral5_mtp.zig");
const fwd = @import("mistral5_forward.zig");
const stream_mod = @import("mistral5_stream.zig");
const offload = @import("mistral5_offload.zig");
const tp = @import("../tp_types.zig");
const expectError = @import("../test_expect.zig").expectError;
const Arr = api.Arr;
const Allocator = std.mem.Allocator;
const Mode = types.Mode;

inline fn asOffload(op: *types.OffloadRuntimeOpaque) *offload.Runtime {
    return @ptrCast(@alignCast(op));
}

fn headMode(ctx: *const trunk.ForwardCtx, enabled: bool, masked: bool) Mode {
    if (ctx.skip_lm_head) return .hidden;
    // Only the lazy sampler accepts a pre-picked [1,1,1] token.
    if (enabled and ctx.lazy_logits and ctx.argmax_only and !ctx.want_logprobs and (!masked or ctx.allow_suppress)) return .greedy;
    return .last;
}

const verify_max = types.verify_max;
pub const prime_tail_max = 512;
const Verify = state.Verify;
const bytes = types.bytes;

fn restoreRow(comptime rank: usize, dst: Arr, seq: Arr, checkpoint: usize) !void {
    const shape = api.getShape(dst);
    var start: [rank + 1]c_int = @splat(0);
    start[0] = @intCast(checkpoint);
    var end = start;
    end[0] += 1;
    @memcpy(end[1..], shape);
    const row = try api.slice(seq, &start, &end, &@as([rank + 1]c_int, @splat(1)));
    defer api.free(row);
    const view = try api.reshape(row, shape);
    defer api.free(view);
    // Keep small settled rows on the host. Queue bulk GDP copies with priming
    // so rollback doesn't block the inference thread on memory bandwidth.
    const core = api.core_mod;
    if (bytes(dst) <= 64 * 1024 and !core.planActive() and api.isAvailable(dst) and api.isAvailable(view)) {
        const src = try core.hostRead(core.of(view));
        const out = try core.hostBytes(core.of(dst));
        if (src.len != out.len) return error.TensorShape;
        @memcpy(out, src);
        return;
    }
    try api.copyInto(dst, view);
}

pub const Request = state.Request;

const warm_index_rows = blk: {
    const idx = @import("mistral5_index.zig");
    break :blk .{ .{ 1, idx.specs[2], 32, 8 }, .{ 8, idx.specs[3], 256, 32 } };
};

const warm_index_rows_nax = blk: {
    const idx = @import("mistral5_index.zig");
    break :blk .{ .{ 1, idx.specs[2], 32, 8 }, .{ 16, idx.specs[4], 128, 32 } };
};

fn warmIndexScoreSpec(
    n_heads: u32,
    comptime spec: @import("mistral5_mlp.zig").custom.KernelSpec,
    t: c_int,
    group: c_int,
    ktile: c_int,
    keys: Arr,
    start: Arr,
) !void {
    const mlp = @import("mistral5_mlp.zig");
    const idx = @import("mistral5_index.zig");
    const h: c_int = @intCast(n_heads);
    const wscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(n_heads * 128)));
    const wbits: c_int = @bitCast(wscale);
    const fq = try api.zeros(&.{ t * h, 132 }, .uint8);
    defer api.free(fq);
    const weights = try api.zeros(&.{ t, h }, .bfloat16);
    defer api.free(weights);
    var cfg: api.KernelConfig = .{
        .grid = .{ @divTrunc(idx.topk + ktile - 1, ktile) * group, 1, 1 },
        .group = .{ group, 1, 1 },
    };
    try cfg.addOutput(&.{ t, idx.topk }, .float32);
    try cfg.addTemplate("N_HEADS", .{ .int = h });
    try cfg.addTemplate("WSCALE", .{ .int = wbits });
    const scores = try api.launch1(try mlp.kernel(spec), &.{ fq, keys, weights, start }, &cfg);
    defer api.free(scores);
    try api.evalAll(&.{scores});
}

fn warmIndexScore(n_heads: u32, has_g17: bool) !void {
    if (n_heads == 0 or n_heads > 64) return;
    const start = try api.zeros(&.{1}, .int32);
    defer api.free(start);
    const keys = try api.zeros(&.{ 16, 132 }, .uint8);
    defer api.free(keys);
    if (has_g17) {
        inline for (warm_index_rows_nax) |row| {
            try warmIndexScoreSpec(n_heads, row[1], row[0], row[2], row[3], keys, start);
        }
    } else {
        inline for (warm_index_rows) |row| {
            try warmIndexScoreSpec(n_heads, row[1], row[0], row[2], row[3], keys, start);
        }
    }
}

fn fast8HeadWarmWidth(vocab: usize) c_int {
    // Match gemvW8A16's NR=4 (>=2560, %4==0) and NR=2 (>=1280, %2==0) thresholds for Flash/Nano heads.
    if (vocab >= 2560 and vocab % 4 == 0) return 2560;
    if (vocab >= 1280 and vocab % 2 == 0) return 1280;
    return 1032;
}

fn hasFast8Trunk(bound: *const schema.ModelWeights) bool {
    for (bound.blocks) |b| {
        switch (b.attention) {
            .gdp => |g| if ((g.in_proj != null and g.in_proj.?.mode == .fast8) or g.wq.mode == .fast8 or g.wo.mode == .fast8) return true,
            .dsa => |d| if ((d.qkv_proj != null and d.qkv_proj.?.mode == .fast8) or d.wq.mode == .fast8 or d.wo.mode == .fast8) return true,
        }
        switch (b.ffn) {
            .dense => |d| if (d.w1.mode == .fast8 or d.w2.mode == .fast8) return true,
            .moe => |m| if (m.shared_experts.w1.mode == .fast8 or m.routed_expert_up_proj.mode == .fast8) return true,
            .none => {},
        }
    }
    if (bound.mtp) |mt| {
        if (mt.linear.mode == .fast8 or mt.attention.wq.mode == .fast8 or mt.moe.shared_experts.w1.mode == .fast8) return true;
    }
    return false;
}

fn hasFast6G1Trunk(bound: *const schema.ModelWeights) bool {
    for (bound.blocks) |b| {
        switch (b.attention) {
            .gdp => |g| {
                if (g.in_proj) |ip| if (ip.mode == .fast6_g1) return true;
                for ([_]schema.DenseLin{ g.wq, g.wk, g.wv, g.wo, g.wo_gate, g.w_beta, g.w_decay }) |l| {
                    if (l.mode == .fast6_g1) return true;
                }
            },
            .dsa => |d| {
                if (d.qkv_proj) |qkv| if (qkv.mode == .fast6_g1) return true;
                for ([_]schema.DenseLin{ d.wq, d.wk, d.wv, d.wo, d.indexer.wq_b, d.indexer.wk, d.indexer.weights_proj }) |l| {
                    if (l.mode == .fast6_g1) return true;
                }
            },
        }
        switch (b.ffn) {
            .dense => |d| if (d.w1.mode == .fast6_g1 or d.w2.mode == .fast6_g1) return true,
            .moe => |m| if (m.shared_experts.w1.mode == .fast6_g1 or m.shared_experts.w2.mode == .fast6_g1 or
                m.routed_expert_up_proj.mode == .fast6_g1 or m.routed_expert_down_proj.mode == .fast6_g1) return true,
            .none => {},
        }
    }
    if (bound.mtp) |mt| {
        if (mt.linear.mode == .fast6_g1) return true;
        if (mt.attention.qkv_proj) |qkv| if (qkv.mode == .fast6_g1) return true;
        for ([_]schema.DenseLin{ mt.attention.wq, mt.attention.wk, mt.attention.wv, mt.attention.wo, mt.moe.shared_experts.w1, mt.moe.shared_experts.w2 }) |l| {
            if (l.mode == .fast6_g1) return true;
        }
    }
    return false;
}

fn warmFast8Pipelines(
    s: api.Stream,
    vocab: usize,
    dim: usize,
    output_w: schema.DenseLin,
    has_fast8_output: bool,
    has_fast8_trunk: bool,
    has_g17: bool,
) !void {
    const scope = api.enter(s);
    defer scope.end();
    const fast8 = @import("../fast8_dense.zig");
    if (has_fast8_output) {
        // Dummy FAST8 weight (G=128) so gemvW8A16 warms BM_V=1..8 (NR=4 for BM_V<=2, NR=2 for BM_V=3..8),
        // plus t=9 to warm BN=64 NAX verify (or non-NAX smat Y=f32), and on G17 t=33/64 for BM=64 prefill.
        const n = fast8HeadWarmWidth(vocab);
        const dw = try api.zeros(&.{ n, 128 }, .int8);
        defer api.free(dw);
        const dsc = try api.zeros(&.{ 1, n }, .float16);
        defer api.free(dsc);
        const warm_ts: []const c_int = if (has_g17) &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 33, 64 } else &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        for (warm_ts) |t| {
            const x = try api.zeros(&.{ t, 128 }, .bfloat16);
            defer api.free(x);
            const y = try fast8.linearF32Out(s, x, dw, dsc);
            defer api.free(y);
            try api.evalAll(&.{y});
        }
        // On G17, real wide heads (N >= 65536) select BN=128 for verify (t=9) and HEAD=true BM=32
        // for grouped verify (t=17..32, ALIGNED_MN=false/true). Reuse the resident output weight so
        // warming costs zero dummy weight memory.
        if (has_g17 and output_w.weight.ctx != null and output_w.scales.ctx != null and dim >= 128 and @rem(dim, 128) == 0) {
            const k_c: c_int = @intCast(dim);
            for ([_]c_int{ 9, 17, 32 }) |t| {
                const x = try api.zeros(&.{ t, k_c }, .bfloat16);
                defer api.free(x);
                const y = try fast8.linearF32Out(s, x, output_w.weight, output_w.scales);
                defer api.free(y);
                try api.evalAll(&.{y});
            }
        }
        if (vocab == 262144) try fast8.warmGreedyHead(s);
    }
    if (has_fast8_output or has_fast8_trunk) {
        // Warm BF16-out trunk GEMV PSOs across NR=4 (2560), NR=2 (1280), NR=1 (512):
        // t=1..4 on NAX (W8A16 decode/verify) and t=1..9 on non-NAX (W8A16 BM_V=1..8 + smat_w8a16 at t=9).
        const max_t: c_int = if (has_g17) 4 else 9;
        for ([_]c_int{ 2560, 1280, 512 }) |wn| {
            const tw = try api.zeros(&.{ wn, 128 }, .int8);
            defer api.free(tw);
            const tsc = try api.zeros(&.{ 1, wn }, .float16);
            defer api.free(tsc);
            var t: c_int = 1;
            while (t <= max_t) : (t += 1) {
                const x = try api.zeros(&.{ t, 128 }, .bfloat16);
                defer api.free(x);
                const y = try fast8.linear(s, x, tw, tsc, .zero);
                defer api.free(y);
                try api.evalAll(&.{y});
            }
        }
    }
}

fn fast6WarmRegnaxK(dim: usize) c_int {
    if (dim >= 1536) return 1536;
    if (dim >= 768) return 768;
    return 128;
}

fn warmFast6NaxPipelines(s: api.Stream, dim: usize, has_fast6_output: bool) !void {
    const scope = api.enter(s);
    defer scope.end();
    const fast6 = @import("../fast6_dense.zig");
    const tables = @import("../fast6_g1_tables.zig");
    // 1. Narrow (N <= 1024), M=1..8 -> sushi_fast6_g1_gemv_w6a16_splitk (NSG=8, BM_V=1..8).
    {
        const k_words: c_int = @intCast(tables.wordsForK(128));
        const dw = try api.zeros(&.{ 1024, k_words }, .int32);
        defer api.free(dw);
        const dsc = try api.zeros(&.{ 1, 1024 }, .float32);
        defer api.free(dsc);
        for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8 }) |t| {
            const x = try api.zeros(&.{ t, 128 }, .bfloat16);
            defer api.free(x);
            const y_bf = try fast6.linear(s, x, dw, dsc, .zero);
            defer api.free(y_bf);
            if (has_fast6_output) {
                const y_f32 = try fast6.linearF32Out(s, x, dw, dsc);
                defer api.free(y_f32);
                try api.evalAll(&.{ y_bf, y_f32 });
            } else {
                try api.evalAll(&.{y_bf});
            }
        }
    }
    // 2. Wider non-sg8x8 (K < 512 or both K > 4096 and N > 4096), M=1..8 -> sushi_fast6_g1_gemv_w6a16 (8-SG TG-LUT, BM_V=1..8).
    {
        const k_words: c_int = @intCast(tables.wordsForK(128));
        const dw = try api.zeros(&.{ 4104, k_words }, .int32);
        defer api.free(dw);
        const dsc = try api.zeros(&.{ 1, 4104 }, .float32);
        defer api.free(dsc);
        for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8 }) |t| {
            const x = try api.zeros(&.{ t, 128 }, .bfloat16);
            defer api.free(x);
            const y_bf = try fast6.linear(s, x, dw, dsc, .zero);
            defer api.free(y_bf);
            if (has_fast6_output) {
                const y_f32 = try fast6.linearF32Out(s, x, dw, dsc);
                defer api.free(y_f32);
                try api.evalAll(&.{ y_bf, y_f32 });
            } else {
                try api.evalAll(&.{y_bf});
            }
        }
    }
    // 3. NAX BF16 N > 1024, N % 8 == 0, K >= 512 and (K <= 4096 or N <= 4096) -> sushi_fast6_g1_sg8x8_w6a16 (covers M=1..8).
    {
        const k_words: c_int = @intCast(tables.wordsForK(512));
        const dw = try api.zeros(&.{ 1032, k_words }, .int32);
        defer api.free(dw);
        const dsc = try api.zeros(&.{ 1, 1032 }, .float32);
        defer api.free(dsc);
        const x = try api.zeros(&.{ 1, 512 }, .bfloat16);
        defer api.free(x);
        const y_bf = try fast6.linear(s, x, dw, dsc, .zero);
        defer api.free(y_bf);
        if (has_fast6_output) {
            const y_f32 = try fast6.linearF32Out(s, x, dw, dsc);
            defer api.free(y_f32);
            try api.evalAll(&.{ y_bf, y_f32 });
        } else {
            try api.evalAll(&.{y_bf});
        }
    }
    // 4. Quantized NAX tiers on G17: regnax16 (M=9), regnax32 (M=17 SPLITS=8 & M=33 SPLITS=4),
    //    tgnax64 (M=65), and tgnax128 (M=128) for trunk BF16 and (when fast6 head) F32 logits.
    {
        const k: c_int = fast6WarmRegnaxK(dim);
        const k_words: c_int = @intCast(tables.wordsForK(@intCast(k)));
        const dw = try api.zeros(&.{ 1032, k_words }, .int32);
        defer api.free(dw);
        const dsc = try api.zeros(&.{ 1, 1032 }, .float32);
        defer api.free(dsc);
        for ([_]c_int{ 9, 17, 33, 65, 128 }) |t| {
            const x = try api.zeros(&.{ t, k }, .bfloat16);
            defer api.free(x);
            const y_bf = try fast6.linear(s, x, dw, dsc, .zero);
            defer api.free(y_bf);
            if (has_fast6_output and t <= 65) {
                const y_f32 = try fast6.linearF32Out(s, x, dw, dsc);
                defer api.free(y_f32);
                try api.evalAll(&.{ y_bf, y_f32 });
            } else {
                try api.evalAll(&.{y_bf});
            }
        }
        if (k >= 1536) {
            const k_mid: c_int = 768;
            const kw_mid: c_int = @intCast(tables.wordsForK(@intCast(k_mid)));
            const dw_mid = try api.zeros(&.{ 1032, kw_mid }, .int32);
            defer api.free(dw_mid);
            for ([_]c_int{ 9, 17 }) |t| {
                const x = try api.zeros(&.{ t, k_mid }, .bfloat16);
                defer api.free(x);
                const y_bf = try fast6.linear(s, x, dw_mid, dsc, .zero);
                defer api.free(y_bf);
                try api.evalAll(&.{y_bf});
            }
        }
    }
}

const Pair1WarmKey = struct {
    experts: c_int,
    width: c_int,
    max_h: c_int,
};

fn addUniquePair1WarmKey(keys: []Pair1WarmKey, count: *usize, key: Pair1WarmKey) bool {
    for (keys[0..count.*]) |existing| {
        if (std.meta.eql(existing, key)) return false;
    }
    if (count.* >= keys.len) return false;
    keys[count.*] = key;
    count.* += 1;
    return true;
}

const RaggedWarmKey = struct {
    experts: c_int,
    l: c_int,
    max_h: c_int,
    topk: c_int,
    clamp_bits: u32,
};

fn addUniqueRaggedWarmKey(keys: []RaggedWarmKey, count: *usize, key: RaggedWarmKey) bool {
    for (keys[0..count.*]) |existing| {
        if (std.meta.eql(existing, key)) return false;
    }
    if (count.* >= keys.len) return false;
    keys[count.*] = key;
    count.* += 1;
    return true;
}

fn warmMoeAndGdpPipelines(
    s: api.Stream,
    c: *const config.Config,
    bound: *const schema.ModelWeights,
    has_g17: bool,
    has_kv_offload: bool,
    shard: types.ShardInfo,
) !void {
    const scope = api.enter(s);
    defer scope.end();

    // Locate all unique pair1 and ragged MoE bank shapes (trunk + unsharded MTP), resident router expert counts, and first GDP block.
    const pair1_mod = @import("mistral5_pair1_moe.zig");
    const ragged_mod = @import("mistral5_lossless_kernels.zig");
    var pair1_keys: [config.max_blocks + 1]Pair1WarmKey = undefined;
    var pair1_banks: [config.max_blocks + 1]pair1_mod.Pair1MoeBank = undefined;
    var pair1_count: usize = 0;
    var ragged_keys: [config.max_blocks + 1]RaggedWarmKey = undefined;
    var ragged_banks: [config.max_blocks + 1]ragged_mod.RaggedBank = undefined;
    var ragged_count: usize = 0;
    var resident_exps: [4]c_int = undefined;
    var resident_exp_count: usize = 0;
    const addResidentExp = struct {
        fn add(dst: *[4]c_int, count: *usize, n_exp: c_int) void {
            if (n_exp <= 0) return;
            for (dst[0..count.*]) |existing| if (existing == n_exp) return;
            if (count.* < dst.len) {
                dst[count.*] = n_exp;
                count.* += 1;
            }
        }
    }.add;
    var first_gdp: ?schema.GdpW = null;
    var has_moe = false;
    for (bound.blocks) |b| {
        switch (b.ffn) {
            .moe => |moe_w| {
                has_moe = true;
                if (moe_w.bank != .streamed or shard.isActive()) {
                    const gsh = api.getShape(moe_w.gate.weight);
                    if (gsh.len >= 1) addResidentExp(&resident_exps, &resident_exp_count, gsh[0]);
                }
                switch (moe_w.bank) {
                    .pair1 => |bank| {
                        const key: Pair1WarmKey = .{
                            .experts = bank.experts,
                            .width = bank.width,
                            .max_h = bank.max_h,
                        };
                        if (addUniquePair1WarmKey(&pair1_keys, &pair1_count, key)) {
                            pair1_banks[pair1_count - 1] = bank;
                        }
                    },
                    .ragged => |bank| {
                        const key: RaggedWarmKey = .{
                            .experts = @intCast(api.size(bank.expert_h)),
                            .l = @intCast(c.moe.latent_dim),
                            .max_h = bank.hiddenPitch(),
                            .topk = @intCast(c.moe.top_k),
                            .clamp_bits = @bitCast(c.clamp_scale),
                        };
                        if (addUniqueRaggedWarmKey(&ragged_keys, &ragged_count, key)) {
                            ragged_banks[ragged_count - 1] = bank;
                        }
                    },
                    else => {},
                }
            },
            else => {},
        }
        switch (b.attention) {
            .gdp => |g| if (first_gdp == null) {
                first_gdp = g;
            },
            else => {},
        }
    }
    if (bound.mtp) |mtp_w| {
        has_moe = true;
        if (mtp_w.moe.bank != .streamed or shard.isActive()) {
            const gsh = api.getShape(mtp_w.moe.gate.weight);
            if (gsh.len >= 1) addResidentExp(&resident_exps, &resident_exp_count, gsh[0]);
        }
        switch (mtp_w.moe.bank) {
            .pair1 => |bank| {
                const key: Pair1WarmKey = .{
                    .experts = bank.experts,
                    .width = bank.width,
                    .max_h = bank.max_h,
                };
                if (addUniquePair1WarmKey(&pair1_keys, &pair1_count, key)) {
                    pair1_banks[pair1_count - 1] = bank;
                }
            },
            .ragged => |bank| {
                const key: RaggedWarmKey = .{
                    .experts = @intCast(api.size(bank.expert_h)),
                    .l = @intCast(c.moe.latent_dim),
                    .max_h = bank.hiddenPitch(),
                    .topk = @intCast(c.moe.top_k),
                    .clamp_bits = @bitCast(c.clamp_scale),
                };
                if (addUniqueRaggedWarmKey(&ragged_keys, &ragged_count, key)) {
                    ragged_banks[ragged_count - 1] = bank;
                }
            },
            else => {},
        }
    }

    // 1. Router gate logits + fused gate-logits-router for resident MoE banks (t=2..4).
    if (has_moe) {
        const moe_mod = @import("mistral5_moe.zig");
        const sc = try api.zeros(&.{ 1, 4 }, .bfloat16);
        defer api.free(sc);
        const gw = try api.zeros(&.{ 4, 4 }, .bfloat16);
        defer api.free(gw);
        const gl = try moe_mod.gateLogits(sc, gw);
        defer api.free(gl);
        try api.evalAll(&.{gl});
        if (has_g17 and moe_mod.gateNaxOn()) {
            const sc_nax = try api.zeros(&.{ 64, 64 }, .bfloat16);
            defer api.free(sc_nax);
            const gw_nax = try api.zeros(&.{ 64, 64 }, .bfloat16);
            defer api.free(gw_nax);
            const gl_nax = try moe_mod.gateLogitsNax(sc_nax, gw_nax);
            defer api.free(gl_nax);
            try api.evalAll(&.{gl_nax});
        }

        if (resident_exp_count > 0 and c.moe.top_k > 0 and c.moe.top_k <= moe_mod.max_top_k and
            c.moe.routed_scale > 0 and std.math.isFinite(c.moe.routed_scale))
        {
            const route_opts: moe_mod.RouteOpts = .{
                .bias_on_score = c.moe.bias_on_score,
                .routed_scale = c.moe.routed_scale,
                .top_k = c.moe.top_k,
                .clamp_scale = c.clamp_scale,
            };
            const sc2 = try api.zeros(&.{ 2, 4 }, .bfloat16);
            defer api.free(sc2);
            for (resident_exps[0..resident_exp_count]) |n_exp| {
                if (c.moe.top_k > @as(u32, @intCast(n_exp)) or !moe_mod.gateRouterFits(2, n_exp)) continue;
                const rg = try api.zeros(&.{ n_exp, 4 }, .bfloat16);
                defer api.free(rg);
                const bias = try api.zeros(&.{n_exp}, .float32);
                defer api.free(bias);
                const routes = try moe_mod.gateLogitsRouter(sc2, rg, bias, route_opts);
                defer api.free(routes[0]);
                defer api.free(routes[1]);
                try api.evalAll(&routes);
                if (shard.isActive() and shard.expert_hi <= @as(u32, @intCast(n_exp))) {
                    var tp_opts = route_opts;
                    tp_opts.expert_lo = shard.expert_lo;
                    tp_opts.expert_hi = shard.expert_hi;
                    const tp_routes = try moe_mod.gateLogitsRouter(sc2, rg, bias, tp_opts);
                    defer api.free(tp_routes[0]);
                    defer api.free(tp_routes[1]);
                    try api.evalAll(&tp_routes);
                    const logits = try api.zeros(&.{ 1, n_exp }, .float32);
                    defer api.free(logits);
                    const r_routes = try moe_mod.router(logits, bias, tp_opts);
                    defer api.free(r_routes[0]);
                    defer api.free(r_routes[1]);
                    try api.evalAll(&r_routes);
                }
            }
        }
        if (c.moe.latent_dim > 0 and c.moe.latent_dim <= moe_mod.max_latent_dim and
            c.moe.top_k > 0 and c.moe.top_k <= moe_mod.max_top_k)
        {
            const lat: c_int = @intCast(c.moe.latent_dim);
            const topk: c_int = @intCast(c.moe.top_k);
            const vals = try api.zeros(&.{ 1, lat }, .float32);
            defer api.free(vals);
            const wts = try api.zeros(&.{ 1, topk }, .float32);
            defer api.free(wts);
            const nrm = try api.zeros(&.{lat}, .bfloat16);
            defer api.free(nrm);
            const mn0 = try moe_mod.mixNormRotated(vals, wts, nrm, c.norm_eps, lat, 0, false);
            defer api.free(mn0);
            try api.evalAll(&.{mn0});
            if (@rem(lat, 128) == 0) {
                const mn1 = try moe_mod.mixNormRotated(vals, wts, nrm, c.norm_eps, lat, 0, true);
                defer api.free(mn1);
                try api.evalAll(&.{mn1});
            }
            const pairs = try api.zeros(&.{ topk, lat }, .float32);
            defer api.free(pairs);
            const mixed = try @import("mistral5_mxfp4_nax.zig").mixPairs(ragged_mod.specs[5], pairs, wts);
            defer api.free(mixed);
            try api.evalAll(&.{mixed});
        }
        // Warm unfused wide residual write (EXTRA=false/true) and read (DUAL=false/true) for wave-major macro prefill (`late_pipelines == 0`).
        if (c.dim > 0 and c.dim <= @as(u32, @intCast(@import("mistral5_wide_res.zig").max_dim))) {
            const wide = @import("mistral5_wide_res.zig");
            const d_c: c_int = @intCast(c.dim);
            const st = try api.zeros(&.{ 1, 3 * d_c }, .float32);
            defer api.free(st);
            const u = try api.zeros(&.{ 1, d_c }, .bfloat16);
            defer api.free(u);
            const lg = try api.zeros(&.{3}, .float32);
            defer api.free(lg);
            const nw = try api.zeros(&.{d_c}, .bfloat16);
            defer api.free(nw);
            const rd: wide.Read = .{ .logits = lg, .weight = nw, .eps = c.norm_eps };
            try wide.writeWithForget(st, u, null, lg, lg, c.wide_res.max_forget);
            try wide.writeWithForget(st, u, u, lg, lg, c.wide_res.max_forget);
            const ro = try wide.wideResidualReadout(st, rd);
            defer api.free(ro);
            const rd_dual = try wide.read(st, rd, rd);
            defer api.free(rd_dual);
            try api.evalAll(&.{ st, ro, rd_dual });
        }
    }

    // 2. PAIR1 STQ MoE: warm decode (m=1), NAX int8_single (m=decodeTokensG17+1), and WIN=16/32/128 buckets
    //    for every unique `(experts, width, max_h)` bank (covering both TP-sharded trunk and unsharded MTP).
    if (pair1_count > 0) {
        const mlp_mod = @import("mistral5_mlp.zig");
        const topk: c_int = @intCast(c.moe.top_k);
        const ku: usize = @intCast(topk);
        const b_ids = try api.zeros(&.{ 1, 1 }, .uint32);
        defer api.free(b_ids);
        var warmed_bucket_exps: [4]c_int = undefined;
        var warmed_bucket_count: usize = 0;
        for (pair1_banks[0..pair1_count]) |bank| {
            const l: c_int = bank.width;
            const t_int8: c_int = if (has_g17) pair1_mod.decodeTokensG17(@intCast(bank.max_h)) + 1 else 0;
            const max_t: usize = @intCast(@max(1, t_int8));
            const id_buf = try std.heap.c_allocator.alloc(u32, max_t * ku);
            defer std.heap.c_allocator.free(id_buf);
            for (0..max_t) |row| {
                for (0..ku) |k| {
                    id_buf[row * ku + k] = @intCast(k % @as(usize, @intCast(bank.experts)));
                }
            }
            const widths: [2]c_int = .{ 1, t_int8 };
            for (widths) |t| {
                if (t <= 0) continue;
                const tu: usize = @intCast(t);
                const latent = try api.zeros(&.{ t, l }, .bfloat16);
                defer api.free(latent);
                const ids = try api.newData(id_buf[0 .. tu * ku].ptr, &.{ t, topk }, .uint32);
                defer api.free(ids);
                const weights = try api.zeros(&.{ t, topk }, .float32);
                defer api.free(weights);
                const out = try pair1_mod.forwardPair1Moe(latent, ids, weights, bank, topk);
                defer api.free(out);
                try api.evalAll(&.{out});
            }
            var bucket_seen = false;
            for (warmed_bucket_exps[0..warmed_bucket_count]) |e| {
                if (e == bank.experts) {
                    bucket_seen = true;
                    break;
                }
            }
            if (!bucket_seen) {
                if (warmed_bucket_count < warmed_bucket_exps.len) {
                    warmed_bucket_exps[warmed_bucket_count] = bank.experts;
                    warmed_bucket_count += 1;
                }
                for ([_]c_int{ 16, 32, 128 }) |win| {
                    var b_cfg: api.KernelConfig = .{ .grid = .{ 512, 1, 1 }, .group = .{ 512, 1, 1 } };
                    try b_cfg.addTemplate("EXPERTS", .{ .int = bank.experts });
                    try b_cfg.addTemplate("WIN", .{ .int = win });
                    try b_cfg.addOutput(&.{1}, .uint32);
                    try b_cfg.addOutput(&.{ 1, 3 }, .uint32);
                    const b_out = try api.launch2(try mlp_mod.kernel(pair1_mod.sort_spec), &.{b_ids}, &b_cfg);
                    defer for (b_out) |v| api.free(v);
                    try api.evalAll(&b_out);
                }
            }
        }
    }

    // 3. MXFP4 ragged MoE: warm decode (m=1), grouped decode (m=2), and sorted GEMM (m=naxMinRows) for every unique bank shape.
    if (ragged_count > 0) {
        const l: c_int = @intCast(c.moe.latent_dim);
        const topk: c_int = @intCast(c.moe.top_k);
        const ku: usize = @intCast(topk);
        const sorted_t: c_int = ragged_mod.naxMinRows();
        const max_t: usize = @intCast(@max(2, sorted_t));
        const id_buf = try std.heap.c_allocator.alloc(u32, max_t * ku);
        defer std.heap.c_allocator.free(id_buf);
        for (ragged_banks[0..ragged_count]) |bank| {
            const e: usize = api.size(bank.expert_h);
            for (0..max_t) |row| {
                for (0..ku) |k| id_buf[row * ku + k] = @intCast(k % e);
            }
            for ([_]c_int{ 1, 2, sorted_t }) |t| {
                const tu: usize = @intCast(t);
                const latent = try api.zeros(&.{ t, l }, .bfloat16);
                defer api.free(latent);
                const ids = try api.newData(id_buf[0 .. tu * ku].ptr, &.{ t, topk }, .uint32);
                defer api.free(ids);
                const weights = try api.zeros(&.{ t, topk }, .float32);
                defer api.free(weights);
                const out = try ragged_mod.forwardRagged(latent, ids, weights, bank, c.clamp_scale);
                defer api.free(out);
                try api.evalAll(&.{out});
            }
        }
    }

    // 4. Batched GDP speculative trace + GDP step_prefill (COLD=true and COLD=false).
    if (first_gdp) |gw| {
        const gdp = @import("mistral5_gdp.zig");
        const trace = @import("mistral5_gdp_trace.zig");
        const heads = c.gdp.n_v_heads;
        const g = gdp.Geometry.init(heads);
        var c0: gdp.Cache = .{};
        defer c0.deinit();
        c0.state = try api.zeros(&.{ @intCast(heads), gdp.dv, gdp.dk }, .float32);
        c0.hist = try api.zeros(&.{ 3, @intCast(g.channels) }, .float32);
        var c1: gdp.Cache = .{};
        defer c1.deinit();
        c1.state = try api.zeros(&.{ @intCast(heads), gdp.dv, gdp.dk }, .float32);
        c1.hist = try api.zeros(&.{ 3, @intCast(g.channels) }, .float32);
        var holds = [_]trace.Replay{ .{}, .{} };
        defer for (&holds) |*h| h.deinit();
        var hist_seqs = [_]Arr{ api.none, api.none };
        defer for (hist_seqs) |h| api.free(h);
        const params: gdp.Params = .{ .conv = gw.conv, .a_log = gw.A_log, .dt_bias = gw.dt_bias, .o_norm = gw.o_norm };
        const caches = [_]*gdp.Cache{ &c0, &c1 };
        const packed_w: c_int = @intCast(g.projected + g.gate_dim);
        const opts: gdp.Options = .{ .eps = c.norm_eps, .lower_bound = c.gdp.lower_bound };
        const prefill_rows: c_int = if (has_g17) 16 else 2;
        if (gw.in_proj != null) {
            const p_in = try api.zeros(&.{ 2, packed_w }, .bfloat16);
            defer api.free(p_in);
            // Warm plain batched decode (`gdp_conv_batch` + `gdp_step_batch`) alongside trace batch.
            c0.cold = true;
            c1.cold = false;
            const y_plain = try gdp.applyPackedBatch(&caches, p_in, params, opts);
            defer api.free(y_plain);
            try api.evalAll(&.{y_plain});
            const y = try trace.applyPackedTraceBatch(&caches, p_in, 1, params, opts, &holds, &hist_seqs);
            defer api.free(y);
            try api.evalAll(&.{y});

            // Warm `sushi_m5_gdp_step1` (`rows == 1`) across `COLD=true/false` so both PSOs are
            // cached before seal / `dryNoPipeline()` plan recording (avoiding 1024-thread dry fallback on M1/M2).
            const p_one = try api.zeros(&.{ 1, packed_w }, .bfloat16);
            defer api.free(p_one);
            for ([_]bool{ true, false }) |cold| {
                c0.cold = cold;
                const y1 = try gdp.applyPacked(&c0, p_one, params, opts);
                defer api.free(y1);
                try api.evalAll(&.{y1});
            }

            // Warm both `sushi_m5_gdp_step_trace_fused` specializations (`TILE8=false` for rows 1..4
            // and `TILE8=true` for rows 5..16) across `COLD=true/false` so req=1 compiles zero PSOs.
            const trace_widths: []const c_int = if (trace.tile8Enabled()) &.{ 2, 5 } else &.{2};
            for (trace_widths) |tw| {
                const p_tr = try api.zeros(&.{ tw, packed_w }, .bfloat16);
                defer api.free(p_tr);
                for ([_]bool{ true, false }) |cold| {
                    c0.cold = cold;
                    var th: trace.Replay = .{};
                    defer th.deinit();
                    var hs: Arr = api.none;
                    defer api.free(hs);
                    const yt = try trace.applyPackedTrace(&c0, p_tr, params, opts, &th, &hs);
                    defer api.free(yt);
                    try api.evalAll(&.{yt});
                }
            }

            const p_pf = try api.zeros(&.{ prefill_rows, packed_w }, .bfloat16);
            defer api.free(p_pf);
            for ([_]bool{ true, false }) |cold| {
                c0.cold = cold;
                const yp = try gdp.applyPacked(&c0, p_pf, params, opts);
                defer api.free(yp);
                try api.evalAll(&.{yp});
            }
        } else {
            const q = try api.zeros(&.{ 2, @intCast(g.q_dim) }, .bfloat16);
            defer api.free(q);
            const k = try api.zeros(&.{ 2, @intCast(g.k_dim) }, .bfloat16);
            defer api.free(k);
            const v = try api.zeros(&.{ 2, @intCast(g.output_dim * gdp.updates) }, .bfloat16);
            defer api.free(v);
            const gate = try api.zeros(&.{ 2, @intCast(g.output_dim) }, .bfloat16);
            defer api.free(gate);
            const db = try api.zeros(&.{ 2, @intCast(heads * gdp.updates) }, .bfloat16);
            defer api.free(db);
            const decay = try api.zeros(&.{ 2, @intCast(heads) }, .bfloat16);
            defer api.free(decay);
            c0.cold = true;
            c1.cold = false;
            const y_plain = try gdp.applySeparateBatch(&caches, q, k, v, gate, decay, db, params, opts);
            defer api.free(y_plain);
            try api.evalAll(&.{y_plain});
            const y = try trace.applySeparateTraceBatch(&caches, 1, q, k, v, gate, decay, db, params, opts, &holds, &hist_seqs);
            defer api.free(y);
            try api.evalAll(&.{y});

            const qp = try api.zeros(&.{ prefill_rows, @intCast(g.q_dim) }, .bfloat16);
            defer api.free(qp);
            const kp = try api.zeros(&.{ prefill_rows, @intCast(g.k_dim) }, .bfloat16);
            defer api.free(kp);
            const vp = try api.zeros(&.{ prefill_rows, @intCast(g.output_dim * gdp.updates) }, .bfloat16);
            defer api.free(vp);
            const gp = try api.zeros(&.{ prefill_rows, @intCast(g.output_dim) }, .bfloat16);
            defer api.free(gp);
            const dbp = try api.zeros(&.{ prefill_rows, @intCast(heads * gdp.updates) }, .bfloat16);
            defer api.free(dbp);
            const decp = try api.zeros(&.{ prefill_rows, @intCast(heads) }, .bfloat16);
            defer api.free(decp);
            for ([_]bool{ true, false }) |cold| {
                c0.cold = cold;
                const yp = try gdp.applySeparate(&c0, qp, kp, vp, gp, decp, dbp, params, opts);
                defer api.free(yp);
                try api.evalAll(&.{yp});
            }
        }
    }

    // 5. Non-slab DSA single + batched wave kernels (when kv_offload is disabled; slab path is warmed by rt.warmKernels).
    if (!has_kv_offload) {
        const attn_mod = @import("mistral5_attn.zig");
        const idx_mod = @import("mistral5_index.zig");
        const fp8 = c.dsa.fp8_kv_cache;
        const row_bytes: c_int = if (fp8) attn_mod.fp8_row_bytes else attn_mod.bf16_row_bytes;
        const warmHeads = struct {
            fn run(n_heads: u32, rb: c_int) !void {
                if (n_heads == 0 or n_heads > 128) return;
                const h: c_int = @intCast(n_heads);
                const c0 = try api.zeros(&.{ 257, rb }, .uint8);
                defer api.free(c0);
                const c1 = try api.zeros(&.{ 257, rb }, .uint8);
                defer api.free(c1);
                if (@rem(h, 16) == 0) {
                    const q1 = try api.zeros(&.{ 1, h * 256 }, .bfloat16);
                    defer api.free(q1);
                    const k1 = try api.zeros(&.{ 1, 256 }, .bfloat16);
                    defer api.free(k1);
                    const y = try attn_mod.attention(q1, k1, k1, c0, 256, null);
                    defer api.free(y);
                    try api.evalAll(&.{y});
                }
                const q2 = try api.zeros(&.{ 2, h * 256 }, .bfloat16);
                defer api.free(q2);
                const k2 = try api.zeros(&.{ 2, 256 }, .bfloat16);
                defer api.free(k2);
                const out2 = try api.zeros(&.{ 2, h * 256 }, .bfloat16);
                defer api.free(out2);
                const caches = [_]Arr{ c0, c1 };
                const row_counts = [_]c_int{ 1, 1 };
                const picks = [_]?Arr{ null, null };
                const kv_meta_0 = try api.newData(&[_]i32{ 0, 0, 1, 0 }, &.{4}, .int32);
                defer api.free(kv_meta_0);
                try attn_mod.attentionWave(q2, k2, k2, &caches, &.{ 0, 0 }, &row_counts, &picks, kv_meta_0, out2, 0);
                try api.evalAll(&.{out2});
                if (@rem(h, 16) == 0) {
                    const kv_meta_256 = try api.newData(&[_]i32{ 0, 256, 1, 256 }, &.{4}, .int32);
                    defer api.free(kv_meta_256);
                    try attn_mod.attentionWave(q2, k2, k2, &caches, &.{ 256, 256 }, &row_counts, &picks, kv_meta_256, out2, 0);
                    try api.evalAll(&.{out2});
                }
            }
        }.run;
        try warmHeads(c.n_heads, row_bytes);
        if (c.mtp) |m| {
            const mtp_rb: c_int = if (m.dsa.fp8_kv_cache) attn_mod.fp8_row_bytes else attn_mod.bf16_row_bytes;
            if (mtp_rb != row_bytes or shard.full_n_heads != c.n_heads) try warmHeads(shard.full_n_heads, mtp_rb);
        }

        const warmIndexWave = struct {
            fn run(stream: api.Stream, idx_heads: u32) !void {
                if (idx_heads == 0 or idx_heads > 64) return;
                const ih: c_int = @intCast(idx_heads);
                const p0: c_int = idx_mod.topk;
                const ic0 = try api.zeros(&.{ p0 + 1, 132 }, .uint8);
                defer api.free(ic0);
                const ic1 = try api.zeros(&.{ p0 + 1, 132 }, .uint8);
                defer api.free(ic1);
                const kn = try api.zeros(&.{ 2, 128 }, .bfloat16);
                defer api.free(kn);
                const fq = try api.zeros(&.{ 2 * ih, 132 }, .uint8);
                defer api.free(fq);
                const iw = try api.zeros(&.{ 2, ih }, .bfloat16);
                defer api.free(iw);
                const kv_meta = try api.newData(&[_]i32{ 0, p0, 1, p0 }, &.{4}, .int32);
                defer api.free(kv_meta);
                const proj: idx_mod.BatchProj = .{ .kn = kn, .scores = .{ .fq = fq, .weights = iw } };
                var picks_out = [_]?Arr{ null, null };
                defer for (picks_out) |p| if (p) |a| api.free(a);
                try idx_mod.selectWave(stream, &proj, 0, &.{ ic0, ic1 }, &.{ p0, p0 }, &.{ 1, 1 }, kv_meta, &picks_out, .solo);
                try api.evalAll(&.{ picks_out[0].?, picks_out[1].? });
            }
        }.run;
        var trunk_idx_heads: u32 = 0;
        for (c.layerSlice()) |l| {
            if (l.has_indexer) {
                trunk_idx_heads = c.dsa.n_heads;
                break;
            }
        }
        if (trunk_idx_heads != 0) try warmIndexWave(s, trunk_idx_heads);
        if (c.mtp) |m| {
            if (m.dsa.n_heads != 0 and m.dsa.n_heads != trunk_idx_heads) try warmIndexWave(s, m.dsa.n_heads);
        }
    }

    // 5b. Single-slot DSA index scorers (scalar + G17 NAX / non-NAX MMA) for both resident and kv-offload paths.
    {
        var trunk_idx_heads: u32 = 0;
        for (c.layerSlice()) |l| {
            if (l.has_indexer) {
                trunk_idx_heads = c.dsa.n_heads;
                break;
            }
        }
        if (trunk_idx_heads != 0) try warmIndexScore(trunk_idx_heads, has_g17);
        if (c.mtp) |m| {
            if (m.dsa.n_heads != 0 and m.dsa.n_heads != trunk_idx_heads) try warmIndexScore(m.dsa.n_heads, has_g17);
        }
    }

    // 6. Batched shortlist draft kernels (coarse2_topk_batch CAP=4/8, fast8_rerank_batch, draft_pick_batch).
    if (c.mtp != null) {
        try @import("../mtp_gate.zig").warmStep();
        try @import("mistral5_shortlist.zig").warmBatchPipelines(s, bound.output.mode, c.vocab_size, c.dim);
    }

    // 7. Follower KGrainOffset rotation/quantization PSOs (prevents late PSO compiles after seal on rank > 0).
    if (shard.isFollower()) {
        const fast6 = @import("../fast6_dense.zig");
        const fast8 = @import("../fast8_dense.zig");
        const mlp = @import("mistral5_mlp.zig");
        const OffsetEntry = struct {
            k_offset: schema.KGrainOffset,
            fast6_g1: bool = false,
            fast8: bool = false,
            relu2_d: c_int = 0,
        };
        var entries: [8]OffsetEntry = undefined;
        var n_entries: usize = 0;
        const record = struct {
            fn add(list: *[8]OffsetEntry, count: *usize, lin: schema.DenseLin, is_relu2: bool) void {
                if (lin.k_offset.isZero() or (lin.mode != .fast6_g1 and lin.mode != .fast8)) return;
                const d_c: c_int = if (is_relu2 and lin.mode == .fast6_g1) blk: {
                    const k_opt = fast6.inDimFor(lin.weight, lin.scales);
                    break :blk if (k_opt) |kv| std.math.cast(c_int, kv) orelse 0 else 0;
                } else 0;
                for (list[0..count.*]) |*e| {
                    if (e.k_offset == lin.k_offset and e.relu2_d == d_c) {
                        if (lin.mode == .fast6_g1) e.fast6_g1 = true else e.fast8 = true;
                        return;
                    }
                }
                if (count.* < list.len) {
                    list[count.*] = .{
                        .k_offset = lin.k_offset,
                        .fast6_g1 = lin.mode == .fast6_g1,
                        .fast8 = lin.mode == .fast8,
                        .relu2_d = d_c,
                    };
                    count.* += 1;
                }
            }
        }.add;
        for (bound.blocks) |b| {
            switch (b.attention) {
                .gdp => |g| record(&entries, &n_entries, g.wo, false),
                .dsa => |d| record(&entries, &n_entries, d.wo, false),
            }
            switch (b.ffn) {
                .dense => |d| record(&entries, &n_entries, d.w2, true),
                .moe => |m| record(&entries, &n_entries, m.shared_experts.w2, true),
                .none => {},
            }
        }
        if (n_entries > 0) {
            const x1 = try api.zeros(&.{ 1, 128 }, .bfloat16);
            defer api.free(x1);
            const x9 = try api.zeros(&.{ 9, 128 }, .bfloat16);
            defer api.free(x9);
            for (entries[0..n_entries]) |e| {
                const r1 = try fast8.rotateA16Rows(s, x1, e.k_offset);
                defer api.free(r1);
                try api.evalAll(&.{r1});
                if (has_g17 and e.fast6_g1) {
                    const q = try fast6.quantizeRowsG1(s, x9, e.k_offset);
                    defer q.deinit();
                    try api.evalAll(&.{ q.xq, q.xs });
                }
                if (has_g17 and e.fast8) {
                    const q = try fast8.quantizeRows(s, x9, false, e.k_offset);
                    defer q.deinit();
                    try api.evalAll(&.{ q.xq, q.xs });
                }
                if (e.relu2_d > 0) {
                    const ar = try mlp.activateScaledRotated(x1, c.clamp_scale, true, e.k_offset);
                    defer api.free(ar);
                    try api.evalAll(&.{ar});
                    if (has_g17 and e.relu2_d <= 16896 and @rem(e.relu2_d, 128) == 0) {
                        const xd = try api.zeros(&.{ 9, e.relu2_d }, .bfloat16);
                        defer api.free(xd);
                        const aq = try mlp.activateScaledQuantized(xd, c.clamp_scale, e.k_offset);
                        defer aq.deinit();
                        try api.evalAll(&.{ aq.xq, aq.xs });
                    }
                }
            }
        }
    }
}

fn isLargeFast6G1(lin: schema.DenseLin) bool {
    if (lin.mode != .fast6_g1 or lin.weight.ctx == null) return false;
    const sh = api.getShape(lin.weight);
    return sh.len >= 1 and sh[0] >= 12288;
}

fn hasFast6G1LargeTrunk(bound: *const schema.ModelWeights) bool {
    for (bound.blocks) |b| {
        switch (b.attention) {
            .gdp => |g| {
                if (g.in_proj) |ip| if (isLargeFast6G1(ip)) return true;
                for ([_]schema.DenseLin{ g.wq, g.wk, g.wv, g.wo, g.wo_gate, g.w_beta, g.w_decay }) |l| {
                    if (isLargeFast6G1(l)) return true;
                }
            },
            .dsa => |d| {
                if (d.qkv_proj) |qkv| if (isLargeFast6G1(qkv)) return true;
                for ([_]schema.DenseLin{ d.wq, d.wk, d.wv, d.wo, d.indexer.wq_b, d.indexer.wk, d.indexer.weights_proj }) |l| {
                    if (isLargeFast6G1(l)) return true;
                }
            },
        }
        switch (b.ffn) {
            .dense => |d| if (isLargeFast6G1(d.w1) or isLargeFast6G1(d.w2)) return true,
            .moe => |m| if (isLargeFast6G1(m.shared_experts.w1) or isLargeFast6G1(m.shared_experts.w2) or isLargeFast6G1(m.routed_expert_up_proj) or isLargeFast6G1(m.routed_expert_down_proj)) return true,
            .none => {},
        }
    }
    if (bound.mtp) |mt| {
        if (isLargeFast6G1(mt.linear)) return true;
        if (mt.attention.qkv_proj) |qkv| if (isLargeFast6G1(qkv)) return true;
        for ([_]schema.DenseLin{ mt.attention.wq, mt.attention.wk, mt.attention.wv, mt.attention.wo, mt.moe.shared_experts.w1, mt.moe.shared_experts.w2 }) |l| {
            if (isLargeFast6G1(l)) return true;
        }
    }
    return false;
}

fn warmNonNaxLatePipelines(s: api.Stream, c: *const config.Config, fast6_head: bool, fast6_large_trunk: bool) !void {
    const scope = api.enter(s);
    defer scope.end();

    const fast6 = @import("../fast6_dense.zig");
    const tables = @import("../fast6_g1_tables.zig");
    const k_words: c_int = @intCast(tables.wordsForK(128));
    if (fast6_head) {
        const mlp = @import("mistral5_mlp.zig");
        // Warm .splitk (N=1024, t=1..8), .gemv (N=1032, t=1..8), and .smat (t=9) for Y=f32.
        for ([_]c_int{ 1024, 1032 }) |n_warm| {
            const dw = try api.zeros(&.{ n_warm, k_words }, .int32);
            defer api.free(dw);
            const dsc = try api.zeros(&.{ 1, n_warm }, .float32);
            defer api.free(dsc);
            const max_t: c_int = if (n_warm == 1032) mlp.rows_max + 1 else mlp.rows_max;
            var t: c_int = 1;
            while (t <= max_t) : (t += 1) {
                const x = try api.zeros(&.{ t, 128 }, .bfloat16);
                defer api.free(x);
                const y = try fast6.linearF32Out(s, x, dw, dsc);
                defer api.free(y);
                try api.evalAll(&.{y});
            }
        }
    }
    // Non-NAX t=1 with N >= 12288 routes to sushi_fast6_g1_gemv_bm1_nr2_w6a16 (bit-exact with .gemv at t=2..8).
    const warm_large_head = fast6_head and c.vocab_size >= 12288;
    if (warm_large_head or fast6_large_trunk) {
        const dw = try api.zeros(&.{ 12288, k_words }, .int32);
        defer api.free(dw);
        const dsc = try api.zeros(&.{ 1, 12288 }, .float32);
        defer api.free(dsc);
        const x = try api.zeros(&.{ 1, 128 }, .bfloat16);
        defer api.free(x);
        if (warm_large_head) {
            const y_f32 = try fast6.linearF32Out(s, x, dw, dsc);
            defer api.free(y_f32);
            try api.evalAll(&.{y_f32});
        }
        if (fast6_large_trunk) {
            const y_bf = try fast6.linear(s, x, dw, dsc, .zero);
            defer api.free(y_bf);
            try api.evalAll(&.{y_bf});
        }
    }
    try fast6.warmNonNaxGemmTile(s);
}

pub const rows = types.rows;
pub const copyRows = types.copyRows;

pub fn of(xfm: *const trunk.Trunk) !*Model {
    const op = state.ofConst(xfm).model orelse return error.Mistral5ModelMissing;
    return @ptrCast(@alignCast(op));
}

pub const max_batch = types.max_batch;
pub const max_group_rows = types.max_group_rows;
pub const GroupSpec = state.GroupSpec;

pub const Model = struct {
    allocator: Allocator,
    config: config.Config,
    shard: types.ShardInfo = .{},
    storage: trunk.Weights,
    weights: schema.ModelWeights,
    stream: ?*stream_mod.StreamEngine = null,
    kv_offload: ?*offload.Runtime = null,
    s: api.Stream,
    mtp_enabled: bool,
    plain_keep_hidden: bool = true,
    own: Request,
    greedy_head: bool = true,
    lora_info: types.LoraRuntimeInfo = .{},
    macro_base_step: usize = 0,
    macro_logged: bool = false,
    sidecar_slots: [offload.max_slots_cap]SidecarBinding = @splat(.{}),
    restore_slots: [offload.max_slots_cap]RestoreBinding = @splat(.{}),

    const SidecarBinding = types.SidecarBinding;
    const RestoreBinding = state.RestoreBinding;

    pub fn unbindSidecarKey(self: *Model, cache_key: usize) void {
        for (&self.sidecar_slots) |*entry| {
            if (entry.cache_key == cache_key) entry.* = .{};
        }
    }

    pub fn bindSidecarSlot(self: *Model, cache_key: usize, slot: ?u8, pos: usize) void {
        if (cache_key == 0) return;
        self.unbindSidecarKey(cache_key);
        const idx = slot orelse return;
        if (idx >= self.sidecar_slots.len) return;
        self.sidecar_slots[idx] = .{
            .cache_key = cache_key,
            .captured_pos = pos,
            .slot_gen = if (self.kv_offload) |rt| rt.slot_req_gen[idx] else 0,
        };
    }

    pub fn lookupSidecarSlot(self: *const Model, cache_key: usize) ?u8 {
        if (cache_key == 0) return null;
        for (self.sidecar_slots, 0..) |entry, idx| {
            if (entry.cache_key != cache_key) continue;
            if (self.kv_offload) |rt| {
                if (idx >= rt.max_slots or rt.slot_free[idx] or rt.slot_req_gen[idx] != entry.slot_gen) return null;
            }
            return @intCast(idx);
        }
        return null;
    }

    pub fn restoreBinding(self: *Model, key: usize) ?*RestoreBinding {
        for (&self.restore_slots) |*entry| {
            if (entry.cache_key == key) return entry;
        }
        return null;
    }

    pub fn bindRestore(self: *Model, key: usize, r: *Request) void {
        r.offload_rt = if (self.kv_offload) |rt| @ptrCast(rt) else return;
        const entry = self.restoreBinding(key) orelse self.restoreBinding(0) orelse return;
        entry.* = .{ .cache_key = key, .request = r };
    }

    fn resolveOffloadDir(io: std.Io, buf: *[std.fs.max_path_bytes]u8) []const u8 {
        var override_buf: [std.fs.max_path_bytes]u8 = undefined;
        return @import("../disk_placement_client.zig").kvOffloadDir(@import("../runtime_state.zig").activeKvOffloadDir(io, &override_buf), buf);
    }

    threadlocal var fail_warmup_for_test = false;

    pub fn init(a: Allocator, cfg: *const @import("../model.zig").ModelConfig, w: *trunk.Weights, s: api.Stream) !*Model {
        const shard = try types.ShardInfo.fromModelConfig(cfg);
        const c_full_orig = config.Config.of(cfg) orelse return error.Mistral5ConfigMissing;
        var c_full = c_full_orig;
        if (!cfg.stream_mtp_head or shard.isFollower()) c_full.mtp = null;
        const c = shard.localConfig(c_full);
        if (cfg.lora.spec.isRequested() and shard.isActive()) return error.LoraUnsupportedTarget;
        if (shard.isActive()) {
            tp.setPlannedSize(shard.size);
            @import("../log.zig").info("[mistral5] tensor parallel: planned rank {d}/{d} (q_heads={d}, gdp_heads={d}, hidden={d}, shared={d}, experts=[{d}..{d}))\n", .{
                shard.rank,            shard.size,             shard.local_n_heads,
                shard.local_gdp_heads, shard.local_hidden_dim, shard.local_shared_hidden,
                shard.expert_lo,       shard.expert_hi,
            });
        }
        const streaming = types.isStreamingActive(cfg);
        const m = try a.create(Model);
        errdefer a.destroy(m);
        var vision_keys: std.ArrayList([]const u8) = .empty;
        defer vision_keys.deinit(a);
        const store = @import("mistral5_store.zig");
        {
            var it = w.map.keyIterator();
            while (it.next()) |k| {
                if (store.isVisionKey(k.*)) try vision_keys.append(a, k.*);
            }
        }
        var remaining = trunk.Weights.init(w.allocator);
        errdefer remaining.deinit();
        try remaining.map.ensureTotalCapacity(@intCast(vision_keys.items.len));
        var bound = try schema.ModelWeights.initWithShard(a, &c_full, w, cfg.has_vision and !shard.isFollower(), streaming, shard);
        errdefer bound.deinit(a);
        const lora_info: types.LoraRuntimeInfo = if (cfg.lora.spec.isRequested())
            try @import("mistral5_lora_rt.zig").loadAndBind(a, std.Io.Threaded.global_single_threaded.io(), cfg, &c_full_orig, &bound, s)
        else
            .{};
        const expert_stream: ?*stream_mod.StreamEngine = if (streaming) blk: {
            const dir = cfg.expert_source_dir orelse return error.MissingExpertSourceDir;
            const slots = if (cfg.expert_cache_slots > 0) cfg.expert_cache_slots else 2;
            break :blk try stream_mod.StreamEngine.initRange(
                a,
                std.Io.Threaded.global_single_threaded.io(),
                dir,
                &c,
                slots,
                cfg.expert_cache_bytes,
                @intCast(shard.expert_lo),
                @intCast(shard.expert_hi),
            );
        } else null;
        errdefer if (expert_stream) |es| es.deinit();
        const kv_off: ?*offload.Runtime = if (cfg.kv_offload_active) blk: {
            const bill = @import("mistral5_bill.zig");
            const mtp_on = c.mtp != null;
            const geom = bill.pageGeometryFor(&c, mtp_on);
            if (geom.offloaded_layers == 0 or geom.page_bytes == 0) break :blk null;
            const n_slabs_u64 = cfg.kv_offload_slab_bytes / geom.page_bytes;
            if (n_slabs_u64 == 0 or n_slabs_u64 > std.math.maxInt(u32)) return error.KvOffloadSlabTooSmall;
            const conc = @max(cfg.max_concurrent, 1);
            const pool_max_c = bill.offloadAdmittedConcurrency(&c, mtp_on, cfg.kv_offload_slab_bytes, offload.max_slots_cap, 4);
            if (pool_max_c < conc) return error.KvOffloadSlabTooSmall;
            // Allow hot `reconfigSeats` up to at least 8 seats when the slab pool supports it (or 4 on
            // tight <1 GiB pools) without forcing a reload when booted at default `max_concurrent = 1`.
            const reconfig_floor: u32 = if (cfg.kv_offload_slab_bytes >= (1 << 30)) 8 else 4;
            const max_slots: u8 = @intCast(@min(pool_max_c, @max(conc, reconfig_floor)));
            const io = std.Io.Threaded.global_single_threaded.io();
            var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
            const dir = resolveOffloadDir(io, &dir_buf);
            @import("../io_util.zig").makeDirPath(io, dir) catch {};
            const cap_ctx = cfg.contextCap();
            const max_ctx: u64 = if (cap_ctx > 0) cap_ctx else c.max_pos;
            const min_rps: u64 = @min(
                offload.SlabLayout.init(c.dsa.fp8_kv_cache).rows_per_slab,
                if (c.mtp) |h| offload.SlabLayout.init(h.dsa.fp8_kv_cache).rows_per_slab else offload.SlabLayout.fp8_rows_per_slab,
            );
            const max_pages: u32 = @intCast((max_ctx + min_rps - 1) / min_rps + 64);
            break :blk offload.Runtime.create(a, .{
                .cfg = c,
                .mtp_enabled = mtp_on,
                .geometry = geom,
                .n_slabs = @intCast(n_slabs_u64),
                .max_slots = max_slots,
                .max_pages = max_pages,
                .dir = dir,
            }) catch |err| return @import("../disk_placement_client.zig").kvOffloadInitError(dir, err);
        } else null;
        errdefer if (kv_off) |rt| rt.destroy();
        if (api.streamIsGpu(s)) {
            const has_g17 = @import("sushi_device").current().has(.matrix_g17);
            _ = @import("../tensor/matmul.zig").matrixUnits();
            try @import("../sparse_select.zig").probeTopk(s);
            const has_f8_out = bound.output.mode == .fast8;
            const has_f8_trunk = hasFast8Trunk(&bound);
            if (has_f8_out or has_f8_trunk) {
                try warmFast8Pipelines(s, c.vocab_size, c.dim, bound.output, has_f8_out, has_f8_trunk, has_g17);
            }
            if (bound.output.mode == .fast6_g1 and (c.vocab_size == 131072 or c.vocab_size == 262144)) {
                try @import("../fast6_dense.zig").warmGreedyHead(s);
            }
            if (has_g17) {
                const has_f6_out = bound.output.mode == .fast6_g1;
                if (has_f6_out or hasFast6G1Trunk(&bound)) try warmFast6NaxPipelines(s, c.dim, has_f6_out);
            } else {
                try warmNonNaxLatePipelines(s, &c, bound.output.mode == .fast6_g1, hasFast6G1LargeTrunk(&bound));
            }
            try warmMoeAndGdpPipelines(s, &c, &bound, has_g17, kv_off != null, shard);
            if (kv_off) |rt| try rt.warmKernels(s);
        } else if (@import("build_options").test_seams and fail_warmup_for_test) {
            return error.TestWarmupFailed;
        }
        // The shallow copy shares the caller's map until handoff. No fallible work may follow.
        var storage = w.*;
        for (vision_keys.items) |k| {
            if (storage.map.fetchRemove(k)) |kv| {
                remaining.map.putAssumeCapacityNoClobber(kv.key, kv.value);
            }
        }
        m.* = .{
            .allocator = a,
            .config = c,
            .shard = shard,
            .storage = storage,
            .weights = bound,
            .stream = expert_stream,
            .kv_offload = kv_off,
            .s = s,
            .greedy_head = if (std.c.getenv("SUSHI_M5_GREEDY_HEAD")) |v| @import("../io_util.zig").diagEnvValueOn(v) else true,
            .lora_info = lora_info,
            .mtp_enabled = c.mtp != null,
            .own = .{
                .spec = state.Spec.fromConfig(&c),
                .dim = c.dim,
                .limit = c.max_pos,
                .mtp_enabled = c.mtp != null,
                .offload_rt = if (kv_off) |rt| @ptrCast(rt) else null,
                .is_own = true,
            },
        };
        w.* = remaining;
        return m;
    }

    pub fn deinit(self: *Model) void {
        self.own.deinit();
        if (self.kv_offload) |rt| rt.destroy();
        if (self.stream) |st| st.deinit();
        self.weights.deinit(self.allocator);
        self.storage.deinit();
        self.allocator.destroy(self);
    }

    pub fn ensureOffload(self: *Model, r: *Request) !void {
        if (self.kv_offload) |rt| {
            _ = try r.attachOffload(@ptrCast(rt));
        }
    }

    pub fn request(self: *Model, ctx: *const trunk.ForwardCtx) *Request {
        return state.requestOf(ctx) orelse &self.own;
    }

    pub fn embed(self: *Model, ids: []const u32) !Arr {
        if (ids.len == 0) return error.InvalidMistral5Input;
        for (ids) |id| if (id >= self.config.vocab_size) return error.InvalidMistral5Input;
        const idx = try api.newData(ids.ptr, &.{@intCast(ids.len)}, .uint32);
        defer api.free(idx);
        return self.embedIndices(idx);
    }

    pub fn embedIndices(self: *Model, idx: Arr) !Arr {
        const e = self.weights.tok_embeddings;
        if (e.mode == .fast6_g1) return @import("../fast6_dense.zig").gatherDequantRows(self.s, idx, e.weight, e.scales);
        if (e.mode == .fast8) return @import("../fast8_dense.zig").gatherDequantRows(self.s, e.weight, e.scales, idx);
        return api.core_mod.handle(try api.ops_mod.take(api.core_mod.of(e.weight), api.core_mod.of(idx), 0));
    }

    pub fn lmHead(self: *Model, x: Arr) !Arr {
        const mlp = @import("mistral5_mlp.zig");
        const t = try mlp.rows(x, @intCast(self.config.dim));
        const o = self.weights.output;
        const raw = blk: {
            if (o.mode == .fast6_g1) break :blk try @import("../fast6_dense.zig").linearF32Out(self.s, x, o.weight, o.scales);
            if (o.mode == .fast8) break :blk try @import("../fast8_dense.zig").linearF32Out(self.s, x, o.weight, o.scales);
            const vocab: c_int = @intCast(self.config.vocab_size);
            if (mlp.rowsShapeAny(x, o.weight)) break :blk try headRows(x, o.weight, t);
            var cfg: api.KernelConfig = .{ .grid = .{ 32 * vocab, t, 1 }, .group = .{ 32, 1, 1 } };
            try cfg.addOutput(&.{ t, vocab }, .float32);
            try cfg.addTemplate("D", .{ .int = @intCast(self.config.dim) });
            try cfg.addTemplate("V", .{ .int = vocab });
            break :blk try api.launch1(try mlp.kernel(@import("metallib.zig").head), &.{ x, o.weight }, &cfg);
        };
        return fwd.applyLoraConsumeBase(self.s, raw, x, o.lora, .float32);
    }

    /// `x [T, D]` against the BF16 head as FP32 logits, up to `rows_max` rows a launch.
    fn headRows(x: Arr, w: Arr, t: c_int) !Arr {
        const mlp = @import("mistral5_mlp.zig");
        const max = mlp.rows_max;
        const head = @import("metallib.zig").head_rows;
        if (t <= max) return mlp.rowsLaunch(head, &.{ x, w }, .float32);
        const gpa = std.heap.c_allocator;
        const parts = try gpa.alloc(Arr, @intCast(@divTrunc(t + max - 1, max)));
        defer gpa.free(parts);
        var n: usize = 0;
        defer for (parts[0..n]) |p| api.free(p);
        var start: c_int = 0;
        while (start < t) : (start += max) {
            const rows_n = @min(max, t - start);
            const xs = try rows(x, @intCast(start), @intCast(start + rows_n));
            defer api.free(xs);
            parts[n] = try mlp.rowsLaunch(head, &.{ xs, w }, .float32);
            n += 1;
        }
        return api.concat(parts[0..n], 0);
    }

    pub fn setPlainKeepHidden(_: *Model, r: *Request, keep: bool) void {
        r.plain_keep_hidden = keep;
    }

    pub fn forwardPlain(self: *Model, r: *Request, id: u32) !Arr {
        if (r.verify != null) return error.Mistral5VerifyOpen;
        return self.forward(r, &.{id}, null, .last);
    }

    pub fn forwardBatch(self: *Model, reqs: []const *Request, ids: []const u32) !Arr {
        return self.joinPlain(reqs, ids, false);
    }

    pub fn joinPlain(self: *Model, reqs: []const *Request, ids: []const u32, keep: bool) !Arr {
        if (reqs.len == 0 or reqs.len > max_batch or reqs.len != ids.len) return error.InvalidMistral5Input;
        var groups: [max_batch]GroupSpec = undefined;
        for (reqs, 0..) |r, i| {
            if (r.verify != null) return error.Mistral5VerifyOpen;
            groups[i] = .{ .req = r, .ids = ids[i..][0..1] };
        }
        return self.join(groups[0..reqs.len], keep);
    }

    pub fn forwardGroups(self: *Model, groups: []const GroupSpec) !Arr {
        return self.join(groups, true);
    }

    pub fn joinHidden(self: *Model, groups: []const GroupSpec, keep_plain: bool) !Arr {
        if (groups.len == 0 or groups.len > max_batch) return error.InvalidMistral5Input;
        var ids: [max_group_rows]u32 = undefined;
        var batch: [max_batch]fwd.Group = undefined;
        var total: usize = 0;
        for (groups, 0..) |g, i| {
            const r = g.req;
            const n = g.ids.len;
            if (n == 0 or n > ids.len - total) return error.InvalidMistral5Input;
            for (groups[0..i]) |prev| if (prev.req == r) return error.InvalidMistral5Input;
            if (r.mtp_enabled != self.mtp_enabled) return error.Mistral5CacheLayoutMismatch;
            if (r.verify) |*v| {
                if (v.recorded or n > mtp.max_rows or n != v.n or !std.mem.eql(u32, g.ids, v.ids[0..v.n])) return error.SpecDecodeUnsupported;
            } else if (n != 1) return error.InvalidMistral5Input;
            @memcpy(ids[total..][0..n], g.ids);
            batch[i] = .{ .req = r, .rows = n };
            total += n;
        }
        if (tp.isLost()) return error.TpLost;
        for (ids[0..total]) |id| if (id >= self.config.vocab_size) return error.InvalidMistral5Input;
        for (groups) |g| {
            try self.ensureOffload(g.req);
            try g.req.reserve(g.req.reserveGoal(g.req.cache.pos + g.ids.len, g.req.end_tokens));
        }
        if (tp.canLeadLive()) try types.callUpper("tpLeadForwardGroups", .{ @as(*const types.ModelOpaque, @ptrCast(self)), @as(*const anyopaque, @ptrCast(groups.ptr)), groups.len });
        const emb = try self.embed(ids[0..total]);
        defer api.free(emb);
        errdefer for (groups) |g| {
            if (g.req.verify != null) g.req.abortVerify() else g.req.reset();
        };
        const h = try fwd.forwardGroups(self, batch[0..groups.len], emb);
        errdefer api.free(h);
        var off: usize = 0;
        for (groups) |g| {
            const r = g.req;
            const end = off + g.ids.len;
            if (r.verify != null or (r.mtp_enabled and keep_plain)) {
                const e = try rows(emb, off, end);
                defer api.free(e);
                const y = try rows(h, off, end);
                defer api.free(y);
                try self.updateHistory(r, e, y, g.ids.len, 0, mtp.prime);
            } else if (r.mtp_enabled) try discardHandover(r);
            try r.cache.advance(g.ids.len);
            off = end;
        }
        return h;
    }

    fn join(self: *Model, groups: []const GroupSpec, keep_plain: bool) !Arr {
        const h = try self.joinHidden(groups, keep_plain);
        defer api.free(h);
        return self.lmHead(h);
    }

    fn greedyHead(self: *Model, h: Arr, suppress: ?Arr) !Arr {
        const o = self.weights.output;
        return if (o.mode == .fast6_g1)
            try @import("../fast6_dense.zig").greedyArgmax(self.s, h, o.weight, o.scales, suppress)
        else
            try @import("../fast8_dense.zig").greedyArgmax(self.s, h, o.weight, o.scales, suppress);
    }

    /// Plain joined decode (1 <= reqs.len <= 8) with fused greedy argmax head (`fast6_dense.greedyArgmax`
    /// or `fast8_dense.greedyArgmax` per `greedyHeadSupported()`). Runs the exact same hidden/MTP
    /// handover as `joinPlain`, bypassing the full-vocab `f32` `lmHead` + `argmax_float32` materialization.
    pub fn joinPlainGreedy(self: *Model, reqs: []const *Request, ids: []const u32, keep: bool, suppress: ?Arr) !Arr {
        if (reqs.len == 0 or reqs.len > 8 or reqs.len != ids.len) return error.InvalidMistral5Input;
        if (!self.greedyHeadSupported()) return error.UnsupportedDtype;
        var groups: [8]GroupSpec = undefined;
        for (reqs, 0..) |r, i| {
            if (r.verify != null) return error.Mistral5VerifyOpen;
            groups[i] = .{ .req = r, .ids = ids[i..][0..1] };
        }
        const h = try self.joinHidden(groups[0..reqs.len], keep);
        defer api.free(h);
        return self.greedyHead(h, suppress);
    }

    /// Joined verify forward (`1 <= total_rows <= 8`) with fused greedy argmax head
    /// (`fast6_dense.greedyArgmax` or `fast8_dense.greedyArgmax` per `greedyHeadSupported()`).
    /// Runs the exact same hidden/MTP history recording as `forwardGroups`, returning `[total_rows]`
    /// `uint32` argmax token IDs and bypassing the full-vocab `f32` `lmHead` materialization.
    pub fn forwardGroupsGreedy(self: *Model, groups: []const GroupSpec, suppress: ?Arr) !Arr {
        if (groups.len == 0 or groups.len > 8) return error.InvalidMistral5Input;
        if (!self.greedyHeadSupported()) return error.UnsupportedDtype;
        var total: usize = 0;
        for (groups) |g| {
            if (g.ids.len == 0 or g.ids.len > 8 - total) return error.InvalidMistral5Input;
            total += g.ids.len;
        }
        const h = try self.joinHidden(groups, true);
        defer api.free(h);
        return self.greedyHead(h, suppress);
    }

    fn discardHandover(r: *Request) !void {
        try r.clearMtpRows(r.cache.pos -| 1, r.cache.pos);
        api.free(r.hidden);
        r.hidden = api.none;
    }

    // The shared round still calls finish(0). A plain step has already committed GDP.
    pub fn verifyPlain(self: *Model, r: *Request, id: u32) !Arr {
        const keep = r.plain_keep_hidden;
        r.plain_keep_hidden = false;
        defer r.plain_keep_hidden = keep;
        const logits = try self.forwardPlain(r, id);
        r.verify = .{ .mark_pos = r.cache.pos, .hidden = api.none, .n = 1 };
        return logits;
    }

    pub fn verifyPlainGreedy(self: *Model, r: *Request, id: u32, suppress: ?Arr) !Arr {
        if (!self.greedyHeadSupported()) return error.GreedyHeadUnsupported;
        if (r.verify != null) return error.Mistral5VerifyOpen;
        const keep = r.plain_keep_hidden;
        r.plain_keep_hidden = false;
        defer r.plain_keep_hidden = keep;
        const picked = try self.forwardChunk(r, &.{id}, null, .greedy_rows, 0, suppress);
        r.verify = .{ .mark_pos = r.cache.pos, .hidden = api.none, .n = 1 };
        return picked;
    }

    pub fn forwardVerifyGreedy(self: *Model, r: *Request, ids: []const u32, suppress: ?Arr) !Arr {
        if (!self.greedyHeadSupported()) return error.GreedyHeadUnsupported;
        return self.forwardChunk(r, ids, null, .greedy_rows, 0, suppress);
    }

    /// Primes MTP head KV for the tail `[first .. n)` of a macro prefill sub-chunk starting at
    /// absolute position `base`, where `h_tail` holds `h[first -| 1 .. n]` (at most `prime_tail_max + 1`
    /// rows) and `emb_tail` holds `emb[first .. n]` when `first < n` (at most `prime_tail_max` rows).
    /// Bit-exact with `updateHistory` + `primeAt` without retaining full chunk embeddings across layers.
    pub fn primeAtMacroTail(
        self: *Model,
        r: *Request,
        base: usize,
        n: usize,
        first: usize,
        emb_tail: Arr,
        h_tail: Arr,
    ) !void {
        const h_start = first -| 1;
        const h_rows = n - h_start;
        if (r.mtp_enabled) {
            const pos = (base + first) -| 1;
            try r.clearMtpRows(base -| 1, pos);
            if (n > first) {
                const prev = if (n > 1) try rows(h_tail, 0, n - 1 - h_start) else api.none;
                defer api.free(prev);
                const joined = if (first == 0 and n > 1) try api.concat(&.{ r.hidden, prev }, 0) else api.none;
                defer api.free(joined);
                const history = if (first != 0) prev else if (n == 1) r.hidden else joined;
                api.free(try mtp.prime(self, r, pos, emb_tail, history));
            }
        }
        const last = try rows(h_tail, h_rows - 1, h_rows);
        defer api.free(last);
        const saved = if (api.core_mod.of(last).store.len == bytes(last)) try api.retain(last) else try api.copyOwned(last);
        api.free(r.hidden);
        r.hidden = saved;
    }

    /// At target position i, head row i-1 consumes (token[i], target_hidden[i-1]).
    fn primeAt(self: *Model, r: *Request, base: usize, emb: Arr, h: Arr, n: usize, skip: usize, comptime predict: anytype) !void {
        if (r.mtp_enabled) {
            const first = @max(skip, @as(usize, @intFromBool(base == 0 or r.hidden.ctx == null)));
            const pos = (base + first) -| 1;
            try r.clearMtpRows(base -| 1, pos);
            if (n > first) {
                const e = try rows(emb, first, n);
                defer api.free(e);
                const prev = if (n > 1) try rows(h, first -| 1, n - 1) else api.none;
                defer api.free(prev);
                const joined = if (first == 0 and n > 1) try api.concat(&.{ r.hidden, prev }, 0) else api.none;
                defer api.free(joined);
                const history = if (first != 0) prev else if (n == 1) r.hidden else joined;
                api.free(try predict(self, r, pos, e, history));
            }
        }
        const last = try rows(h, n - 1, n);
        defer api.free(last);
        // Keep a standalone row without pinning a full prefill or verify sequence.
        const saved = if (api.core_mod.of(last).store.len == bytes(last)) try api.retain(last) else try api.copyOwned(last);
        api.free(r.hidden);
        r.hidden = saved;
    }

    fn updateHistory(self: *Model, r: *Request, emb: Arr, h: Arr, n: usize, rest: usize, comptime predict: anytype) !void {
        if (r.verify) |*v| {
            // Both forward outputs are immutable through finish or abort.
            if (r.mtp_enabled) v.emb_seq = try api.retain(emb);
            v.hidden_seq = try api.retain(h);
            v.recorded = true;
        } else if (r.mtp_enabled) {
            if (n == 1 and !(self.plain_keep_hidden and r.plain_keep_hidden)) {
                return discardHandover(r);
            }
            const skip = n -| (prime_tail_max -| rest);
            try self.primeAt(r, r.cache.pos, emb, h, n, skip, predict);
        }
    }

    pub fn forward(self: *Model, r: *Request, ids: []const u32, vision: ?types.VisionRows, mode: Mode) !Arr {
        return self.forwardChunk(r, ids, vision, mode, 0, null);
    }

    /// Whether this loaded model supports the fused greedy argmax LM head.
    /// `fast6_g1` uses `sushi_fast6_g1_greedy` (n=1) and `sushi_fast6_g1_greedy_multi` (n=2..8)
    /// for both 131072 and 262144 vocabs with identical FP32 dot order across widths;
    /// `fast8` stays restricted to 262144 so 131072-vocab MXFP4 remains bit-exact on its W8A8 head.
    pub fn greedyHeadSupported(self: *const Model) bool {
        if (self.weights.output.hasLora()) return false;
        const mode = self.weights.output.mode;
        return self.greedy_head and switch (mode) {
            .fast6_g1 => self.config.vocab_size == 131072 or self.config.vocab_size == 262144,
            .fast8 => self.config.vocab_size == 262144,
            else => false,
        };
    }

    fn greedyEnabled(self: *const Model) bool {
        // Plain decode with MTP keeps hidden handover and priming in `updateHistory` before the head.
        return self.greedyHeadSupported();
    }

    /// Whether a drafter verify or verifyPlain launch of `n` rows can return `[n]` u32 `pre_picked`
    /// token IDs directly via the fused greedy argmax head instead of full `[1, n, vocab]` FP32 logits.
    pub fn greedyVerifyEligible(self: *const Model, ctx: *const trunk.ForwardCtx, masked: bool, n: usize) bool {
        if (n == 0 or n > 8) return false;
        if (!ctx.argmax_only or ctx.want_logprobs or (masked and !ctx.allow_suppress)) return false;
        return self.greedyHeadSupported();
    }

    fn reserveForward(self: *Model, r: *Request, n: usize) !void {
        if (r.mtp_enabled != self.mtp_enabled) return error.Mistral5CacheLayoutMismatch;
        try self.ensureOffload(r);
        try r.reserve(r.reserveGoal(r.cache.pos + n, r.end_tokens));
    }

    fn forwardChunk(self: *Model, r: *Request, ids: []const u32, vision: ?types.VisionRows, mode: Mode, rest: usize, suppress: ?Arr) !Arr {
        try self.reserveForward(r, ids.len);
        const text_emb = try self.embed(ids);
        defer api.free(text_emb);
        const emb = if (vision) |v| try types.scatter(self.allocator, text_emb, ids, v) else try api.retain(text_emb);
        defer api.free(emb);
        return self.forwardEmbedded(r, emb, ids.len, mode, rest, suppress);
    }

    fn forwardEmbedded(self: *Model, r: *Request, emb: Arr, n: usize, mode: Mode, rest: usize, suppress: ?Arr) !Arr {
        errdefer if (r.verify == null) r.reset();
        if (r.verify) |*v| {
            if (v.recorded or n != v.n) return error.SpecDecodeUnsupported;
        }
        const h = try fwd.forward(self, r, emb);
        defer api.free(h);
        try self.updateHistory(r, emb, h, n, rest, mtp.prime);
        try r.cache.advance(n);
        if (n > 1 and rest == 0 and r.verify == null) {
            if (r.offload_rt) |raw_rt| if (r.offload_slot) |slot| asOffload(raw_rt).warmPrefillTail(slot, r.cache.pos, r.cache.pos -| 1);
        }
        const take = if (mode == .all or mode == .greedy_rows) n else 1;
        const selected = try rows(h, n - take, n);
        defer api.free(selected);
        if (mode == .hidden) return api.copyOwned(selected);
        const o = self.weights.output;
        if (mode == .greedy_rows and self.greedyHeadSupported() and take <= 8) {
            return if (o.mode == .fast6_g1)
                try @import("../fast6_dense.zig").greedyArgmax(self.s, selected, o.weight, o.scales, suppress)
            else
                try @import("../fast8_dense.zig").greedyArgmax(self.s, selected, o.weight, o.scales, suppress);
        }
        if (mode == .greedy and r.verify == null and self.greedyEnabled()) {
            const pick = if (o.mode == .fast6_g1)
                try @import("../fast6_dense.zig").greedyArgmax(self.s, selected, o.weight, o.scales, suppress)
            else
                try @import("../fast8_dense.zig").greedyArgmax(self.s, selected, o.weight, o.scales, suppress);
            defer api.free(pick);
            return api.reshape(pick, &.{ 1, 1, 1 });
        }
        const logits = try self.lmHead(selected);
        defer api.free(logits);
        return api.reshape(logits, &.{ 1, @intCast(take), @intCast(self.config.vocab_size) });
    }

    pub fn finishVerify(self: *Model, r: *Request, accepted: usize) !void {
        const v = if (r.verify) |*p| p else return error.Mistral5VerifyNotOpen;
        if (v.recorded) return self.finishRecorded(r, accepted, mtp.prime);
        _ = try v.commitPos(accepted);
        if (accepted + 1 == v.n) return r.dropVerify();
        const ids = v.ids;
        r.abortVerify();
        const h = try self.forward(r, ids[0 .. accepted + 1], null, .hidden);
        api.free(h);
    }

    fn finishRecorded(self: *Model, r: *Request, accepted: usize, comptime predict: anytype) !void {
        const v = &r.verify.?;
        const pos = try v.commitPos(accepted);
        try self.primeAt(r, v.mark_pos, v.emb_seq, v.hidden_seq, accepted + 1, 0, predict);
        // Once a prefix has been replayed in place, abort cannot undo it.
        errdefer r.reset();
        for (r.cache.gdpSlice(), 0..) |*layer, slot| {
            const replay = &v.gdp_state_seq[slot];
            if (accepted + 1 != v.n or replay.post_hist.ctx == null) {
                try restoreRow(2, layer.hist, v.gdp_hist_seq[slot], accepted + 1);
            }
            try @import("mistral5_gdp_trace.zig").commitReplay(replay, layer, accepted + 1, v.n);
        }
        r.cache.pos = pos;
        r.dropVerify();
        if (r.offload_rt) |raw_rt| {
            if (r.offload_slot) |slot| try asOffload(raw_rt).truncateSlot(slot, pos, pos -| 1);
        }
        // Submit prime + GDP rollback asynchronously so the GPU does not wait until draft setup.
        if (api.streamIsGpu(self.s)) try api.asyncEval(&.{});
    }
};

pub fn primeRest(ctx: *const trunk.ForwardCtx) usize {
    // A captured prefix can become the end of a later prompt.
    return if (ctx.holds_point) 0 else ctx.prefill_rest;
}

/// Scopes `engine.budgetWide` to a single wide forward (`n > verify_max`) or cache-growing reserve
/// so free pool buffers stay within the live headroom and are always lifted on exit (normal return,
/// error, or cancellation) before checkpoint capture, MTP draft, joined decode, or vision encode.
pub const ScopedWideCap = struct {
    slot: *api.engine.BudgetSlot,
    armed: bool = false,

    pub fn enter(xfm: *trunk.Trunk, n: usize) !ScopedWideCap {
        return enterIf(xfm, n > verify_max);
    }

    pub fn enterIf(xfm: *trunk.Trunk, arm: bool) !ScopedWideCap {
        const live = !api.core_mod.dryOn();
        var self: ScopedWideCap = .{ .slot = &xfm.cooler_budget, .armed = arm and live and !xfm.cooler_budget.wide };
        errdefer self.end();
        if (self.armed) {
            const room = @import("../billing/policy.zig").headroomNow(&xfm.config, 0).bound();
            try api.engine.budgetWide(self.slot, room);
        } else if (!arm and live and self.slot.wide) {
            api.engine.liftWide(self.slot, std.math.maxInt(u64)) catch {};
        }
        return self;
    }

    pub fn end(self: ScopedWideCap) void {
        if (!self.armed) return;
        api.engine.liftWide(self.slot, std.math.maxInt(u64)) catch {};
    }
};

pub fn forwardTrunk(xfm: *trunk.Trunk, ctx: *trunk.ForwardCtx, ids: Arr) !Arr {
    if (tp.isLost()) return error.TpLost;
    const m = try of(xfm);
    const r = m.request(ctx);
    const shape = api.getShape(ids);
    if (shape.len != 2 or shape[0] != 1 or shape[1] <= 0) return error.InvalidMistral5Input;
    const scope = api.enter(m.s);
    defer scope.end();
    const reset_needed = ctx.cache.step == 0;
    if (reset_needed) {
        if (r.cache.pos != 0 or r.verify != null or r.hidden.ctx != null) r.reset() else r.cache.reset();
    }
    if (r.cache.pos != ctx.cache.step or r.verify != null) return error.Mistral5CachePositionMismatch;
    try m.ensureOffload(r);
    const flat = try api.astype(ids, .uint32);
    defer api.free(flat);
    const mode = headMode(ctx, m.greedyEnabled(), xfm.suppress_mask != null);
    const n: usize = @intCast(shape[1]);
    const end_bound = ctx.cache.end_tokens;
    const reserve_need = r.reserveGoal(r.cache.pos +| n, end_bound);
    const will_reserve = reserve_need > 0 and (reserve_need > r.cache.capacity or r.cache.offload_kv != (r.offload_rt != null));
    // Arm BEFORE `r.reserve` so cache growth cannot stack on top of stale wide `pool_free`;
    // `in_use_0 + (ceiling - active_0)` yields the exact same `pool_limit` after `r.reserve` allocates.
    const wide_cap = try ScopedWideCap.enterIf(xfm, n > verify_max or will_reserve);
    defer wide_cap.end();
    if (reserve_need > 0) try r.reserve(reserve_need);
    r.end_tokens = end_bound;
    const vision: ?types.VisionRows = if (ctx.vision_embeddings) |ve| .{ .rows = ve, .offset = ctx.vision_splice_offset } else null;
    const prev_pp = @import("../tensor.zig").engine.setPassPhase(.{
        .kind = if (shape[1] > 1) .prefill else .decode,
        .active_slots = 1,
        .total_rows = @intCast(@min(shape[1], std.math.maxInt(u16))),
    });
    defer _ = @import("../tensor.zig").engine.setPassPhase(prev_pp);
    // A lazy sample is already a vocabulary index. Keep the gather dependent
    // on its device buffer so the next forward need not wait for a host read.
    // Under TP, the leader must read host token IDs to broadcast them to followers.
    if (!tp.on() and mode == .greedy and ctx.lazy_ids and shape[1] == 1 and vision == null) {
        try m.reserveForward(r, 1);
        const idx = try api.reshape(flat, &.{1});
        defer api.free(idx);
        const emb = try m.embedIndices(idx);
        defer api.free(emb);
        const out = try m.forwardEmbedded(r, emb, 1, mode, primeRest(ctx), xfm.suppress_mask);
        ctx.cache.step = r.cache.pos;
        return out;
    }
    const tokens = try api.hostResult(u32, flat, m.config.vocab_size);
    try m.reserveForward(r, tokens.len);
    if (tp.canLeadLive()) try types.callUpper("tpLeadForward", .{ @as(*const types.ModelOpaque, @ptrCast(m)), @as(*types.RequestOpaque, @ptrCast(r)), reset_needed, ctx.cache.end_tokens, tokens, vision });
    const out = try m.forwardChunk(r, tokens, vision, mode, primeRest(ctx), xfm.suppress_mask);
    ctx.cache.step = r.cache.pos;
    if (vision != null) {
        ctx.vision_splice_offset += std.mem.count(u32, tokens, &.{types.vision_image_id});
    }
    if (mode == .hidden) api.core_mod.close();
    return out;
}

test "mistral5 multi-row head logits equal each row's own launch and the FP32 sum" {
    const mlp = @import("mistral5_mlp.zig");
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const d = 264;
    const v = 77;
    const t = mlp.rows_max + 2;
    var rng = std.Random.DefaultPrng.init(17);
    const r = rng.random();
    var xs: [t * d]u16 = undefined;
    var ws: [v * d]u16 = undefined;
    for (&xs) |*b| b.* = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt(r.int(i8))) / 32)) >> 16);
    for (&ws) |*b| b.* = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt(r.int(i8))) / 64)) >> 16);
    const x = try api.newData(&xs, &.{ t, d }, .bfloat16);
    defer api.free(x);
    const w = try api.newData(&ws, &.{ v, d }, .bfloat16);
    defer api.free(w);
    const all = try Model.headRows(x, w, t);
    defer api.free(all);
    const got = try api.data(f32, all);
    for (0..t) |row| {
        for (0..v) |col| {
            var sum: f32 = 0;
            for (xs[row * d ..][0..d], ws[col * d ..][0..d]) |a, b|
                sum += @as(f32, @bitCast(@as(u32, a) << 16)) * @as(f32, @bitCast(@as(u32, b) << 16));
            try std.testing.expectApproxEqAbs(sum, got[row * v + col], 1e-3);
        }
        const one = try rows(x, row, row + 1);
        defer api.free(one);
        const alone = try Model.headRows(one, w, 1);
        defer api.free(alone);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(got[row * v ..][0..v]), std.mem.sliceAsBytes(try api.data(f32, alone)));
    }
}

test "mistral5 refuses invalid verify widths and context overflow before allocation" {
    var r: Request = .{ .limit = 4, .mtp_enabled = true };
    defer r.deinit();
    try expectError(error.SpecDecodeUnsupported, r.beginVerify(&.{}));
    try expectError(error.SpecDecodeUnsupported, r.beginVerify(&@as([verify_max + 1]u32, @splat(0))));
    try expectError(error.Mistral5ContextExceeded, r.reserve(5));
    r.limit = 1;
    try expectError(error.Mistral5ContextExceeded, r.beginVerify(&.{ 1, 2 }));
    try std.testing.expectEqual(0, r.residentBytes());
}

test "mistral5 a forward wider than a verify block scopes its pool cap and unwinds on exit and error" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const a = std.testing.allocator;

    var m: Model = undefined;
    m.s = api.stream();
    m.kv_offload = null;
    m.mtp_enabled = false;
    m.greedy_head = false;
    m.weights = undefined;
    m.weights.output = .{ .weight = api.none, .mode = .bf16 };
    m.config = try config.Config.parseParamsJson(a, @import("mistral5_fixtures.zig").config);
    defer m.config.deinit(a);
    var r: Request = .{ .limit = 64, .spec = .{ .gdp_count = 0, .dsa_count = 0 } };
    defer r.deinit();
    var xfm: trunk.Trunk = undefined;
    xfm.arch = .mistral5;
    xfm.config = .{ .model_type = "mistral5" };
    config.Config.set(&xfm.config, m.config);
    xfm.arch_state = .{};
    xfm.suppress_mask = null;
    xfm.cooler_budget = .{};
    defer api.engine.forgetSlot(&xfm.cooler_budget);
    state.of(&xfm).model = @ptrCast(&m);
    var cache = try trunk.KVCache.init(a, 0);
    defer cache.deinit();
    var moe_offset: usize = 0;
    var ctx: trunk.ForwardCtx = .{ .cache = &cache, .moe_seq_offset = &moe_offset, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    state.ctxOf(&ctx).request = &r;

    // Wide scope arms the slot cap while active and lifts it on end().
    {
        const sc = try ScopedWideCap.enter(&xfm, 64);
        try std.testing.expect(xfm.cooler_budget.wide);
        try std.testing.expect(xfm.cooler_budget.cap != null);
        sc.end();
        try std.testing.expect(!xfm.cooler_budget.wide);
        try std.testing.expect(xfm.cooler_budget.cap == null);
    }

    // An id past the vocabulary stops each forward before its first block: neither wide nor narrow leaks a cap.
    const bad: [64]u32 = @splat(m.config.vocab_size);
    for ([_]c_int{ 64, 1 }) |n| {
        if (n == 1) xfm.cooler_budget.wide = true; // verify narrow defensively clears a stale wide flag
        const ids = try api.newData(&bad, &.{ 1, n }, .uint32);
        defer api.free(ids);
        if (forwardTrunk(&xfm, &ctx, ids)) |out| {
            api.free(out);
            return error.TestUnexpectedResult;
        } else |_| {}
        try std.testing.expect(!xfm.cooler_budget.wide);
        try std.testing.expect(xfm.cooler_budget.cap == null);
    }

    // Reserve inside forwardTrunk runs under ScopedWideCap (cannot grow uncapped past live headroom) and unwinds.
    const bills_machine = @import("../billing/machine.zig");
    const bills_policy = @import("../billing/policy.zig");
    const gpu_mem = @import("../gpu_mem.zig");
    const wired_was = bills_machine.wiredLimitMbOverride().*;
    const act_was = gpu_mem.shared().active_bytes_override;
    const free_was = gpu_mem.shared().engine_free_override;
    defer {
        bills_machine.wiredLimitMbOverride().* = wired_was;
        gpu_mem.shared().active_bytes_override = act_was;
        gpu_mem.shared().engine_free_override = free_was;
        api.engine.budget(std.math.maxInt(u64)) catch {};
    }
    bills_machine.wiredLimitMbOverride().* = 10 * 1024;
    gpu_mem.shared().engine_free_override = 0;
    gpu_mem.shared().active_bytes_override = 0;
    const base_room = bills_policy.headroomNow(&xfm.config, 0).bound();
    try std.testing.expect(base_room >= 8 << 20);
    gpu_mem.shared().active_bytes_override = base_room - 64 * 1024;
    try std.testing.expectEqual(@as(u64, 64 * 1024), bills_policy.headroomNow(&xfm.config, 0).bound());
    var r_grow: Request = .{ .limit = 4096, .spec = .{ .gdp_count = 0, .dsa_count = 1 } };
    defer r_grow.deinit();
    state.ctxOf(&ctx).request = &r_grow;
    cache.end_tokens = 4096;
    const one_id = try api.newData(&[_]u32{0}, &.{ 1, 1 }, .uint32);
    defer api.free(one_id);
    try expectError(error.PoolOverBudget, forwardTrunk(&xfm, &ctx, one_id));
    try std.testing.expect(!xfm.cooler_budget.wide);
    try std.testing.expect(xfm.cooler_budget.cap == null);
}

test "mistral5 verify keeps the seed and exactly the accepted drafts" {
    for (1..verify_max + 1) |n| {
        var v: Verify = .{ .mark_pos = 17, .hidden = api.none, .n = n };
        try expectError(error.SpecDecodeUnsupported, v.commitPos(n));
        try expectError(error.SpecDecodeUnsupported, v.commitPos(std.math.maxInt(usize)));
        for (0..n) |accepted| {
            try std.testing.expectEqual(18 + accepted, try v.commitPos(accepted));
        }
    }
}

test "mistral5 GDP trace shapes match Nano and Flash cache rows" {
    try @import("mistral5_gdp_trace.zig").checkTraceShapes();
}

test "mistral5 GDP trace checkpoints equal fresh CPU prefixes" {
    try @import("mistral5_gdp_trace.zig").checkCpuPrefixes();
}

test "mistral5 recorded verify restores GDP and hidden without target weights" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const gdp = @import("mistral5_gdp.zig");
    const g = comptime gdp.Geometry.init(1);
    const ids = [_]u32{ 2, 1, 4, 3, 1, 2, 3 };
    const limit = 3 + 2 * ids.len;
    var r: Request = .{ .limit = limit, .spec = .{ .gdp_count = 1, .gdp_heads = 1, .dsa_count = 0 } };
    defer r.deinit();
    try r.reserve(limit);
    r.cache.pos = 3;
    const baseline = r.residentBytes();
    try r.beginVerify(&ids);
    const v = &r.verify.?;
    const before = r.residentBytes();
    try std.testing.expectEqual(baseline, before);
    var x: [ids.len][g.projected]f32 = undefined;
    for (&x, ids) |*row, id| @memset(row, @as(f32, @floatFromInt(id)) / 4);
    const xf = try api.newData(&x, &.{ ids.len, g.projected }, .float32);
    defer api.free(xf);
    const packed_w = g.projected + g.gate_dim;
    var packed_f: [ids.len][packed_w]f32 = @splat(@splat(0));
    for (&packed_f, &x) |*dst_row, *src_row| @memcpy(dst_row[0..g.projected], src_row);
    const pf = try api.newData(&packed_f, &.{ ids.len, packed_w }, .float32);
    defer api.free(pf);
    const packed_bf = try api.astype(pf, .bfloat16);
    defer api.free(packed_bf);
    const filter: [g.channels][4]f32 = @splat(.{ 0.125, 0.25, 0.5, 1 });
    const wf = try api.newData(&filter, &.{ g.channels, 4 }, .float32);
    defer api.free(wf);
    const conv = try api.astype(wf, .bfloat16);
    defer api.free(conv);
    const zero = try api.zeros(&.{1}, .float32);
    defer api.free(zero);
    const norm = try api.zeros(&.{64}, .bfloat16);
    defer api.free(norm);
    const layer = &r.cache.gdp[0];
    const original = layer.state.ctx;
    const trace = @import("mistral5_gdp_trace.zig");
    const params: gdp.Params = .{
        .conv = conv,
        .a_log = zero,
        .dt_bias = zero,
        .o_norm = norm,
    };
    const y = try trace.applyPackedTrace(layer, packed_bf, params, .{}, &v.gdp_state_seq[0], &v.gdp_hist_seq[0]);
    defer api.free(y);
    v.hidden_seq = try api.retain(xf);
    v.recorded = true;
    try r.cache.advance(ids.len);
    const trace_bytes = (64 * 128 + (ids.len + 1) * 3 * g.channels + ids.len * g.channels) * 4 + ids.len * 4 * 2;
    try std.testing.expectEqual(before + trace_bytes + @sizeOf(@TypeOf(x)), r.residentBytes());

    var cpu: [1][64][128]f32 = @splat(@splat(@splat(0)));
    var hist: [3][g.channels]f32 = @splat(@splat(0));
    var out: [64]f32 = undefined;
    const accepted = ids.len - 2;
    for (x[0 .. accepted + 1]) |*row| {
        gdp.rowCpuFor(1, &cpu, &hist, row, &@splat(0), &filter, .{0}, .{0}, &@splat(0), .{}, &out);
    }
    var m: Model = undefined;
    m.s = api.stream();
    try api.synchronize(api.stream());
    const dispatches = api.core_mod.stats().dispatches;
    try m.finishVerify(&r, accepted);
    // One replay and at most one compact hidden handover.
    try std.testing.expect(api.core_mod.stats().dispatches - dispatches <= 2);
    try std.testing.expect(r.verify == null and !layer.cold and layer.state.ctx == original);
    try std.testing.expectEqual(3 + accepted + 1, r.position());
    try std.testing.expectEqualSlices(f32, &x[accepted], try api.data(f32, r.hidden));
    try std.testing.expectEqualSlices(f32, @as(*const [3 * g.channels]f32, @ptrCast(&hist)), try api.data(f32, layer.hist));
    for (try api.data(f32, layer.state), 0..) |val, i| try std.testing.expectApproxEqAbs(cpu[0][i / 128][i % 128], val, 1e-5);

    const warm_bytes = r.residentBytes();
    const saved_state = (try api.data(f32, layer.state))[0 .. 64 * 128].*;
    try r.beginVerify(&ids);
    try std.testing.expectEqual(warm_bytes, r.residentBytes());
    const warm = &r.verify.?;
    const next = try trace.applyPackedTrace(layer, packed_bf, params, .{}, &warm.gdp_state_seq[0], &warm.gdp_hist_seq[0]);
    defer api.free(next);
    try r.cache.advance(ids.len);
    api.free(r.hidden);
    r.hidden = api.none;
    r.abortVerify();
    try std.testing.expect(r.verify == null and !layer.cold and layer.state.ctx == original);
    try std.testing.expectEqual(3 + accepted + 1, r.position());
    try std.testing.expectEqualSlices(f32, &x[accepted], try api.data(f32, r.hidden));
    try std.testing.expectEqualSlices(f32, &saved_state, try api.data(f32, layer.state));
    try std.testing.expectEqualSlices(f32, @as(*const [3 * g.channels]f32, @ptrCast(&hist)), try api.data(f32, layer.hist));
}

test "mistral5 recorded verify abort handles cold, convolution-only and untouched layers" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    var r: Request = .{ .limit = 2, .spec = .{ .gdp_count = 3, .gdp_heads = 1, .dsa_count = 0 } };
    defer r.deinit();
    try r.beginVerify(&.{ 1, 2 });
    try std.testing.expectEqual(0, r.residentBytes());
    try r.reserve(2);
    r.abortVerify();
    try std.testing.expect(r.cache.gdp[0].cold);
    const layers = r.cache.gdpSlice();
    layers[1].cold = false;
    layers[2].cold = false;
    const untouched = layers[2].state.ctx;
    const state_ctx = layers[1].state.ctx;
    try r.beginVerify(&.{ 1, 2 });
    layers[0].cold = false;
    const ch = comptime @import("mistral5_gdp.zig").Geometry.init(1).channels;
    const history: [3][3 * ch]f32 = .{ @splat(1), @splat(2), @splat(3) };
    r.verify.?.gdp_hist_seq[1] = try api.newData(&history, &.{ 3, 3, ch }, .float32);
    try restoreRow(2, layers[1].hist, r.verify.?.gdp_hist_seq[1], 0);
    r.abortVerify();
    try std.testing.expect(r.verify == null and layers[0].cold);
    try std.testing.expect(!layers[1].cold and layers[1].state.ctx == state_ctx);
    try std.testing.expectEqualSlices(f32, &history[0], try api.data(f32, layers[1].hist));
    try std.testing.expect(!layers[2].cold and layers[2].state.ctx == untouched);
}

test "mistral5 verify accepts widths through twelve" {
    var r: Request = .{ .limit = 12 };
    defer r.deinit();
    try r.beginVerify(&@as([12]u32, @splat(1)));
}

// Store both inputs directly so a wrong shift, offset or rejected write is visible without weights.
fn recordPairs(_: *Model, r: *Request, pos: usize, e: Arr, h: Arr) !Arr {
    const slot = r.cache.dsaSlice()[0];
    const n: usize = @intCast(api.getShape(e)[0]);
    inline for (.{ slot.kv, slot.index }, .{ e, h }) |dst, src| {
        const view = try rows(dst, pos, pos + n);
        defer api.free(view);
        try api.copyInto(view, src);
    }
    return api.none;
}

test "mistral5 deferred prime matches eager pairs and handover across verify widths" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    var m: Model = undefined;
    m.s = api.stream();
    m.plain_keep_hidden = true;
    var r: Request = .{ .limit = 14, .mtp_enabled = true, .spec = .{ .gdp_count = 0, .dsa_count = 0 } };
    defer r.deinit();
    r.cache.spec = r.spec;
    r.cache.mtp = true;
    r.cache.capacity = r.limit;
    const slot = &r.cache.dsa[0];
    slot.kv = try api.zeros(&.{ 14, 1 }, .uint8);
    slot.index = try api.zeros(&.{ 14, 1 }, .uint8);
    const tokens = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const states = [_]u8{ 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32 };
    const e = try api.newData(&tokens, &.{ 12, 1 }, .uint8);
    defer api.free(e);
    const h = try api.newData(states[1..].ptr, &.{ 12, 1 }, .uint8);
    defer api.free(h);
    for (1..13) |n| {
        for (0..n) |accepted| {
            r.dropVerify();
            api.free(r.hidden);
            r.hidden = api.none;
            r.cache.reset();
            r.cache.pos = 2;
            r.hidden = try api.newData(&states, &.{ 1, 1 }, .uint8);
            const ids: [12]u32 = @splat(1);
            try r.beginVerify(ids[0..n]);
            const emb = try rows(e, 0, n);
            defer api.free(emb);
            const seq = try rows(h, 0, n);
            defer api.free(seq);
            try m.updateHistory(&r, emb, seq, n, 0, recordPairs);
            try std.testing.expectEqual(api.core_mod.storeKey(emb), api.core_mod.storeKey(r.verify.?.emb_seq));
            try std.testing.expectEqual(api.core_mod.storeKey(seq), api.core_mod.storeKey(r.verify.?.hidden_seq));
            try r.cache.advance(n);
            try std.testing.expectEqual(states[0], (try api.data(u8, r.hidden))[0]);
            try m.finishRecorded(&r, accepted, recordPairs);
            const kept = accepted + 1;
            try std.testing.expectEqual(2 + kept, r.position());
            try std.testing.expectEqual(states[kept], (try api.data(u8, r.hidden))[0]);
            try std.testing.expectEqualSlices(u8, tokens[0..kept], (try api.data(u8, slot.kv))[1..][0..kept]);
            try std.testing.expectEqualSlices(u8, states[0..kept], (try api.data(u8, slot.index))[1..][0..kept]);
            try std.testing.expectEqual(0, (try api.data(u8, slot.kv))[1 + kept]);
            try slot.clearRows(1, 1 + kept);
        }
    }
    r.cache.pos = 2;
    _ = try recordPairs(&m, &r, 1, e, h);
    try m.updateHistory(&r, e, h, 12, 509, recordPairs);
    try std.testing.expectEqualSlices(u8, &@as([9]u8, @splat(0)), (try api.data(u8, slot.kv))[1..10]);
    try std.testing.expectEqualSlices(u8, tokens[9..], (try api.data(u8, slot.kv))[10..13]);
    try std.testing.expectEqualSlices(u8, states[9..12], (try api.data(u8, slot.index))[10..13]);
    var ctx: trunk.ForwardCtx = undefined;
    ctx.prefill_rest = prime_tail_max;
    ctx.holds_point = true;
    try m.updateHistory(&r, e, h, 12, primeRest(&ctx), recordPairs);
    r.cache.pos = 14;
    try std.testing.expectEqualSlices(u8, &tokens, (try api.data(u8, slot.kv))[1..13]);
    try std.testing.expectEqualSlices(u8, states[1..12], (try api.data(u8, slot.index))[2..13]);
    r.cache.pos = 2;
    ctx.holds_point = false;
    try m.updateHistory(&r, e, h, 12, primeRest(&ctx), recordPairs);
    try std.testing.expectEqualSlices(u8, &@as([12]u8, @splat(0)), (try api.data(u8, slot.index))[1..13]);
    try std.testing.expectEqual(states[12], (try api.data(u8, r.hidden))[0]);
    try r.beginVerify(&.{1});
    try m.updateHistory(&r, e, h, 1, 0, recordPairs);
    r.abortVerify();
    try std.testing.expectEqual(0, (try api.data(u8, slot.kv))[1]);
    try std.testing.expectEqual(states[12], (try api.data(u8, r.hidden))[0]);

    m.setPlainKeepHidden(&r, false);
    try m.updateHistory(&r, e, h, 1, 0, recordPairs);
    try std.testing.expect(r.hidden.ctx == null);
    try r.cache.advance(1);
    m.setPlainKeepHidden(&r, true);
    try m.updateHistory(&r, e, h, 1, 0, recordPairs);
    try std.testing.expectEqual(states[1], (try api.data(u8, r.hidden))[0]);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0 }, (try api.data(u8, slot.kv))[1..3]);
}

test "mistral5 recorded verify queues large settled rollback rows on GPU" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const ch = comptime @import("mistral5_gdp.zig").Geometry.init(40).channels;
    const hist = try api.zeros(&.{ 3, ch }, .float32);
    defer api.free(hist);
    const seq = try api.zeros(&.{ 2, 3, ch }, .float32);
    defer api.free(seq);
    try api.synchronize(api.stream());
    const data = try api.core_mod.hostBytes(api.core_mod.of(seq));
    std.mem.bytesAsSlice(f32, data)[6 * ch - 1] = 2;
    const before = api.core_mod.stats().dispatches;
    try restoreRow(2, hist, seq, 1);
    try std.testing.expectEqual(before + 1, api.core_mod.stats().dispatches);
    try std.testing.expectEqual(@as(f32, 2), (try api.data(f32, hist))[3 * ch - 1]);
}

test "mistral5 greedy head CPU gate" {
    var m: Model = undefined;
    var cfg: config.Config = undefined;
    cfg.vocab_size = 262144;
    m.config = cfg;
    m.greedy_head = true;
    inline for (.{ .fast6_g1, .fast8 }) |mode| {
        var weights: schema.ModelWeights = undefined;
        weights.output = .{ .weight = api.none, .mode = mode };
        m.weights = weights;
        m.mtp_enabled = false;
        try std.testing.expect(m.greedyHeadSupported());
        try std.testing.expect(m.greedyEnabled());
        m.mtp_enabled = true;
        try std.testing.expect(m.greedyHeadSupported());
        try std.testing.expect(m.greedyEnabled());
    }
    // 131072-vocab: enabled for fast6_g1 (W6A16 exact match), disabled for fast8 (MXFP4 stays on W8A8).
    m.config.vocab_size = 131072;
    {
        var weights: schema.ModelWeights = undefined;
        weights.output = .{ .weight = api.none, .mode = .fast6_g1 };
        m.weights = weights;
        m.mtp_enabled = false;
        try std.testing.expect(m.greedyHeadSupported());
        try std.testing.expect(m.greedyEnabled());
        m.mtp_enabled = true;
        try std.testing.expect(m.greedyHeadSupported());
        try std.testing.expect(m.greedyEnabled());
    }
    {
        var weights: schema.ModelWeights = undefined;
        weights.output = .{ .weight = api.none, .mode = .fast8 };
        m.weights = weights;
        m.mtp_enabled = false;
        try std.testing.expect(!m.greedyHeadSupported());
        try std.testing.expect(!m.greedyEnabled());
        m.mtp_enabled = true;
        try std.testing.expect(!m.greedyHeadSupported());
        try std.testing.expect(!m.greedyEnabled());
    }

    // Verify greedyVerifyEligible gates (both fast8 and fast6_g1 support 1..8; respects argmax_only/logprobs/suppress).
    var ctx: trunk.ForwardCtx = .{ .cache = undefined, .moe_seq_offset = undefined, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    m.config.vocab_size = 262144;
    m.weights.output = .{ .weight = api.none, .mode = .fast8 };
    try std.testing.expect(!m.greedyVerifyEligible(&ctx, false, 4));
    ctx.argmax_only = true;
    try std.testing.expect(m.greedyVerifyEligible(&ctx, false, 1));
    try std.testing.expect(m.greedyVerifyEligible(&ctx, false, 8));
    try std.testing.expect(!m.greedyVerifyEligible(&ctx, false, 0));
    try std.testing.expect(!m.greedyVerifyEligible(&ctx, false, 9));
    try std.testing.expect(m.greedyVerifyEligible(&ctx, true, 4));
    ctx.allow_suppress = false;
    try std.testing.expect(!m.greedyVerifyEligible(&ctx, true, 4));
    ctx.allow_suppress = true;
    ctx.want_logprobs = true;
    try std.testing.expect(!m.greedyVerifyEligible(&ctx, false, 4));
    ctx.want_logprobs = false;
    m.weights.output = .{ .weight = api.none, .mode = .fast6_g1 };
    try std.testing.expect(m.greedyVerifyEligible(&ctx, false, 1));
    try std.testing.expect(m.greedyVerifyEligible(&ctx, false, 2));
    try std.testing.expect(m.greedyVerifyEligible(&ctx, false, 4));
    try std.testing.expect(m.greedyVerifyEligible(&ctx, false, 8));
    try std.testing.expect(!m.greedyVerifyEligible(&ctx, false, 0));
    try std.testing.expect(!m.greedyVerifyEligible(&ctx, false, 9));
    ctx.want_logprobs = true;
    try std.testing.expect(!m.greedyVerifyEligible(&ctx, false, 4));
    ctx.want_logprobs = false;
    ctx.allow_suppress = false;
    try std.testing.expect(!m.greedyVerifyEligible(&ctx, true, 4));
    ctx.allow_suppress = true;
    ctx.argmax_only = false;
    try std.testing.expect(!m.greedyVerifyEligible(&ctx, false, 4));
    ctx.argmax_only = true;

    ctx = .{ .cache = undefined, .moe_seq_offset = undefined, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    try std.testing.expectEqual(Mode.last, headMode(&ctx, true, false));
    ctx.argmax_only = true;
    try std.testing.expectEqual(Mode.last, headMode(&ctx, true, false));
    ctx.lazy_logits = true;
    try std.testing.expectEqual(Mode.greedy, headMode(&ctx, true, false));
    try std.testing.expectEqual(Mode.last, headMode(&ctx, false, false));
    try std.testing.expectEqual(Mode.greedy, headMode(&ctx, true, true));
    ctx.allow_suppress = false;
    try std.testing.expectEqual(Mode.last, headMode(&ctx, true, true));
    ctx.want_logprobs = true;
    try std.testing.expectEqual(Mode.last, headMode(&ctx, true, false));
    ctx.skip_lm_head = true;
    try std.testing.expectEqual(Mode.hidden, headMode(&ctx, true, false));
}

test "mistral5 greedy head CPU plain batch capacity" {
    try std.testing.expectEqual(64, max_batch);
    try std.testing.expect(max_group_rows >= max_batch);
}

pub fn testFlashFast8HeadWarmWidth() !void {
    try std.testing.expectEqual(@as(c_int, 2560), fast8HeadWarmWidth(262144));
    try std.testing.expectEqual(@as(c_int, 1280), fast8HeadWarmWidth(1280));
    try std.testing.expectEqual(@as(c_int, 1280), fast8HeadWarmWidth(2562));
    try std.testing.expectEqual(@as(c_int, 1032), fast8HeadWarmWidth(1024));
    try std.testing.expectEqual(@as(c_int, 1032), fast8HeadWarmWidth(2561));
}

test "mistral5 non-NAX FAST8 head warm width matches NR=4 threshold for Flash and Nano" {
    try testFlashFast8HeadWarmWidth();
}

test "mistral5 GDP verify waves share one replay store and match serial prefixes" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const trace = @import("mistral5_gdp_trace.zig");
    const gdp = @import("mistral5_gdp.zig");
    const g = comptime gdp.Geometry.init(2);
    const width = g.projected + g.gate_dim;
    const n = 9;
    const t = 5;
    var data: [n * t * width]u16 = undefined;
    for (&data, 0..) |*v, j| v.* = @intCast(0x3d00 + j * 37 % 480 + (j % 7 % 2) * 32768);
    const x = try api.newData(&data, &.{ n * t, width }, .bfloat16);
    defer api.free(x);
    const conv = try api.newData(&data, &.{ g.channels, 4 }, .bfloat16);
    defer api.free(conv);
    const norm = try api.newData(&data, &.{g.output_dim}, .bfloat16);
    defer api.free(norm);
    const zero = try api.zeros(&.{g.heads}, .float32);
    defer api.free(zero);
    const p = gdp.Params{ .conv = conv, .a_log = zero, .dt_bias = zero, .o_norm = norm };
    const opts = gdp.Options{ .lower_bound = -0.5 };
    var batch: [n]gdp.Cache = @splat(.{});
    defer for (&batch) |*slot| slot.deinit();
    const ones: [g.heads * gdp.dv * gdp.dk]f32 = @splat(1);
    var caches: [n]*gdp.Cache = undefined;
    for (&batch, &caches, 0..) |*slot, *ptr, i| {
        ptr.* = slot;
        slot.state = try api.newData(&ones, &.{ g.heads, gdp.dv, gdp.dk }, .float32);
        slot.hist = try api.newData(&ones, &.{ 3, g.channels }, .float32);
        slot.cold = i == 0;
    }
    for ([_]bool{ true, false }) |is_packed| {
        if (!is_packed) batch[8].cold = true;
        var holds: [n]trace.Replay = @splat(.{});
        defer for (&holds) |*h| h.deinit();
        var histories: [n]Arr = @splat(api.none);
        defer for (histories) |h| api.free(h);
        const out = if (is_packed) try trace.applyPackedTraceBatch(&caches, x, t, p, opts, &holds, &histories) else blk: {
            var parts: [6]Arr = @splat(api.none);
            defer for (parts) |a| api.free(a);
            var col: c_int = 0;
            for (&parts, [_]c_int{ g.q_dim, g.k_dim, 3 * g.output_dim, g.output_dim, g.heads, 3 * g.heads }) |*a, w| {
                const view = try api.slice(x, &.{ 0, col }, &.{ n * t, col + w }, &.{ 1, 1 });
                defer api.free(view);
                a.* = try api.contiguous(view);
                col += w;
            }
            break :blk try trace.applySeparateTraceBatch(&caches, t, parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], p, opts, &holds, &histories);
        };
        defer api.free(out);
        const store = (try api.core_mod.ready(holds[0].z)).store;
        for (holds) |h| try std.testing.expect((try api.core_mod.ready(h.z)).store == store);
        for ([_]usize{ 0, 7, 8 }) |i| {
            var ref = gdp.Cache{ .cold = batch[i].cold };
            defer ref.deinit();
            ref.state = try api.copyOwned(batch[i].state);
            ref.hist = try api.copyOwned(batch[i].hist);
            const input = try rows(x, i * t, (i + 1) * t);
            defer api.free(input);
            var saved: trace.Replay = .{};
            defer saved.deinit();
            var hist = api.none;
            defer api.free(hist);
            const expected = try trace.applyPackedTrace(&ref, input, p, opts, &saved, &hist);
            defer api.free(expected);
            const kept: usize = if (i == 7) t else t - 1;
            var oracle_hist = api.none;
            defer api.free(oracle_hist);
            if (kept == t) {
                var oracle = gdp.Cache{ .cold = batch[i].cold };
                defer oracle.deinit();
                oracle.state = try api.copyOwned(batch[i].state);
                oracle.hist = try api.copyOwned(batch[i].hist);
                const oracle_out = try gdp.applyPacked(&oracle, input, p, opts);
                defer api.free(oracle_out);
                oracle_hist = try api.copyOwned(oracle.hist);
            }
            const pre_hist_key = api.core_mod.storeKey(batch[i].hist);
            const post_hist_key = api.core_mod.storeKey(holds[i].post_hist);
            try trace.commitReplay(&saved, &ref, kept, t);
            try trace.commitReplay(&holds[i], &batch[i], kept, t);
            try std.testing.expectEqualSlices(c_int, &.{ t, 3, g.channels }, api.getShape(histories[i]));
            try std.testing.expectEqualSlices(u16, try api.data(u16, expected), (try api.data(u16, out))[i * t * g.output_dim ..][0 .. t * g.output_dim]);
            try std.testing.expectEqualSlices(f32, try api.data(f32, hist), try api.data(f32, histories[i]));
            try std.testing.expectEqualSlices(f32, try api.data(f32, ref.state), try api.data(f32, batch[i].state));
            if (kept == t) {
                try std.testing.expectEqual(post_hist_key, api.core_mod.storeKey(batch[i].hist));
                try std.testing.expectEqualSlices(f32, try api.data(f32, oracle_hist), try api.data(f32, ref.hist));
                try std.testing.expectEqualSlices(f32, try api.data(f32, oracle_hist), try api.data(f32, batch[i].hist));
            } else {
                try std.testing.expectEqual(pre_hist_key, api.core_mod.storeKey(batch[i].hist));
                try std.testing.expectEqual(post_hist_key, api.core_mod.storeKey(holds[i].post_hist));
            }
        }
    }
}

test "mistral5 GDP replay commit swaps standalone post_hist only on full accept" {
    try api.requireGpu();
    const trace = @import("mistral5_gdp_trace.zig");
    const gdp = @import("mistral5_gdp.zig");
    const core = api.core_mod;
    const pre_s = [_]f32{ 1, 2 };
    const post_s = [_]f32{ 10, 20 };
    const pre_h = [_]f32{ 3, 4, 5, 6 };
    const post_h = [_]f32{ 30, 40, 50, 60 };
    const z_dummy = [_]f32{ 0, 0, 0 };

    var cache: gdp.Cache = .{};
    defer cache.deinit();
    cache.state = try api.newData(&pre_s, &.{2}, .float32);
    cache.hist = try api.newData(&pre_h, &.{ 2, 2 }, .float32);

    var replay: trace.Replay = .{};
    defer replay.deinit();
    replay.post = try api.newData(&post_s, &.{2}, .float32);
    replay.post_hist = try api.newData(&post_h, &.{ 2, 2 }, .float32);
    replay.z = try api.newData(&z_dummy, &.{3}, .float32);

    const post_s_key = core.storeKey(replay.post);
    const post_h_key = core.storeKey(replay.post_hist);
    const pre_s_key = core.storeKey(cache.state);
    const pre_h_key = core.storeKey(cache.hist);

    // Partial accept must leave standalone post_hist unswapped.
    try @import("../test_expect.zig").expectError(error.TensorShape, trace.commitReplay(&replay, &cache, 0, 3));
    try std.testing.expectEqual(pre_h_key, core.storeKey(cache.hist));
    try std.testing.expectEqual(post_h_key, core.storeKey(replay.post_hist));

    // Full accept swaps both state and post_hist by handle without copying.
    try trace.commitReplay(&replay, &cache, 3, 3);
    try std.testing.expectEqual(post_s_key, core.storeKey(cache.state));
    try std.testing.expectEqual(post_h_key, core.storeKey(cache.hist));
    try std.testing.expectEqual(pre_s_key, core.storeKey(replay.post));
    try std.testing.expectEqual(pre_h_key, core.storeKey(replay.post_hist));
    replay.deinit();
    try std.testing.expectEqualSlices(f32, &post_s, try api.data(f32, cache.state));
    try std.testing.expectEqualSlices(f32, &post_h, try api.data(f32, cache.hist));
}

test "mistral5 warmIndexScore launches score_mma with 256 threads (8 SIMD groups) and score_nax with 128 threads (4 SIMD groups)" {
    const idx = @import("mistral5_index.zig");
    const mma = warm_index_rows[1];
    try std.testing.expectEqualStrings(idx.specs[3].name, mma[1].name);
    try std.testing.expectEqual(256, mma[2]);
    const scalar = warm_index_rows_nax[0];
    const nax = warm_index_rows_nax[1];
    try std.testing.expectEqualStrings(idx.specs[2].name, scalar[1].name);
    try std.testing.expectEqual(32, scalar[2]);
    try std.testing.expectEqual(@as(c_int, 16), nax[0]);
    try std.testing.expectEqualStrings(idx.specs[4].name, nax[1].name);
    try std.testing.expect(nax[1].nax);
    try std.testing.expectEqual(128, nax[2]);
}

test "mistral5 Model.init leaves caller weight map intact on warmup failure" {
    const a = std.testing.allocator;
    var c = try config.Config.parseParamsJson(a, @import("mistral5_fixtures.zig").config);
    defer c.deinit(a);
    c.n_blocks = 0;
    c.n_sublayers = 0;

    // Binding only reads shape and dtype. Keep the tensor headers on the stack.
    const core = @import("../tensor/core.zig");
    var table: api.Tensor = undefined;
    table.dtype = .bfloat16;
    try table.setShape(&.{ @intCast(c.vocab_size), @intCast(c.dim) });
    var norm: api.Tensor = undefined;
    norm.dtype = .bfloat16;
    try norm.setShape(&.{@intCast(c.dim)});
    var read: api.Tensor = undefined;
    read.dtype = .float32;
    try read.setShape(&.{@intCast(c.wide_res.num_streams)});

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var w = trunk.Weights.init(arena.allocator());
    try w.map.put("tok_embeddings.weight", core.handle(&table));
    try w.map.put("output.weight", core.handle(&table));
    try w.map.put("norm.weight", core.handle(&norm));
    try w.map.put("wide_residual_readout.read_logit", core.handle(&read));
    const key = "vision_encoder.norm.weight";
    try w.map.put(try arena.allocator().dupe(u8, key), api.none);
    const count = w.map.count();

    Model.fail_warmup_for_test = true;
    defer Model.fail_warmup_for_test = false;
    var cfg_fail = @import("../model.zig").ModelConfig{ .model_type = "mistral5" };
    cfg_fail.setOwnConfig(c);
    try expectError(error.TestWarmupFailed, Model.init(a, &cfg_fail, &w, api.nonGpuStream()));
    try std.testing.expect(w.map.contains(key));
    try std.testing.expectEqual(count, w.map.count());
}

test "mistral5 fast6 warmup regnax K selects representative SPLITS" {
    try std.testing.expectEqual(@as(c_int, 1536), fast6WarmRegnaxK(5632));
    try std.testing.expectEqual(@as(c_int, 1536), fast6WarmRegnaxK(3072));
    try std.testing.expectEqual(@as(c_int, 1536), fast6WarmRegnaxK(1536));
    try std.testing.expectEqual(@as(c_int, 768), fast6WarmRegnaxK(1024));
    try std.testing.expectEqual(@as(c_int, 768), fast6WarmRegnaxK(768));
    try std.testing.expectEqual(@as(c_int, 128), fast6WarmRegnaxK(512));
    try std.testing.expectEqual(@as(c_int, 128), fast6WarmRegnaxK(0));
}

test "mistral5 GDP warmup cache deinit handles partial initialization" {
    try api.requireGpu();
    const gdp = @import("mistral5_gdp.zig");
    const scope = api.enter(api.stream());
    defer scope.end();

    var partial: gdp.Cache = .{};
    defer partial.deinit();
    partial.state = try api.zeros(&.{ 1, gdp.dv, gdp.dk }, .float32);
    try std.testing.expect(partial.state.ctx != null);
    try std.testing.expect(partial.hist.ctx == null);
    partial.deinit();
    try std.testing.expect(partial.state.ctx == null);
    try std.testing.expect(partial.hist.ctx == null);
}

test "mistral5 finishRecorded handover initializes GPU stream cleanly" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    var m: Model = undefined;
    m.s = api.stream();
    m.plain_keep_hidden = true;
    var r: Request = .{ .limit = 6, .mtp_enabled = true, .spec = .{ .gdp_count = 0, .dsa_count = 0 } };
    defer r.deinit();
    r.cache.spec = r.spec;
    r.cache.mtp = true;
    r.cache.capacity = r.limit;
    r.cache.dsa[0].kv = try api.zeros(&.{ 6, 1 }, .uint8);
    r.cache.dsa[0].index = try api.zeros(&.{ 6, 1 }, .uint8);
    r.cache.pos = 1;
    const states = [_]u8{ 10, 11, 12, 13 };
    r.hidden = try api.newData(&states, &.{ 1, 1 }, .uint8);
    try r.beginVerify(&.{ 1, 2, 3 });
    const tokens = [_]u8{ 4, 5, 6 };
    const e = try api.newData(&tokens, &.{ 3, 1 }, .uint8);
    defer api.free(e);
    const h = try api.newData(states[1..].ptr, &.{ 3, 1 }, .uint8);
    defer api.free(h);
    try m.updateHistory(&r, e, h, 3, 0, recordPairs);
    try r.cache.advance(3);
    try m.finishRecorded(&r, 1, recordPairs);
    try std.testing.expect(r.verify == null);
    try std.testing.expectEqual(@as(usize, 3), r.position());
    try std.testing.expectEqual(states[2], (try api.data(u8, r.hidden))[0]);
}

test "mistral5 RaggedWarmKey and Pair1WarmKey distinguish TP-sharded trunk vs unsharded MTP expert counts" {
    var keys: [3]RaggedWarmKey = undefined;
    var count: usize = 0;
    const a: RaggedWarmKey = .{ .experts = 256, .l = 1536, .max_h = 4096, .topk = 10, .clamp_bits = @bitCast(@as(f32, 16.0)) };
    const a_mtp: RaggedWarmKey = .{ .experts = 512, .l = 1536, .max_h = 4096, .topk = 10, .clamp_bits = @bitCast(@as(f32, 16.0)) };
    const b: RaggedWarmKey = .{ .experts = 256, .l = 1536, .max_h = 7168, .topk = 10, .clamp_bits = @bitCast(@as(f32, 16.0)) };
    const c: RaggedWarmKey = .{ .experts = 256, .l = 1536, .max_h = 4000, .topk = 10, .clamp_bits = @bitCast(@as(f32, 16.0)) };
    try std.testing.expect(addUniqueRaggedWarmKey(&keys, &count, a));
    try std.testing.expect(!addUniqueRaggedWarmKey(&keys, &count, a));
    try std.testing.expect(addUniqueRaggedWarmKey(&keys, &count, a_mtp));
    try std.testing.expect(!addUniqueRaggedWarmKey(&keys, &count, a_mtp));
    try std.testing.expect(addUniqueRaggedWarmKey(&keys, &count, b));
    try std.testing.expect(!addUniqueRaggedWarmKey(&keys, &count, b));
    try std.testing.expect(!addUniqueRaggedWarmKey(&keys, &count, c));
    try std.testing.expectEqual(@as(usize, 3), count);
    try std.testing.expectEqual(@as(c_int, 256), keys[0].experts);
    try std.testing.expectEqual(@as(c_int, 512), keys[1].experts);
    try std.testing.expectEqual(@as(c_int, 7168), keys[2].max_h);

    var p1_keys: [3]Pair1WarmKey = undefined;
    var p1_count: usize = 0;
    const p_trunk: Pair1WarmKey = .{ .experts = 256, .width = 1536, .max_h = 7168 };
    const p_mtp: Pair1WarmKey = .{ .experts = 512, .width = 1536, .max_h = 7168 };
    const p_other: Pair1WarmKey = .{ .experts = 256, .width = 1536, .max_h = 4096 };
    const p_extra: Pair1WarmKey = .{ .experts = 256, .width = 1536, .max_h = 3072 };
    try std.testing.expect(addUniquePair1WarmKey(&p1_keys, &p1_count, p_trunk));
    try std.testing.expect(!addUniquePair1WarmKey(&p1_keys, &p1_count, p_trunk));
    try std.testing.expect(addUniquePair1WarmKey(&p1_keys, &p1_count, p_mtp));
    try std.testing.expect(!addUniquePair1WarmKey(&p1_keys, &p1_count, p_mtp));
    try std.testing.expect(addUniquePair1WarmKey(&p1_keys, &p1_count, p_other));
    try std.testing.expect(!addUniquePair1WarmKey(&p1_keys, &p1_count, p_extra));
    try std.testing.expectEqual(@as(usize, 3), p1_count);

    var full_keys: [config.max_blocks + 1]RaggedWarmKey = undefined;
    var full_count: usize = 0;
    for (0..config.max_blocks + 1) |i| {
        const k: RaggedWarmKey = .{
            .experts = 256,
            .l = 1536,
            .max_h = @intCast(32 * (i + 1)),
            .topk = 10,
            .clamp_bits = @bitCast(@as(f32, 16.0)),
        };
        try std.testing.expect(addUniqueRaggedWarmKey(&full_keys, &full_count, k));
        try std.testing.expect(!addUniqueRaggedWarmKey(&full_keys, &full_count, k));
    }
    try std.testing.expectEqual(@as(usize, config.max_blocks + 1), full_count);
    try std.testing.expect(full_count > 64);
}

test "mistral5 warmNonNaxLatePipelines precompiles FAST6-G1 bm1_nr2 with zero late compiles" {
    try api.requireGpu();
    const device = @import("sushi_device");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const dev_scope = device.withProfile(device.simdOnly());
    defer dev_scope.end();

    const a = std.testing.allocator;
    var c = try config.Config.parseParamsJson(a, @import("mistral5_fixtures.zig").config);
    defer c.deinit(a);
    c.n_blocks = 0;
    c.n_sublayers = 0;
    c.vocab_size = 12288;

    try warmNonNaxLatePipelines(s, &c, true, true);

    const fast6 = @import("../fast6_dense.zig");
    const dw = try api.zeros(&.{ 12288, 26 }, .int32);
    defer api.free(dw);
    const dsc = try api.zeros(&.{ 1, 12288 }, .float32);
    defer api.free(dsc);
    const x = try api.zeros(&.{ 1, 128 }, .bfloat16);
    defer api.free(x);

    const before = api.engine.pipelinesMade().count;
    const y_f32 = try fast6.linearF32Out(s, x, dw, dsc);
    defer api.free(y_f32);
    const y_bf = try fast6.linear(s, x, dw, dsc, .zero);
    defer api.free(y_bf);
    try api.evalAll(&.{ y_f32, y_bf });
    try std.testing.expectEqual(before, api.engine.pipelinesMade().count);
}

test "mistral5 plain tick rejects duplicate requests at the slot ceiling" {
    var m: Model = undefined;
    m.mtp_enabled = false;
    var requests: [max_batch]Request = @splat(.{});
    var reqs: [max_batch]*Request = undefined;
    for (&requests, 0..) |*r, i| reqs[i] = r;
    reqs[reqs.len - 1] = reqs[0];
    const ids: [reqs.len]u32 = @splat(1);
    try expectError(error.InvalidMistral5Input, m.joinPlain(&reqs, &ids, false));
}

test "mistral5 reserveForward uses stepped growth and honors verify boundary" {
    const t = std.testing;
    var m: Model = undefined;
    m.mtp_enabled = false;
    m.kv_offload = null;

    var r: Request = .{ .limit = 1_048_576, .end_tokens = 1_000_035, .spec = .{ .gdp_count = 0, .dsa_count = 0 } };
    defer r.deinit();
    try r.reserve(547);
    r.cache.pos = 547;
    try m.reserveForward(&r, 1);
    try t.expectEqual(@as(usize, 2048), r.cache.capacity);

    // Logical end bound still caps stepped growth on plain decode.
    r.cache.pos = 2048;
    r.end_tokens = 2100;
    try m.reserveForward(&r, 1);
    try t.expectEqual(@as(usize, 2100), r.cache.capacity);

    // Open verify round grows only to its exact boundary.
    r.cache.pos = 2100;
    r.end_tokens = 1_000_035;
    try r.beginVerify(&.{ 1, 2, 3 });
    defer r.abortVerify();
    try m.reserveForward(&r, 3);
    try t.expectEqual(@as(usize, 2103), r.cache.capacity);
}
