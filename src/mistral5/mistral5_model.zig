//! Per-request recurrent state and the target/MTP boundary.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const state = @import("mistral5_state.zig");
const config = @import("mistral5_config.zig");
const schema = @import("mistral5_weights.zig");
const mtp = @import("mistral5_mtp.zig");
const fwd = @import("mistral5_forward.zig");
const media = @import("mistral5_media.zig");
const vision_mod = @import("mistral5_vision.zig");
const load_mod = @import("mistral5_load.zig");
const stream_mod = @import("mistral5_stream.zig");
const offload = @import("mistral5_offload.zig");
const expectError = @import("../test_expect.zig").expectError;
const Arr = api.Arr;
const Allocator = std.mem.Allocator;
const Mode = enum { last, all, hidden, greedy, greedy_rows };

fn headMode(ctx: *const trunk.ForwardCtx, enabled: bool, masked: bool) Mode {
    if (ctx.skip_lm_head) return .hidden;
    // Only the lazy sampler accepts a pre-picked [1,1,1] token.
    if (enabled and ctx.lazy_logits and ctx.argmax_only and !ctx.want_logprobs and (!masked or ctx.allow_suppress)) return .greedy;
    return .last;
}

const verify_max = @max(12, mtp.max_rows);
const prime_tail_max = 512;

const Verify = struct {
    mark_pos: usize,
    gdp_cold: [state.max_gdp]bool = @splat(false),
    hidden: Arr,
    ids: [verify_max]u32 = undefined,
    n: usize,
    emb_seq: Arr = api.none,
    hidden_seq: Arr = api.none,
    // The forward slot holds a single post-state and compact replay inputs.
    gdp_state_seq: [state.max_gdp]@import("mistral5_gdp_trace.zig").Replay = @splat(.{}),
    gdp_hist_seq: [state.max_gdp]Arr = @splat(api.none),
    gdp_count: u16 = 0,
    recorded: bool = false,

    pub fn clearSlot(v: *Verify, slot: usize) void {
        v.gdp_state_seq[slot].deinit();
        api.free(v.gdp_hist_seq[slot]);
        v.gdp_hist_seq[slot] = api.none;
    }

    fn commitPos(v: *const Verify, accepted: usize) !usize {
        if (accepted >= v.n) return error.SpecDecodeUnsupported;
        return v.mark_pos + accepted + 1;
    }
};

fn bytes(a: Arr) u64 {
    return if (a.ctx != null) api.size(a) * api.itemsize(a) else 0;
}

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

pub const Request = struct {
    spec: state.Spec = .{},
    dim: u32 = 3072,
    cache: state.Cache = .{},
    hidden: Arr = api.none,
    plain_keep_hidden: bool = true,
    verify: ?Verify = null,
    mtp_enabled: bool = false,
    limit: usize = 0,
    offload_rt: ?*offload.Runtime = null,
    offload_slot: ?u8 = null,
    last_kvp_restored_entry: u64 = 0,

    pub fn init(_: Allocator, _: usize) !Request {
        return .{};
    }

    pub fn attachOffload(self: *Request, rt: *offload.Runtime) !u8 {
        self.offload_rt = rt;
        if (self.offload_slot) |slot| return slot;
        const slot = try rt.allocSlot();
        self.offload_slot = slot;
        return slot;
    }

    pub fn detachOffload(self: *Request) void {
        if (self.offload_slot) |slot| {
            if (self.offload_rt) |rt| rt.freeSlot(slot);
            self.offload_slot = null;
        }
    }

    pub fn position(self: *const Request) usize {
        return self.cache.pos;
    }

    pub fn residentBytes(self: *const Request) u64 {
        var total = self.cache.residentBytes() + bytes(self.hidden);
        if (self.verify) |*v| {
            total += bytes(v.hidden_seq) + bytes(v.emb_seq);
            if (v.hidden.ctx != null and (self.hidden.ctx == null or api.core_mod.storeKey(v.hidden) != api.core_mod.storeKey(self.hidden))) total += bytes(v.hidden);
            for (0..v.gdp_count) |i| {
                const saved = &v.gdp_state_seq[i];
                total += bytes(saved.post) + bytes(saved.post_hist) + bytes(saved.z) + bytes(saved.decay) + bytes(saved.beta) + bytes(v.gdp_hist_seq[i]);
            }
        }
        return total;
    }

    pub fn reserve(self: *Request, need: usize) !void {
        if (need > self.limit) return error.Mistral5ContextExceeded;
        if (self.offload_rt) |rt| {
            if (self.offload_slot == null) _ = try self.attachOffload(rt);
        }
        const want_offload = self.offload_rt != null;
        if (need <= self.cache.capacity and self.cache.offload_kv == want_offload) return;
        // Only the initial forward may grow an open round, before any trace runs.
        if (self.verify) |*v| {
            if (need != v.mark_pos + v.n) return error.Mistral5VerifyOpen;
        }
        var next = try state.Cache.initWithOffload(self.spec, need, self.mtp_enabled, want_offload);
        errdefer next.deinit();
        if (self.cache.pos != 0) {
            for (self.cache.dsaSlice(), next.dsaSlice(), 0..) |src, dst, i| {
                if (src.index.ctx == null) continue;
                const committed = self.cache.pos - @as(usize, @intFromBool(i == self.spec.dsa_count));
                if (committed == 0) continue;
                if (src.kv.ctx != null and dst.kv.ctx != null) try copyRows(dst.kv, src.kv, committed);
                try copyRows(dst.index, src.index, committed);
            }
            for (next.gdpSlice(), self.cache.gdpSlice()) |*dst, *src| std.mem.swap(@TypeOf(dst.*), dst, src);
            next.pos = self.cache.pos;
        }
        self.cache.deinit();
        self.cache = next;
    }

    fn dropVerify(self: *Request) void {
        if (self.verify) |*v| {
            api.free(v.hidden);
            api.free(v.emb_seq);
            api.free(v.hidden_seq);
            for (0..v.gdp_count) |i| v.clearSlot(i);
            self.verify = null;
        }
    }

    pub fn reset(self: *Request) void {
        self.dropVerify();
        api.free(self.hidden);
        self.hidden = api.none;
        self.cache.reset();
        self.last_kvp_restored_entry = 0;
        // Release the offload slot immediately on `releaseState -> request.reset()` so the next
        // queued request can acquire it before HTTP response teardown calls `Slot.deinit()`.
        self.detachOffload();
    }

    fn clearMtpRows(self: *Request, lo: usize, hi: usize) !void {
        try self.cache.dsa[self.spec.dsa_count].clearRows(lo, hi);
        if (self.offload_rt) |rt| if (self.offload_slot) |slot| try rt.clearRows(slot, @intCast(self.spec.dsa_count), lo, hi);
    }

    pub fn deinit(self: *Request) void {
        self.reset();
        self.cache.deinit();
    }

    pub fn beginVerify(self: *Request, ids: []const u32) !void {
        if (self.verify != null) return error.Mistral5VerifyOpen;
        if (ids.len == 0 or ids.len > verify_max) return error.SpecDecodeUnsupported;
        if (self.cache.pos + ids.len > self.limit) return error.Mistral5ContextExceeded;
        if (self.spec.gdp_count > state.max_gdp) return error.TensorShape;
        self.verify = .{
            .mark_pos = self.cache.pos,
            .hidden = if (self.hidden.ctx != null) try api.retain(self.hidden) else api.none,
            .n = ids.len,
            .gdp_count = self.spec.gdp_count,
        };
        const v = &self.verify.?;
        for (self.cache.gdp[0..v.gdp_count], 0..) |layer, i|
            v.gdp_cold[i] = self.cache.capacity == 0 or layer.cold;
        @memcpy(v.ids[0..ids.len], ids);
    }

    pub fn abortVerify(self: *Request) void {
        const v = if (self.verify) |*p| p else return;
        const mark_pos = v.mark_pos;
        for (self.cache.gdp[0..v.gdp_count], 0..) |*layer, i| {
            layer.cold = v.gdp_cold[i];
        }
        self.cache.pos = mark_pos;
        api.free(self.hidden);
        self.hidden = v.hidden;
        v.hidden = api.none;
        self.dropVerify();
        if (self.offload_rt) |rt| {
            if (self.offload_slot) |slot| rt.truncateSlot(slot, mark_pos, mark_pos -| 1) catch {};
        }
    }
};

const warm_index_rows = blk: {
    const idx = @import("mistral5_index.zig");
    break :blk .{ .{ 1, idx.specs[2], 32, 8 }, .{ 8, idx.specs[3], 256, 32 } };
};

fn warmIndexScore(n_heads: u32) !void {
    if (n_heads == 0 or n_heads > 64) return;
    const mlp = @import("mistral5_mlp.zig");
    const idx = @import("mistral5_index.zig");
    const h: c_int = @intCast(n_heads);
    const start = try api.zeros(&.{1}, .int32);
    defer api.free(start);
    const keys = try api.zeros(&.{ 8, 132 }, .uint8);
    defer api.free(keys);
    const wscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(n_heads * 128)));
    const wbits: c_int = @bitCast(wscale);
    inline for (warm_index_rows) |row| {
        const t: c_int = row[0];
        const spec = row[1];
        const group: c_int = row[2];
        const ktile: c_int = row[3];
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

fn warmFast8Pipelines(s: api.Stream, vocab: usize, has_fast8_output: bool, has_fast8_trunk: bool, has_g17: bool) !void {
    const scope = api.enter(s);
    defer scope.end();
    const fast8 = @import("../fast8_dense.zig");
    if (has_fast8_output) {
        // Dummy FAST8 weight (G=128) so gemvW8A16 warms BM_V=1..8 (NR=4 for BM_V<=2, NR=2 for BM_V=3..8),
        // plus t=9 to warm the smat Y=f32 PSO.
        const n = fast8HeadWarmWidth(vocab);
        const dw = try api.zeros(&.{ n, 128 }, .int8);
        defer api.free(dw);
        const dsc = try api.zeros(&.{ 1, n }, .float16);
        defer api.free(dsc);
        for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }) |t| {
            const x = try api.zeros(&.{ t, 128 }, .bfloat16);
            defer api.free(x);
            const y = try fast8.linearF32Out(s, x, dw, dsc);
            defer api.free(y);
            try api.evalAll(&.{y});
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
                const y = try fast8.linear(s, x, tw, tsc);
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

fn warmFast6NaxPipelines(s: api.Stream, dim: usize) !void {
    const scope = api.enter(s);
    defer scope.end();
    const fast6 = @import("../fast6_dense.zig");
    const tables = @import("../fast6_g1_tables.zig");
    // 1. Small N <= 4096, M=1..3 -> sushi_fast6_g1_gemv_w6a16_splitk (T=bf16, BM_V=1/2/3).
    {
        const k_words: c_int = @intCast(tables.wordsForK(128));
        const dw = try api.zeros(&.{ 1024, k_words }, .int32);
        defer api.free(dw);
        const dsc = try api.zeros(&.{ 1, 1024 }, .float32);
        defer api.free(dsc);
        for ([_]c_int{ 1, 2, 3 }) |t| {
            const x = try api.zeros(&.{ t, 128 }, .bfloat16);
            defer api.free(x);
            const y_bf = try fast6.linear(s, x, dw, dsc);
            defer api.free(y_bf);
            const y_f32 = try fast6.linearF32Out(s, x, dw, dsc);
            defer api.free(y_f32);
            try api.evalAll(&.{ y_bf, y_f32 });
        }
    }
    // 2. Medium N > 1024, M=4..8 -> sushi_fast6_g1_gemv_w6a16 (T=bf16, BM_V=4..8).
    {
        const k_words: c_int = @intCast(tables.wordsForK(128));
        const dw = try api.zeros(&.{ 1032, k_words }, .int32);
        defer api.free(dw);
        const dsc = try api.zeros(&.{ 1, 1032 }, .float32);
        defer api.free(dsc);
        for ([_]c_int{ 4, 5, 6, 7, 8 }) |t| {
            const x = try api.zeros(&.{ t, 128 }, .bfloat16);
            defer api.free(x);
            const y_bf = try fast6.linear(s, x, dw, dsc);
            defer api.free(y_bf);
            const y_f32 = try fast6.linearF32Out(s, x, dw, dsc);
            defer api.free(y_f32);
            try api.evalAll(&.{ y_bf, y_f32 });
        }
    }
    // 3. Large N > 4096, K >= 12*64 (768), M=1..2 -> gemv_w6a16 (BM_V=1) + sushi_fast6_g1_sg8x8_w6a16.
    {
        const k_words: c_int = @intCast(tables.wordsForK(768));
        const dw = try api.zeros(&.{ 4104, k_words }, .int32);
        defer api.free(dw);
        const dsc = try api.zeros(&.{ 1, 4104 }, .float32);
        defer api.free(dsc);
        for ([_]c_int{ 1, 2 }) |t| {
            const x = try api.zeros(&.{ t, 768 }, .bfloat16);
            defer api.free(x);
            const y_bf = try fast6.linear(s, x, dw, dsc);
            defer api.free(y_bf);
            const y_f32 = try fast6.linearF32Out(s, x, dw, dsc);
            defer api.free(y_f32);
            try api.evalAll(&.{ y_bf, y_f32 });
        }
    }
    // 4. M=9 on G17 -> quantized sushi_fast6_g1_regnax16 (F32-out) using representative K so SPLITS matches `dim`.
    {
        const k: c_int = fast6WarmRegnaxK(dim);
        const k_words: c_int = @intCast(tables.wordsForK(@intCast(k)));
        const dw = try api.zeros(&.{ 1032, k_words }, .int32);
        defer api.free(dw);
        const dsc = try api.zeros(&.{ 1, 1032 }, .float32);
        defer api.free(dsc);
        const x = try api.zeros(&.{ 9, k }, .bfloat16);
        defer api.free(x);
        const y_f32 = try fast6.linearF32Out(s, x, dw, dsc);
        defer api.free(y_f32);
        try api.evalAll(&.{y_f32});
    }
}

const RaggedWarmKey = struct {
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
) !void {
    const scope = api.enter(s);
    defer scope.end();

    // Locate first pair1 MoE bank, all unique ragged MoE bank shapes, resident router expert counts, and first GDP block.
    const ragged_mod = @import("mistral5_lossless_kernels.zig");
    var first_pair1: ?@import("mistral5_pair1_moe.zig").Pair1MoeBank = null;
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
                if (moe_w.bank != .streamed) {
                    const gsh = api.getShape(moe_w.gate.weight);
                    if (gsh.len >= 1) addResidentExp(&resident_exps, &resident_exp_count, gsh[0]);
                }
                switch (moe_w.bank) {
                    .pair1 => |bank| if (first_pair1 == null) {
                        first_pair1 = bank;
                    },
                    .ragged => |bank| {
                        const key: RaggedWarmKey = .{
                            .l = @intCast(c.moe.latent_dim),
                            .max_h = bank.max_h,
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
        if (mtp_w.moe.bank != .streamed) {
            const gsh = api.getShape(mtp_w.moe.gate.weight);
            if (gsh.len >= 1) addResidentExp(&resident_exps, &resident_exp_count, gsh[0]);
        }
        switch (mtp_w.moe.bank) {
            .pair1 => |bank| if (first_pair1 == null) {
                first_pair1 = bank;
            },
            .ragged => |bank| {
                const key: RaggedWarmKey = .{
                    .l = @intCast(c.moe.latent_dim),
                    .max_h = bank.max_h,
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
            }
        }
    }

    // 2. PAIR1 STQ MoE: warm decode (m=1) and NAX int8_single (m=decodeTokensG17+1).
    if (first_pair1) |bank| {
        const pair1 = @import("mistral5_pair1_moe.zig");
        const l: c_int = bank.width;
        const topk: c_int = @intCast(c.moe.top_k);
        const t_int8: c_int = if (has_g17) pair1.decodeTokensG17(@intCast(bank.max_h)) + 1 else 0;
        const max_t: usize = @intCast(@max(1, t_int8));
        var id_buf = try std.heap.c_allocator.alloc(u32, max_t * @as(usize, @intCast(topk)));
        defer std.heap.c_allocator.free(id_buf);
        for (0..max_t) |row| {
            for (0..@as(usize, @intCast(topk))) |k| {
                id_buf[row * @as(usize, @intCast(topk)) + k] = @intCast(k % @as(usize, @intCast(bank.experts)));
            }
        }
        const widths: [2]c_int = .{ 1, t_int8 };
        for (widths) |t| {
            if (t <= 0) continue;
            const tu: usize = @intCast(t);
            const ku: usize = @intCast(topk);
            const latent = try api.zeros(&.{ t, l }, .bfloat16);
            defer api.free(latent);
            const ids = try api.newData(id_buf[0 .. tu * ku].ptr, &.{ t, topk }, .uint32);
            defer api.free(ids);
            const weights = try api.zeros(&.{ t, topk }, .float32);
            defer api.free(weights);
            const out = try pair1.forwardPair1Moe(latent, ids, weights, bank, topk);
            defer api.free(out);
            try api.evalAll(&.{out});
        }
    }

    // 3. MXFP4 ragged MoE: warm decode (m=1), grouped decode (m=2), and sorted GEMM (m=naxMinRows) for every unique bank shape.
    if (ragged_count > 0) {
        const l: c_int = @intCast(c.moe.latent_dim);
        const topk: c_int = @intCast(c.moe.top_k);
        const ku: usize = @intCast(topk);
        const sorted_t: c_int = ragged_mod.naxMinRows();
        const max_t: usize = @intCast(@max(2, sorted_t));
        var id_buf = try std.heap.c_allocator.alloc(u32, max_t * ku);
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
            const y = try trace.applyPackedTraceBatch(&caches, p_in, 1, params, opts, &holds, &hist_seqs);
            defer api.free(y);
            try api.evalAll(&.{y});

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
            if (mtp_rb != row_bytes) try warmHeads(c.n_heads, mtp_rb);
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
                try idx_mod.selectWave(stream, &proj, 0, &.{ ic0, ic1 }, &.{ p0, p0 }, &.{ 1, 1 }, kv_meta, &picks_out);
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

    // 6. Batched shortlist draft kernels (coarse2_topk_batch CAP=4/8, fast8_rerank_batch, draft_pick_batch).
    if (c.mtp != null) {
        try @import("mistral5_shortlist.zig").warmBatchPipelines(s, bound.output.mode, c.vocab_size, c.dim);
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
    const k_words: c_int = 26; // fast6_g1_tables.wordsForK(128)
    if (fast6_head) {
        const mlp = @import("mistral5_mlp.zig");
        // Dummy FAST6-G1 weight with N > 1024 so gemvG1W6A16 warms sushi_fast6_g1_gemv_bm1_w6a16 (t=1)
        // and sushi_fast6_g1_gemv_w6a16 (t=2..rows_max) for smaller projections, plus t=9 to warm smat Y=f32.
        const dw = try api.zeros(&.{ 1032, k_words }, .int32);
        defer api.free(dw);
        const dsc = try api.zeros(&.{ 1, 1032 }, .float32);
        defer api.free(dsc);
        var t: c_int = 1;
        while (t <= mlp.rows_max + 1) : (t += 1) {
            const x = try api.zeros(&.{ t, 128 }, .bfloat16);
            defer api.free(x);
            const y = try fast6.linearF32Out(s, x, dw, dsc);
            defer api.free(y);
            try api.evalAll(&.{y});
        }
    }
    // Non-NAX t=1 with N >= 12288 routes to sushi_fast6_g1_gemv_bm1_nr2_w6a16; precompile
    // Y=f32 (LM head) and/or Y=bf16 (large trunk projections such as Nano 12288/18528, Flash 22528/30880).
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
            const y_bf = try fast6.linear(s, x, dw, dsc);
            defer api.free(y_bf);
            try api.evalAll(&.{y_bf});
        }
    }
    try fast6.warmNonNaxGemmTile(s);

    var trunk_heads: u32 = 0;
    for (c.layerSlice()) |l| {
        if (l.has_indexer) {
            trunk_heads = c.dsa.n_heads;
            break;
        }
    }
    if (trunk_heads != 0) try warmIndexScore(trunk_heads);
    if (c.mtp) |m| {
        if (m.dsa.n_heads != 0 and m.dsa.n_heads != trunk_heads) try warmIndexScore(m.dsa.n_heads);
    }
}

pub fn rows(x: Arr, start: usize, end: usize) !Arr {
    if (start == 0 and end == api.getShape(x)[0]) return api.retain(x);
    return api.slice(x, &.{ @intCast(start), 0 }, &.{ @intCast(end), api.getShape(x)[1] }, &.{ 1, 1 });
}

pub fn copyRows(dst: Arr, src: Arr, n: usize) !void {
    const from = try rows(src, 0, n);
    defer api.free(from);
    const to = try rows(dst, 0, n);
    defer api.free(to);
    try api.copyInto(to, from);
}

pub fn of(xfm: *const trunk.Trunk) !*Model {
    return state.ofConst(xfm).model orelse error.Mistral5ModelMissing;
}

pub const max_batch = 64;
pub const max_group_rows: usize = max_batch;
pub const GroupSpec = struct { req: *Request, ids: []const u32 };

pub const Model = struct {
    allocator: Allocator,
    config: config.Config,
    storage: trunk.Weights,
    weights: schema.ModelWeights,
    stream: ?*stream_mod.StreamEngine = null,
    kv_offload: ?*offload.Runtime = null,
    s: api.Stream,
    mtp_enabled: bool,
    plain_keep_hidden: bool = true,
    own: Request,
    greedy_head: bool = true,
    sidecar_slots: [offload.max_slots_cap]SidecarBinding = @splat(.{}),
    restore_slots: [offload.max_slots_cap]RestoreBinding = @splat(.{}),

    const SidecarBinding = struct { cache_key: usize = 0, captured_pos: usize = 0, slot_gen: u32 = 0 };
    const RestoreBinding = struct { cache_key: usize = 0, request: ?*Request = null, entry_id: u64 = 0 };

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
        r.offload_rt = self.kv_offload orelse return;
        const entry = self.restoreBinding(key) orelse self.restoreBinding(0) orelse return;
        entry.* = .{ .cache_key = key, .request = r };
    }

    fn resolveOffloadDir(io: std.Io, buf: *[std.fs.max_path_bytes]u8) []const u8 {
        var override_buf: [std.fs.max_path_bytes]u8 = undefined;
        return @import("../disk_placement.zig").kvOffloadDir(@import("../runtime_state.zig").activeKvOffloadDir(io, &override_buf), buf);
    }

    threadlocal var fail_warmup_for_test = false;

    pub fn init(a: Allocator, cfg: *const @import("../model.zig").ModelConfig, w: *trunk.Weights, s: api.Stream) !*Model {
        var c = config.Config.of(cfg) orelse return error.Mistral5ConfigMissing;
        if (!cfg.stream_mtp_head) c.mtp = null;
        const streaming = load_mod.isStreamingActive(cfg);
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
        var bound = try schema.ModelWeights.initOpt(a, &c, w, cfg.has_vision, streaming);
        errdefer bound.deinit(a);
        const expert_stream: ?*stream_mod.StreamEngine = if (streaming) blk: {
            const dir = cfg.expert_source_dir orelse return error.MissingExpertSourceDir;
            const slots = if (cfg.expert_cache_slots > 0) cfg.expert_cache_slots else 2;
            break :blk try stream_mod.StreamEngine.init(a, std.Io.Threaded.global_single_threaded.io(), dir, &c, slots, cfg.expert_cache_bytes);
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
            }) catch |err| return @import("../disk_placement.zig").kvOffloadInitError(dir, err);
        } else null;
        errdefer if (kv_off) |rt| rt.destroy();
        if (api.streamIsGpu(s)) {
            const has_g17 = @import("sushi_device").current().has(.matrix_g17);
            _ = @import("../tensor/matmul.zig").matrixUnits();
            try @import("../sparse_select.zig").probeTopk(s);
            const has_f8_out = bound.output.mode == .fast8;
            const has_f8_trunk = hasFast8Trunk(&bound);
            if (has_f8_out or has_f8_trunk) {
                try warmFast8Pipelines(s, c.vocab_size, has_f8_out, has_f8_trunk, has_g17);
            }
            if (bound.output.mode == .fast6_g1 and (c.vocab_size == 131072 or c.vocab_size == 262144)) {
                try @import("../fast6_dense.zig").warmGreedyHead(s);
            }
            if (has_g17) {
                if (bound.output.mode == .fast6_g1) try warmFast6NaxPipelines(s, c.dim);
            } else {
                try warmNonNaxLatePipelines(s, &c, bound.output.mode == .fast6_g1, hasFast6G1LargeTrunk(&bound));
            }
            try warmMoeAndGdpPipelines(s, &c, &bound, has_g17, kv_off != null);
            if (kv_off) |rt| try rt.warmKernels(s);
        } else if (@import("builtin").is_test and fail_warmup_for_test) {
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
            .storage = storage,
            .weights = bound,
            .stream = expert_stream,
            .kv_offload = kv_off,
            .s = s,
            .greedy_head = if (std.c.getenv("SUSHI_M5_GREEDY_HEAD")) |v| @import("../io_util.zig").diagEnvValueOn(v) else true,
            .mtp_enabled = c.mtp != null,
            .own = .{
                .spec = state.Spec.fromConfig(&c),
                .dim = c.dim,
                .limit = c.max_pos,
                .mtp_enabled = c.mtp != null,
                .offload_rt = kv_off,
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
            _ = try r.attachOffload(rt);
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

    fn embedIndices(self: *Model, idx: Arr) !Arr {
        const e = self.weights.tok_embeddings;
        if (e.mode == .fast6_g1) return @import("../fast6_dense.zig").gatherDequantRows(self.s, idx, e.weight, e.scales);
        if (e.mode == .fast8) return @import("../fast8_dense.zig").gatherDequantRows(self.s, e.weight, e.scales, idx);
        return api.core_mod.handle(try api.ops_mod.take(api.core_mod.of(e.weight), api.core_mod.of(idx), 0));
    }

    pub fn lmHead(self: *Model, x: Arr) !Arr {
        const mlp = @import("mistral5_mlp.zig");
        const t = try mlp.rows(x, @intCast(self.config.dim));
        const o = self.weights.output;
        if (o.mode == .fast6_g1) return @import("../fast6_dense.zig").linearF32Out(self.s, x, o.weight, o.scales);
        if (o.mode == .fast8) return @import("../fast8_dense.zig").linearF32Out(self.s, x, o.weight, o.scales);
        const vocab: c_int = @intCast(self.config.vocab_size);
        if (mlp.rowsShapeAny(x, o.weight)) return headRows(x, o.weight, t);
        var cfg: api.KernelConfig = .{ .grid = .{ 32 * vocab, t, 1 }, .group = .{ 32, 1, 1 } };
        try cfg.addOutput(&.{ t, vocab }, .float32);
        try cfg.addTemplate("D", .{ .int = @intCast(self.config.dim) });
        try cfg.addTemplate("V", .{ .int = vocab });
        return api.launch1(try mlp.kernel(@import("metallib.zig").head), &.{ x, o.weight }, &cfg);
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

    fn joinHidden(self: *Model, groups: []const GroupSpec, keep_plain: bool) !Arr {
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
        for (groups) |g| {
            try self.ensureOffload(g.req);
            try g.req.reserve(g.req.cache.pos + g.ids.len);
        }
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
        if (r.verify != null) return error.Mistral5VerifyOpen;
        const keep = r.plain_keep_hidden;
        r.plain_keep_hidden = false;
        defer r.plain_keep_hidden = keep;
        const picked = try self.forwardChunk(r, &.{id}, null, .greedy_rows, 0, suppress);
        r.verify = .{ .mark_pos = r.cache.pos, .hidden = api.none, .n = 1 };
        return picked;
    }

    pub fn forwardVerifyGreedy(self: *Model, r: *Request, ids: []const u32, suppress: ?Arr) !Arr {
        return self.forwardChunk(r, ids, null, .greedy_rows, 0, suppress);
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

    pub fn forward(self: *Model, r: *Request, ids: []const u32, vision: ?media.VisionRows, mode: Mode) !Arr {
        return self.forwardChunk(r, ids, vision, mode, 0, null);
    }

    /// Whether this loaded model supports the fused greedy argmax LM head.
    /// `fast6_g1` (W6A16 `g1_dot`) matches `fast6_g1_sg8x8_w6a16__f32` for both 131072 and 262144 vocabs
    /// (verified bit-exact greedy SHA across Flash & Nano STQ `c=1/4/8`);
    /// `fast8` stays restricted to 262144 so 131072-vocab MXFP4 remains bit-exact on its W8A8 head.
    pub fn greedyHeadSupported(self: *const Model) bool {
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
        if (!self.greedyHeadSupported()) return false;
        return self.weights.output.mode == .fast8 or n == 1;
    }

    fn reserveForward(self: *Model, r: *Request, n: usize) !void {
        if (r.mtp_enabled != self.mtp_enabled) return error.Mistral5CacheLayoutMismatch;
        try self.ensureOffload(r);
        try r.reserve(r.cache.pos + n);
    }

    fn forwardChunk(self: *Model, r: *Request, ids: []const u32, vision: ?media.VisionRows, mode: Mode, rest: usize, suppress: ?Arr) !Arr {
        try self.reserveForward(r, ids.len);
        const text_emb = try self.embed(ids);
        defer api.free(text_emb);
        const emb = if (vision) |v| try media.scatter(self.allocator, text_emb, ids, v) else try api.retain(text_emb);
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
            if (r.offload_rt) |rt| if (r.offload_slot) |slot| rt.warmPrefillTail(slot, r.cache.pos, r.cache.pos -| 1);
        }
        const take = if (mode == .all or mode == .greedy_rows) n else 1;
        const selected = try rows(h, n - take, n);
        defer api.free(selected);
        if (mode == .hidden) return api.copyOwned(selected);
        const o = self.weights.output;
        if (mode == .greedy_rows and self.greedyHeadSupported() and take <= 8 and (o.mode == .fast8 or take == 1)) {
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
            try replay.commit(layer, accepted + 1, v.n);
        }
        r.cache.pos = pos;
        r.dropVerify();
        if (r.offload_rt) |rt| {
            if (r.offload_slot) |slot| try rt.truncateSlot(slot, pos, pos -| 1);
        }
        // Submit prime + GDP rollback asynchronously so the GPU does not wait until draft setup.
        if (api.streamIsGpu(self.s)) try api.asyncEval(&.{});
    }
};

fn primeRest(ctx: *const trunk.ForwardCtx) usize {
    // A captured prefix can become the end of a later prompt.
    return if (ctx.holds_point) 0 else ctx.prefill_rest;
}

/// Metal counts the pool's free buffers and the bill does not, so a forward wider than a verify block runs under the
/// headroom its width was priced against: free buffers go before a new one passes it. The next narrow forward lifts
/// the cap.
fn capForward(xfm: *trunk.Trunk, n: usize) !void {
    if (n <= verify_max and !xfm.cooler_budget.wide) return;
    const room = @import("../billing/policy.zig").headroomNow(&xfm.config, 0).bound();
    if (n > verify_max) return api.engine.budgetWide(&xfm.cooler_budget, room);
    return api.engine.liftWide(&xfm.cooler_budget, room);
}

pub fn forwardTrunk(xfm: *trunk.Trunk, ctx: *trunk.ForwardCtx, ids: Arr) !Arr {
    const m = try of(xfm);
    const r = m.request(ctx);
    const shape = api.getShape(ids);
    if (shape.len != 2 or shape[0] != 1 or shape[1] <= 0) return error.InvalidMistral5Input;
    const scope = api.enter(m.s);
    defer scope.end();
    if (ctx.cache.step == 0) r.reset();
    if (r.cache.pos != ctx.cache.step or r.verify != null) return error.Mistral5CachePositionMismatch;
    try m.ensureOffload(r);
    const flat = try api.astype(ids, .uint32);
    defer api.free(flat);
    const mode = headMode(ctx, m.greedyEnabled(), xfm.suppress_mask != null);
    try capForward(xfm, @intCast(shape[1]));
    if (ctx.cache.end_tokens > 0) try r.reserve(@min(r.limit, ctx.cache.end_tokens));
    const vision: ?media.VisionRows = if (ctx.vision_embeddings) |ve| .{ .rows = ve, .offset = ctx.vision_splice_offset } else null;
    const prev_pp = @import("../tensor.zig").engine.setPassPhase(.{
        .kind = if (shape[1] > 1) .prefill else .decode,
        .active_slots = 1,
        .total_rows = @intCast(@min(shape[1], std.math.maxInt(u16))),
    });
    defer _ = @import("../tensor.zig").engine.setPassPhase(prev_pp);
    // A lazy sample is already a vocabulary index. Keep the gather dependent
    // on its device buffer so the next forward need not wait for a host read.
    if (mode == .greedy and ctx.lazy_ids and shape[1] == 1 and vision == null) {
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
    const out = try m.forwardChunk(r, tokens, vision, mode, primeRest(ctx), xfm.suppress_mask);
    ctx.cache.step = r.cache.pos;
    if (vision != null) {
        ctx.vision_splice_offset += std.mem.count(u32, tokens, &.{vision_mod.image_id});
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

test "mistral5 a forward wider than a verify block runs under a pool cap, which the next narrow one lifts" {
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
    state.of(&xfm).model = &m;
    var cache = try trunk.KVCache.init(a, 0);
    defer cache.deinit();
    var moe_offset: usize = 0;
    var ctx: trunk.ForwardCtx = .{ .cache = &cache, .moe_seq_offset = &moe_offset, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    state.ctxOf(&ctx).request = &r;

    // An id past the vocabulary stops each forward before its first block.
    const bad: [64]u32 = @splat(m.config.vocab_size);
    for ([_]struct { n: c_int, wide: bool }{ .{ .n = 64, .wide = true }, .{ .n = 1, .wide = false } }) |c| {
        const ids = try api.newData(&bad, &.{ 1, c.n }, .uint32);
        defer api.free(ids);
        if (forwardTrunk(&xfm, &ctx, ids)) |out| {
            api.free(out);
            return error.TestUnexpectedResult;
        } else |_| {}
        try std.testing.expectEqual(c.wide, xfm.cooler_budget.wide);
        try std.testing.expectEqual(c.wide, xfm.cooler_budget.cap != null);
    }
}

test "mistral5 a request's rows are reserved when it binds, before its first chunk is priced" {
    try api.requireGpu();
    const scope = api.enter(api.stream());
    defer scope.end();
    const a = std.testing.allocator;
    var m: Model = undefined;
    m.s = api.stream();
    m.kv_offload = null;
    var r: Request = .{ .limit = 64, .spec = .{ .gdp_count = 0, .dsa_count = 0 } };
    defer r.deinit();
    var xfm: trunk.Trunk = undefined;
    xfm.arch = .mistral5;
    xfm.arch_state = .{};
    state.of(&xfm).model = &m;
    var cache = try trunk.KVCache.init(a, 0);
    defer cache.deinit();
    var moe_offset: usize = 0;
    var ctx: trunk.ForwardCtx = .{ .cache = &cache, .moe_seq_offset = &moe_offset, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    state.ctxOf(&ctx).request = &r;
    for ([_][2]usize{ .{ 0, 0 }, .{ 48, 48 }, .{ 100, 64 } }) |c| {
        try @import("../arch/prefix.zig").bindRows(&xfm, &ctx, c[0]);
        try std.testing.expectEqual(c[1], r.cache.capacity);
    }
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
            r.reset();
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
    var cp = try @import("mistral5_prefix.zig").captureRequest(std.testing.allocator, &r, r.cache.pos, api.stream());
    defer cp.deinit(std.testing.allocator);
    try std.testing.expectEqualSlices(u8, &tokens, (try api.data(u8, cp.layers[0].conv_state))[1..]);
    try std.testing.expectEqualSlices(u8, states[1..12], (try api.data(u8, cp.layers[0].ssm_state))[2..]);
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

test "mistral5 joined decode matches independent slots and resumes solo MTP" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const a = std.testing.allocator;
    var c = try config.Config.parseParamsJson(a, @import("mistral5_fixtures.zig").config);
    defer c.deinit(a);
    var layout = try config.parseHybridPattern(a, "M-*E");
    defer layout.deinit(a);
    c.n_blocks = 2;
    c.n_sublayers = 4;
    @memcpy(c.layers_buf[0..2], layout.layers);
    @memcpy(c.sublayer_buf[0..4], layout.sublayer_to_block);
    c.num_gdp_blocks = 1;
    c.num_dsa_blocks = 1;
    c.num_dense_blocks = 1;
    c.num_moe_blocks = 1;
    c.gdp.n_v_heads = 2;
    c.gdp.n_qk_heads = 2;
    c.n_heads = 2;
    c.dim = 128;
    c.hidden_dim = 256;
    c.vocab_size = 64;
    c.moe.num_experts = 4;
    c.moe.top_k = 2;
    c.moe.latent_dim = 128;
    c.moe.expert_hidden_dim = 128;
    c.fp8_trunk = false;

    const Reader = struct {
        o: @import("../tensor_ops.zig").Ops,
        rng: std.Random.DefaultPrng = .init(42),

        fn fast6(self: *@This(), n: c_int) !schema.DenseLin {
            return .{
                .mode = .fast6_g1,
                .weight = try self.get("", "", &.{ n, schema.fast6Words(128) }, .i32),
                .scales = try self.get("", "scales", &.{ 1, n }, .f32),
            };
        }

        pub fn conv(self: *@This(), p: []const u8, dims: [3]c_int, k: c_int) !Arr {
            return self.get(p, "conv", &.{ try schema.convRows(dims), k }, .bf16);
        }

        pub fn get(self: *@This(), _: []const u8, name: []const u8, shape: []const c_int, kind: schema.Kind) !Arr {
            const core = api.core_mod;
            const t = try core.freshHost(kind.dtype(), shape);
            const result = try self.o.own(core.handle(t));
            const buf = try core.hostBytes(t);
            switch (kind) {
                .bf16 => {
                    for (std.mem.bytesAsSlice(u16, buf)) |*v| {
                        const f: f32 = if (shape.len == 1) 1 else (self.rng.random().float(f32) - 0.5) / 8;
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
    var reader: Reader = .{ .o = .{ .s = api.stream() } };
    defer reader.o.deinit();
    const empty: Request = .{ .spec = state.Spec.fromConfig(&c), .dim = c.dim, .limit = 32, .mtp_enabled = true };
    var m: Model = .{ .allocator = a, .config = c, .storage = trunk.Weights.init(a), .weights = try schema.describe(a, &c, &reader, false), .s = api.stream(), .mtp_enabled = true, .own = empty };
    defer m.storage.deinit();
    defer m.weights.deinit(a);
    const lengths = [_]usize{ 1, 5, 11, 19 };
    const ids = [_]u32{ 3, 9, 12, 17 };
    var slots: [4]Request = @splat(empty);
    defer for (&slots) |*r| r.deinit();
    var reqs: [4]*Request = undefined;
    var mixed: [4]Request = @splat(empty);
    defer for (&mixed) |*item| item.deinit();
    var expected: [4][64]f32 = undefined;
    for (&slots, lengths, ids, 0..) |*r, n, id, i| {
        reqs[i] = r;
        const prompt: [19]u32 = @splat(id + 1);
        var serial = empty;
        defer serial.deinit();
        try r.reserve(32);
        api.free(try m.forward(r, prompt[0..n], null, .last));
        mixed[i].cache = try r.cache.clone();
        mixed[i].hidden = try api.retain(r.hidden);
        serial.cache = try r.cache.clone();
        serial.hidden = try api.retain(r.hidden);
        const logits = try m.forwardPlain(&serial, id);
        defer api.free(logits);
        @memcpy(&expected[i], try api.hostResult(f32, logits, null));
    }
    // A draft may have populated the first uncommitted KV and index rows.
    var stale = try mtp.draft(&m, reqs[3], ids[3], 1);
    defer stale.deinit();
    const joined = try m.forwardBatch(&reqs, &ids);
    defer api.free(joined);
    try std.testing.expectEqualSlices(c_int, &.{ 4, 64 }, api.getShape(joined));
    try std.testing.expectEqual(api.Dtype.float32, api.dtype(joined));
    const actual = try api.hostResult(f32, joined, null);
    for (reqs, lengths, expected, 0..) |r, n, ref, i| {
        try std.testing.expectEqual(n + 1, r.cache.pos);
        try std.testing.expect(r.hidden.ctx == null);
        try std.testing.expect(std.mem.min(f32, &ref) < std.mem.max(f32, &ref));
        for (ref, actual[i * 64 ..][0..64]) |want, got| try std.testing.expect(@abs(want - got) < 1e-3);
    }
    const r = reqs[3];
    const head = r.cache.dsa[r.spec.dsa_count];
    for ([_]Arr{ head.kv, head.index }) |layer| {
        const cleared = try rows(layer, 18, 19);
        defer api.free(cleared);
        try std.testing.expect(std.mem.allEqual(u8, try api.data(u8, cleared), 0));
    }
    api.free(try m.forwardPlain(r, 7));
    try std.testing.expect(r.hidden.ctx != null);
    var draft = try mtp.draft(&m, r, 8, 1);
    defer draft.deinit();
    try std.testing.expectEqual(2, draft.ids.len);
    try r.beginVerify(draft.ids);
    api.free(try m.forward(r, draft.ids, null, .all));
    try m.finishVerify(r, 0);
    try std.testing.expectEqual(22, r.cache.pos);
    try std.testing.expect(r.verify == null and r.hidden.ctx != null);

    // Compare the same projections used for prefill. Packed FAST6 switches from A16 to A8 above eight rows.
    {
        const widths = [_]usize{ 3, 1, 4, 2 };
        const accepted = [_]usize{ 1, 0, 0, 1 };
        const tokens = [_]u32{ 3, 4, 5, 9, 12, 13, 14, 15, 17, 18 };
        var groups: [4]GroupSpec = undefined;
        var refs: [10 * 64]f32 = undefined;
        var next_refs: [4][64]f32 = undefined;
        var off: usize = 0;
        for (&mixed, widths, accepted, &groups, &next_refs) |*item, n, keep, *group, *next_ref| {
            const seq = tokens[off..][0..n];
            group.* = .{ .req = item, .ids = seq };
            var serial = empty;
            defer serial.deinit();
            serial.cache = try item.cache.clone();
            serial.hidden = try api.retain(item.hidden);
            if (n > 1) {
                try serial.beginVerify(seq);
                try item.beginVerify(seq);
            }
            const ref = if (n > 1) try m.forward(&serial, seq, null, .all) else try m.forwardPlain(&serial, seq[0]);
            defer api.free(ref);
            @memcpy(refs[off * 64 ..][0 .. n * 64], try api.hostResult(f32, ref, null));
            if (n > 1) try m.finishVerify(&serial, keep);
            const after = try m.forwardPlain(&serial, 6);
            defer api.free(after);
            @memcpy(next_ref, try api.hostResult(f32, after, null));
            off += n;
        }
        const result = try m.forwardGroups(&groups);
        defer api.free(result);
        try std.testing.expectEqualSlices(c_int, &.{ 10, 64 }, api.getShape(result));
        for (refs, try api.hostResult(f32, result, null)) |want, got| try std.testing.expect(@abs(want - got) < 1e-3);
        for (&mixed, widths, accepted, lengths, next_refs) |*item, n, keep, pos, ref| {
            try std.testing.expectEqual(pos + n, item.cache.pos);
            if (n > 1) {
                try std.testing.expect(item.verify.?.recorded);
                try m.finishVerify(item, keep);
            }
            try std.testing.expect(item.hidden.ctx != null);
            try std.testing.expectEqual(pos + keep + 1, item.cache.pos);
            const after = try m.forwardPlain(item, 6);
            defer api.free(after);
            for (ref, try api.hostResult(f32, after, null)) |want, got| try std.testing.expect(@abs(want - got) < 1e-3);
        }
    }
    // Exercise the packed projections and the scheduler-to-sampler boundary at both widths.
    const g = @import("mistral5_gdp.zig").Geometry.init(c.gdp.n_v_heads);
    m.weights.blocks[0].attention.gdp.in_proj = try reader.fast6(@intCast(g.projected + g.gate_dim));
    m.weights.blocks[1].attention.dsa.qkv_proj = try reader.fast6(@intCast((c.n_heads + 2) * c.head_dim));
    const m5_sched = @import("mistral5_sched.zig");
    const sched_types = @import("../arch/sched_types.zig");
    const sampler = @import("../sampler.zig");
    var xfm = @import("../test_support.zig").testTrunk("mistral5");
    xfm.s = m.s;
    xfm.expert_stream = null;
    xfm.config = .{ .model_type = "mistral5" };
    config.Config.set(&xfm.config, c);
    state.of(&xfm).model = &m;
    m.mtp_enabled = false;
    var copies: [max_batch]Request = @splat(.{ .spec = empty.spec, .dim = c.dim, .limit = 32 });
    defer for (&copies) |*copy| copy.deinit();
    const SlotBox = struct {
        cache: trunk.KVCache = undefined,
        moe_seq_offset: usize = 0,
        request: ?sched_types.NativeRequest = null,
        ctx: trunk.ForwardCtx = undefined,
        legacy_gen: ?@import("../generate.zig").Generator = null,
        error_code: ?[]const u8 = null,
        cancelled: std.atomic.Value(bool) = .init(false),
        out_buf: std.ArrayList(u32) = .empty,
        allocator: Allocator = undefined,

        fn initView(self: *@This(), x: *trunk.Trunk, alloc: Allocator) sched_types.SlotView {
            self.allocator = alloc;
            self.cache = .{ .entries = &.{}, .step = 0, .allocator = alloc, .config = .dense };
            self.ctx = .{
                .cache = &self.cache,
                .moe_seq_offset = &self.moe_seq_offset,
                .ssm_entries = null,
                .capture_hidden = null,
                .vision_embeddings = null,
            };
            return .{
                .raw = @ptrCast(self),
                .model = .{ .config = &x.config, .trunk = x },
                .cache = &self.cache,
                .moe_seq_offset = &self.moe_seq_offset,
                .request = &self.request,
                .ctx = &self.ctx,
                .legacy_gen = &self.legacy_gen,
                .error_code = &self.error_code,
                .cancelled = &self.cancelled,
            };
        }
    };
    const boxes = try a.alloc(SlotBox, max_batch);
    defer a.free(boxes);
    const live = try a.alloc(sched_types.SlotView, max_batch);
    defer a.free(live);
    var batch: [max_batch]*sched_types.SlotView = undefined;
    var ctxs: [max_batch]*trunk.ForwardCtx = undefined;
    for (&copies, boxes, live, 0..) |*copy, *box, *slot, i| {
        if (i == 0) {
            try copy.reserve(4);
            api.free(try m.forwardPlain(copy, 4));
        } else copy.cache = try copies[0].cache.clone();
        box.* = .{};
        slot.* = box.initView(&xfm, a);
        box.cache.step = copy.cache.pos;
        state.ctxOf(&box.ctx).request = copy;
        batch[i] = slot;
        ctxs[i] = &box.ctx;
    }
    defer for (boxes) |*box| box.out_buf.deinit(a);
    const PublishCb = struct {
        fn publish(_: *anyopaque, slot_raw: *anyopaque, _: *@import("../generate.zig").Generator, tokens: []const u32) void {
            const box: *SlotBox = @ptrCast(@alignCast(slot_raw));
            box.out_buf.appendSlice(box.allocator, tokens) catch {};
        }
    };
    var dummy_sch: u8 = 0;
    const sch: sched_types.BatchCtx = .{
        .io = std.testing.io,
        .sch_raw = @ptrCast(&dummy_sch),
        .publish_spec_block_fn = PublishCb.publish,
    };
    var next: [max_batch]u32 = undefined;
    for (&next, 0..) |*id, i| id.* = @intCast(i + 1);
    var params: [max_batch]sampler.SamplingParams = @splat(.{ .temperature = 0 });
    var sampled: [max_batch]i32 = undefined;
    for ([_]usize{ 8, 16 }) |n| {
        var group = batch[0..n];
        const arm = m5_sched.batchArm(&xfm, ctxs[0..n]).?;
        const logits = try m5_sched.batchedForward(sch, a, &xfm, &group, next[0..n], ctxs[0..n], &.{}, arm, null);
        defer a.free(logits);
        defer for (logits) |row| api.free(row);
        try sampler.sampleRows(sampled[0..n], logits, params[0..n], m.s);
        for (logits, 0..) |row, i| {
            try std.testing.expectEqualSlices(c_int, &.{ 1, 1, 64 }, api.getShape(row));
            try std.testing.expectEqual(@as(usize, if (n == 16 and i < 8) 3 else 2), ctxs[i].cache.step);
            try std.testing.expectEqual(std.mem.indexOfMax(f32, try api.data(f32, row)), @as(usize, @intCast(sampled[i])));
        }
    }

    // Greedy, sampled and lookup proposals share a ten-row packed verify.
    m.mtp_enabled = true;
    xfm.config.vocab_size = c.vocab_size;
    const before = state.group_ticks_for_test;
    for (boxes[0..3], live[0..3], 0..) |*box, *slot, i| {
        box.cache.step = mixed[i].cache.pos;
        state.ctxOf(&box.ctx).request = &mixed[i];
        slot.max_tokens = 8;
        slot.is_decoding = true;
        box.legacy_gen = @import("../generate.zig").Generator.initForTest(&xfm, box.ctx, &.{}, std.testing.io);
        const gen = slot.decodeState().?;
        gen.next_token_id = next[i];
        gen.max_tokens = slot.max_tokens;
        gen.sampling = .{ .temperature = if (i == 1) 0.8 else 0, .draw_root = 123 };
        gen.drafter_on = true;
        gen.drafter_copy = false;
        gen.drafter_policy.range = .{ .min_rows = 2, .max_rows = 2 };
    }
    defer for (live[0..3]) |*slot| {
        slot.decodeState().?.generated_ids.deinit(a);
    };
    const Lines = struct {
        pub fn hasNewline(_: @This(), _: u32) bool {
            return false;
        }
    };
    var history: [43]u32 = undefined;
    for (history[0..25], 1..) |*token, i| token.* = @intCast(i);
    @memcpy(history[25..], history[0..18]);
    const lookup = live[2].decodeState().?;
    lookup.drafter_copy = true;
    lookup.drafter_policy.range = .{ .min_rows = 6, .max_rows = 6 };
    lookup.next_token_id = 19;
    next[2] = lookup.next_token_id;
    lookup.prompt_ids_owned = &history;
    lookup.mtp_lookup.idx = @import("../mtp_lookup.zig").Index.init(a);
    defer lookup.mtp_lookup.idx.?.deinit();
    try lookup.mtp_lookup.idx.?.extend(&history, Lines{});
    var active: []*sched_types.SlotView = batch[0..3];
    const result = try m5_sched.batchedForward(sch, a, &xfm, &active, next[0..3], ctxs[0..3], &.{}, m5_sched.batchArm(&xfm, ctxs[0..3]).?, null);
    defer a.free(result);
    defer for (result) |row| api.free(row);
    try std.testing.expectEqual(before + 1, state.group_ticks_for_test);
    try std.testing.expectEqual(0, active.len);
    try std.testing.expectEqual(0, result.len);
    try std.testing.expectEqual(5, lookup.drafter_stats.copy_drafted);
    try std.testing.expectEqual(0, lookup.drafter_stats.draft_ns);
    for (boxes[0..3], live[0..3], 0..) |*box, *slot, i| {
        const gen = slot.decodeState().?;
        try std.testing.expectEqual(1, gen.drafter_stats.rounds);
        try std.testing.expectEqual(next[i], box.out_buf.items[0]);
        try std.testing.expectEqual(mixed[i].cache.pos, slot.cache.step);
        try std.testing.expect(mixed[i].verify == null);
        if (i == 1) try std.testing.expectEqual(gen.completion_tokens, gen.sampling.draw);
    }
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

    // Verify greedyVerifyEligible gates (fast8 supports 1..8, fast6_g1 supports 1 only; respects argmax_only/logprobs/suppress).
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
    try std.testing.expect(!m.greedyVerifyEligible(&ctx, false, 2));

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
            try saved.commit(&ref, kept, t);
            try holds[i].commit(&batch[i], kept, t);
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
    try @import("../test_expect.zig").expectError(error.TensorShape, replay.commit(&cache, 0, 3));
    try std.testing.expectEqual(pre_h_key, core.storeKey(cache.hist));
    try std.testing.expectEqual(post_h_key, core.storeKey(replay.post_hist));

    // Full accept swaps both state and post_hist by handle without copying.
    try replay.commit(&cache, 3, 3);
    try std.testing.expectEqual(post_s_key, core.storeKey(cache.state));
    try std.testing.expectEqual(post_h_key, core.storeKey(cache.hist));
    try std.testing.expectEqual(pre_s_key, core.storeKey(replay.post));
    try std.testing.expectEqual(pre_h_key, core.storeKey(replay.post_hist));
    replay.deinit();
    try std.testing.expectEqualSlices(f32, &post_s, try api.data(f32, cache.state));
    try std.testing.expectEqualSlices(f32, &post_h, try api.data(f32, cache.hist));
}

test "mistral5 warmIndexScore launches score_mma with 256 threads (8 SIMD groups)" {
    const idx = @import("mistral5_index.zig");
    const mma = warm_index_rows[1];
    try std.testing.expectEqualStrings(idx.specs[3].name, mma[1].name);
    try std.testing.expectEqual(256, mma[2]);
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

test "mistral5 RaggedWarmKey deduplicates identical FC shapes and respects capacity" {
    var keys: [2]RaggedWarmKey = undefined;
    var count: usize = 0;
    const a: RaggedWarmKey = .{ .l = 1536, .max_h = 4096, .topk = 10, .clamp_bits = @bitCast(@as(f32, 16.0)) };
    const b: RaggedWarmKey = .{ .l = 1536, .max_h = 7168, .topk = 10, .clamp_bits = @bitCast(@as(f32, 16.0)) };
    const c: RaggedWarmKey = .{ .l = 1536, .max_h = 4000, .topk = 10, .clamp_bits = @bitCast(@as(f32, 16.0)) };
    try std.testing.expect(addUniqueRaggedWarmKey(&keys, &count, a));
    try std.testing.expect(!addUniqueRaggedWarmKey(&keys, &count, a));
    try std.testing.expect(addUniqueRaggedWarmKey(&keys, &count, b));
    try std.testing.expect(!addUniqueRaggedWarmKey(&keys, &count, b));
    try std.testing.expect(!addUniqueRaggedWarmKey(&keys, &count, c));
    try std.testing.expectEqual(@as(usize, 2), count);
    try std.testing.expectEqual(@as(c_int, 4096), keys[0].max_h);
    try std.testing.expectEqual(@as(c_int, 7168), keys[1].max_h);

    var full_keys: [config.max_blocks + 1]RaggedWarmKey = undefined;
    var full_count: usize = 0;
    for (0..config.max_blocks + 1) |i| {
        const k: RaggedWarmKey = .{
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
    const y_bf = try fast6.linear(s, x, dw, dsc);
    defer api.free(y_bf);
    try api.evalAll(&.{ y_f32, y_bf });
    try std.testing.expectEqual(before, api.engine.pipelinesMade().count);
}
