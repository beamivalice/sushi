//! Shortcut router and two-matrix expert bank. Projection weights use [out,in],
//! packed weights [expert,out,in/2], scales [expert,out,in/32].
const std = @import("std");
const api = @import("../tensor/api.zig");
const A = api.Arr;
const mlp = @import("mistral5_mlp.zig");
const mxfp4_nax = @import("mistral5_mxfp4_nax.zig");
const input = mlp.input;
const output = mlp.output;

pub const max_experts: c_int = 512;
pub const max_top_k: u32 = 16;
pub const max_latent_dim: c_int = 2048;

pub const RouteOpts = struct {
    /// true for Nano (`keys = sigmoid(logits) + bias`), false for Flash (`keys = logits + bias`).
    bias_on_score: bool = true,
    routed_scale: f32 = 3.16,
    top_k: u32 = 10,
    clamp_scale: f32 = 16.0,
};

pub const router_source =
    \\uint lane=thread_position_in_threadgroup.x;
    \\size_t t=size_t(threadgroup_position_in_grid.y);
    \\uint n_exp=uint(NUM_EXPERTS), topk=uint(TOPK);
    \\float scores[16],keys[16];
    \\for(uint i=0;i<16;i++) {
    \\    uint e=32*i+lane;
    \\    if(e<n_exp) {
    \\        float logit=logits[t*size_t(n_exp)+e];
    \\        scores[i]=1.0f/(1.0f+precise::exp(-logit));
    \\        float key=(BIAS_ON_LOGITS ? logit : scores[i])+bias[e];
    \\        keys[i]=isnan(key)?INFINITY:key;
    \\    } else {
    \\        scores[i]=0.0f;
    \\        keys[i]=-INFINITY;
    \\    }
    \\}
    \\uint used=0;
    \\float selected[16], sum=0;
    \\for(uint k=0;k<topk;k++) {
    \\    float best=-INFINITY;
    \\    uint id=n_exp;
    \\    for(uint i=0;i<16;i++) {
    \\        uint e=i*32+lane;
    \\        if(e<n_exp && !(used & (1u<<i)) && (id==n_exp || keys[i]>best)) { best=keys[i]; id=e; }
    \\    }
    \\    float peak=simd_max(best);
    \\    uint winner=simd_min(best==peak?id:n_exp);
    \\    float score=simd_broadcast(scores[winner/32],ushort(winner%32));
    \\    if(winner%32==lane) used|=1u<<(winner/32);
    \\    if(lane==0) ids[t*size_t(topk)+k]=winner;
    \\    selected[k]=score;
    \\    sum+=score;
    \\}
    \\float rscale=as_type<float>(ROUTED_SCALE);
    \\if(lane<topk) weights[t*size_t(topk)+lane]=selected[lane]/sum*rscale;
;

// One SIMD group owns an output column. Equal experts in a sorted prefill
// tile reuse each unpacked pair; scatter restores token/rank before reduction.
pub const expert_source =
    \\uint lane=thread_position_in_threadgroup.x;
    \\uint col=threadgroup_position_in_grid.x, tile=threadgroup_position_in_grid.y;
    \\size_t K=size_t(x_shape[1]), N=size_t(w_shape[1]);
    \\uint topk=uint(TOPK);
    \\uint routes=uint(ids_shape[0])*topk;
    \\uint first=tile*(PREFILL?4u:1u), end=min(routes,first+(PREFILL?4u:1u));
    \\const float lut[8]={0,0.5f,1,1.5f,2,3,4,6};
    \\const float sc=as_type<float>(CLAMP);
    \\while(first<end) {
    \\    uint r=PREFILL?order[first]:first, e=ids[r];
    \\    uint count=1, rank[4]={r,0,0,0};
    \\    while(first+count<end && ids[order[first+count]]==e) {
    \\        rank[count]=order[first+count];
    \\        count++;
    \\    }
    \\    size_t row=size_t(e)*N+col;
    \\    float acc[4]={};
    \\    for(uint k=2*lane;k<uint(K);k+=64) {
    \\        uint pair=w[row*(K/2)+k/2];
    \\        uint exp8=scales[row*(K/32)+k/32];
    \\        float scale=exp8==0 ? as_type<float>(0x00400000u) : as_type<float>(exp8<<23);
    \\        float lo=lut[pair&7]*((pair&8)?-scale:scale);
    \\        float hi=lut[(pair>>4)&7]*((pair&128)?-scale:scale);
    \\        for(uint j=0;j<count;j++) {
    \\            size_t base=size_t(UP?rank[j]/topk:rank[j])*K+k;
    \\            acc[j]+=lo*float(x[base]);
    \\            acc[j]+=hi*float(x[base+1]);
    \\        }
    \\    }
    \\    for(uint j=0;j<count;j++) {
    \\        float y=simd_sum(acc[j]);
    \\        if(lane==0) {
    \\            if(UP) {
    \\                float c=float(bfloat16_t(sc*precise::tanh(float(bfloat16_t(y))/sc)));
    \\                y=c<0 ? 0 : float(bfloat16_t(c*c));
    \\            }
    \\            out[size_t(rank[j])*N+col]=y;
    \\        }
    \\    }
    \\    first+=count;
    \\}
;
// 256 threads per token, up to 8 columns/thread (D <= 2048, covering Nano 768 and Flash 1536).
// When TOPK == 0, `values` is already weighted/mixed [tokens, D] (e.g. from MXFP4 NAX prefill).
pub const mix_source =
    \\uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
    \\size_t t=size_t(threadgroup_position_in_grid.y);
    \\size_t d=size_t(D), topk=size_t(TOPK);
    \\threadgroup float partial[8];
    \\float v[8], ss=0;
    \\for(uint i=0;i<8;i++) {
    \\    uint c=tid+i*256;
    \\    if(c>=uint(D)) break;
    \\    float sum=0;
    \\    if(TOPK==0) {
    \\        sum=values[t*d+c];
    \\    } else {
    \\        for(uint k=0;k<uint(TOPK);k++) sum+=weights[t*topk+k]*values[(t*topk+k)*d+c];
    \\    }
    \\    v[i]=float(bfloat16_t(sum));
    \\    ss+=v[i]*v[i];
    \\}
    \\ss=simd_sum(ss);
    \\if(lane==0) partial[sg]=ss;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float total=simd_sum(lane<8 ? partial[lane] : 0.f);
    \\float inv=precise::rsqrt(total/float(D)+eps[0]);
    \\for(uint i=0;i<8;i++) {
    \\    uint c=tid+i*256;
    \\    if(c>=uint(D)) break;
    \\    out[t*d+c]=bfloat16_t(float(bfloat16_t(v[i]*inv))*float(norm[c]));
    \\}
;
pub const specs: []const mlp.custom.KernelSpec = &.{
    .{ .name = "sushi_m5_router", .source = router_source, .inputs = &.{ input("logits", .float32), input("bias", .float32) }, .outputs = &.{ output("ids", .uint32), output("weights", .float32) }, .params = &.{
        .{ .name = "NUM_EXPERTS", .kind = .fc_int },
        .{ .name = "TOPK", .kind = .fc_int },
        .{ .name = "ROUTED_SCALE", .kind = .fc_int },
        .{ .name = "BIAS_ON_LOGITS", .kind = .fc_bool },
    } },
    .{ .name = "sushi_m5_expert", .source = expert_source, .inputs = &.{ input("x", .float32), input("w", .uint8), input("scales", .uint8), input("ids", .uint32), input("order", .uint32) }, .outputs = &.{output("out", .float32)}, .params = &.{
        .{ .name = "TOPK", .kind = .fc_int },
        .{ .name = "CLAMP", .kind = .fc_int, .default_int = @bitCast(@as(f32, 16.0)) },
        .{ .name = "UP", .kind = .fc_bool },
        .{ .name = "PREFILL", .kind = .fc_bool },
    } },
    .{ .name = "sushi_m5_mix_norm", .source = mix_source, .inputs = &.{ input("values", .float32), input("weights", .float32), input("norm", .bfloat16), input("eps", .float32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{
        .{ .name = "D", .kind = .fc_int },
        .{ .name = "TOPK", .kind = .fc_int },
    } },
};

pub const Bank = struct { w1: A, w1_scale: A, w2: A, w2_scale: A };
pub const Weights = struct {
    gate: A,
    router_biases: A,
    down: A,
    bank: Bank,
    norm: A,
    up: A,
    shared: mlp.Weights,
};
pub const Result = struct { routed: A, shared: A };

pub fn router(logits: A, bias: A, opts: RouteOpts) ![2]A {
    const dims = api.getShape(logits);
    if (dims.len != 2 or dims[0] <= 0 or dims[1] <= 0 or dims[1] > max_experts or api.dtype(logits) != .float32) return error.TensorShape;
    const n_exp = dims[1];
    if (opts.top_k == 0 or opts.top_k > max_top_k or opts.top_k > @as(u32, @intCast(n_exp)) or !(opts.routed_scale > 0) or !std.math.isFinite(opts.routed_scale))
        return error.TensorShape;
    try mlp.check(bias, .float32, &.{n_exp});
    const topk: c_int = @intCast(opts.top_k);
    var cfg: api.KernelConfig = .{ .grid = .{ 32, dims[0], 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(&.{ dims[0], topk }, .uint32);
    try cfg.addOutput(&.{ dims[0], topk }, .float32);
    try cfg.addTemplate("NUM_EXPERTS", .{ .int = n_exp });
    try cfg.addTemplate("TOPK", .{ .int = topk });
    try cfg.addTemplate("ROUTED_SCALE", .{ .int = @bitCast(opts.routed_scale) });
    try cfg.addTemplate("BIAS_ON_LOGITS", .{ .boolean = !opts.bias_on_score });
    return api.launch2(try mlp.kernel(specs[0]), &.{ logits, bias }, &cfg);
}

fn project(x: A, w: A, scales: A, ids: A, order: A, n_exp: c_int, topk: c_int, clamp_scale: f32, up: bool) !A {
    const t = api.getShape(ids)[0];
    const x_dims = api.getShape(x);
    const w_dims = api.getShape(w);
    if (x_dims.len != 2 or w_dims.len != 3 or w_dims[0] != n_exp) return error.TensorShape;
    const k = x_dims[1];
    const n = w_dims[1];
    if (k <= 0 or n <= 0 or @rem(k, 32) != 0) return error.TensorShape;
    try mlp.check(w, .uint8, &.{ n_exp, n, @divExact(k, 2) });
    try mlp.check(scales, .uint8, &.{ n_exp, n, @divExact(k, 32) });
    const tiles = if (t == 1) topk else @divTrunc(t * topk + 3, 4);
    var cfg: api.KernelConfig = .{ .grid = .{ n * 32, tiles, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addTemplate("TOPK", .{ .int = topk });
    try cfg.addTemplate("CLAMP", .{ .int = @bitCast(clamp_scale) });
    try cfg.addTemplate("UP", .{ .boolean = up });
    try cfg.addTemplate("PREFILL", .{ .boolean = t > 1 });
    try cfg.addOutput(&.{ t * topk, n }, .float32);
    return api.launch1(try mlp.kernel(specs[1]), &.{ x, w, scales, ids, order }, &cfg);
}

pub fn routedLatent(latent: A, logits: A, bias: A, bank: Bank, norm: A, eps: f32, opts: RouteOpts) !A {
    const l_dims = api.getShape(latent);
    if (l_dims.len != 2 or l_dims[0] <= 0 or l_dims[1] <= 0 or l_dims[1] > max_latent_dim or @rem(l_dims[1], 32) != 0 or api.dtype(latent) != .bfloat16)
        return error.TensorShape;
    if (!(eps > 0) or !(opts.clamp_scale > 0) or !std.math.isFinite(opts.clamp_scale)) return error.TensorShape;
    const t = l_dims[0];
    const latent_dim = l_dims[1];
    const log_dims = api.getShape(logits);
    if (log_dims.len != 2 or log_dims[0] != t or log_dims[1] <= 0 or log_dims[1] > max_experts or api.dtype(logits) != .float32) return error.TensorShape;
    const n_exp = log_dims[1];
    try mlp.check(norm, .bfloat16, &.{latent_dim});
    const routes = try router(logits, bias, opts);
    defer api.free(routes[0]);
    defer api.free(routes[1]);
    const ids = routes[0];
    const topk: c_int = @intCast(opts.top_k);
    const w1_dims = api.getShape(bank.w1);
    const use_nax = mxfp4_nax.isAvailable(@intCast(t)) and
        @rem(latent_dim, 64) == 0 and
        w1_dims.len == 3 and w1_dims[1] > 0 and @rem(w1_dims[1], 64) == 0;
    const values = if (use_nax)
        try mxfp4_nax.forwardRoutedNax(latent, ids, routes[1], bank.w1, bank.w1_scale, bank.w2, bank.w2_scale, opts.clamp_scale)
    else blk: {
        const order = if (t == 1) ids else ord: {
            const flat = try api.reshape(ids, &.{t * topk});
            defer api.free(flat);
            break :ord try api.argsortAxis(flat, 0);
        };
        defer if (t > 1) api.free(order);
        const x = try api.astype(latent, .float32);
        defer api.free(x);
        const hidden = try project(x, bank.w1, bank.w1_scale, ids, order, n_exp, topk, opts.clamp_scale, true);
        defer api.free(hidden);
        break :blk try project(hidden, bank.w2, bank.w2_scale, ids, order, n_exp, topk, opts.clamp_scale, false);
    };
    defer api.free(values);
    if (api.getShape(values)[1] != latent_dim) return error.TensorShape;
    const epsilon = try api.newData(&eps, &.{1}, .float32);
    defer api.free(epsilon);
    var cfg: api.KernelConfig = .{ .grid = .{ 256, t, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{ t, latent_dim }, .bfloat16);
    try cfg.addTemplate("D", .{ .int = latent_dim });
    try cfg.addTemplate("TOPK", .{ .int = if (use_nax) 0 else topk });
    return api.launch1(try mlp.kernel(specs[2]), &.{ values, routes[1], norm, epsilon }, &cfg);
}

pub fn gateLogits(shortcut: A, gate: A) !A {
    const x = try api.astype(shortcut, .float32);
    defer api.free(x);
    const g = try api.astype(gate, .float32);
    defer api.free(g);
    return mlp.linear(x, g);
}

pub fn forward(shortcut: A, ffn: A, w: Weights, eps: f32, opts: RouteOpts) !Result {
    const s_dims = api.getShape(shortcut);
    if (s_dims.len != 2 or s_dims[0] <= 0 or s_dims[1] <= 0 or api.dtype(shortcut) != .bfloat16) return error.TensorShape;
    try mlp.check(ffn, .bfloat16, s_dims);
    const logits = try gateLogits(shortcut, w.gate);
    defer api.free(logits);
    const latent = try mlp.linear(shortcut, w.down);
    defer api.free(latent);
    const y = try routedLatent(latent, logits, w.router_biases, w.bank, w.norm, eps, opts);
    defer api.free(y);
    const routed = try mlp.linear(y, w.up);
    errdefer api.free(routed);
    return .{ .routed = routed, .shared = try mlp.forward(ffn, w.shared) };
}

pub const Routes = struct { ids: [10]u32, weights: [10]f32 };
pub fn routeRef(logits: *const [512]f32, bias: *const [512]f32) Routes {
    return routeRefOpts(logits, bias, .{});
}

pub fn routeRefOpts(logits: *const [512]f32, bias: *const [512]f32, opts: RouteOpts) Routes {
    var scores: [512]f32 = undefined;
    var keys: [512]f32 = undefined;
    for (logits, bias, 0..) |x, b, i| {
        scores[i] = 1 / (1 + @exp(-x));
        const key = (if (opts.bias_on_score) scores[i] else x) + b;
        keys[i] = if (std.math.isNan(key)) std.math.inf(f32) else key;
    }
    var used: [512]bool = @splat(false);
    var r: Routes = undefined;
    var sum: f32 = 0;
    for (&r.ids, &r.weights) |*id, *w| {
        var best: usize = 512;
        for (0..512) |i| if (!used[i] and (best == 512 or keys[i] > keys[best])) {
            best = i;
        };
        id.* = @intCast(best);
        used[best] = true;
        w.* = scores[best];
        sum += w.*;
    }
    for (&r.weights) |*v| v.* = v.* / sum * opts.routed_scale;
    return r;
}

pub fn dotRef(x: []const f32, w: []const u8, scales: []const u8) f32 {
    const lut = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    std.debug.assert(x.len == w.len * 2 and x.len == scales.len * 32);
    var acc: f32 = 0;
    for (x, 0..) |v, i| {
        const nibble = w[i / 2] >> @as(u3, @intCast((i % 2) * 4));
        const code = scales[i / 32];
        const scale: f32 = if (code == 0) 0x1p-127 else @bitCast(@as(u32, code) << 23);
        acc += mlp.bf(v) * lut[nibble & 7] * (if (nibble & 8 != 0) -scale else scale);
    }
    return acc;
}

pub const RefBank = struct { w1: []const u8, s1: []const u8, w2: []const u8, s2: []const u8 };
fn rowRef(x: []const f32, w: []const u8, s: []const u8, row: usize) f32 {
    const bytes = x.len / 2;
    const blocks = x.len / 32;
    return dotRef(x, w[row * bytes ..][0..bytes], s[row * blocks ..][0..blocks]);
}

/// One token, with caller-provided scratch so small synthetic banks can be tested.
pub fn routedRef(x: []const f32, bank: RefBank, r: Routes, norm: []const f32, eps: f32, hidden: []f32, out: []f32) void {
    @memset(out, 0);
    for (r.ids, r.weights) |id, weight| {
        for (hidden, 0..) |*h, j| h.* = mlp.activationRef(rowRef(x, bank.w1, bank.s1, id * hidden.len + j), true);
        for (out, 0..) |*y, j| y.* += weight * rowRef(hidden, bank.w2, bank.s2, id * out.len + j);
    }
    var ss: f32 = 0;
    for (out) |*y| {
        y.* = mlp.bf(y.*);
        ss += y.* * y.*;
    }
    const inv = 1 / @sqrt(ss / @as(f32, @floatFromInt(out.len)) + eps);
    for (out, norm) |*y, g| y.* = mlp.bf(mlp.bf(y.* * inv) * mlp.bf(g));
}

pub const RefWeights = struct {
    expert_width: usize = 4096,
    route_opts: RouteOpts = .{},
    gate: []const f32,
    bias: *const [512]f32,
    down: []const f32,
    up: []const f32,
    norm: []const f32,
    bank: RefBank,
    shared_w1: []const f32,
    shared_w2: []const f32,
};

/// Single-token reference for the shortcut, with independent shared input.
pub fn forwardRef(shortcut: []const f32, ffn: []const f32, w: RefWeights, eps: f32, routed: []f32, shared: []f32) void {
    var logits: [512]f32 = @splat(0);
    for (&logits, 0..) |*logit, e| {
        const row = w.gate[e * shortcut.len ..][0..shortcut.len];
        for (shortcut, row) |x, g| logit.* += mlp.bf(x) * g;
    }
    var latent: [max_latent_dim]f32 = undefined;
    var mixed: [max_latent_dim]f32 = undefined;
    var hidden: [8192]f32 = undefined;
    const d = w.norm.len;
    const n = w.expert_width;
    mlp.linearRef(shortcut, w.down, latent[0..d]);
    routedRef(latent[0..d], w.bank, routeRefOpts(&logits, w.bias, w.route_opts), w.norm, eps, hidden[0..n], mixed[0..d]);
    mlp.linearRef(mixed[0..d], w.up, routed);
    mlp.denseRef(ffn, w.shared_w1, w.shared_w2, hidden[0..@divExact(w.shared_w1.len, ffn.len)], shared);
}

test "mistral5 score bias and logit bias select cleanly while weighting by raw sigmoid" {
    var logits: [512]f32 = @splat(0);
    var bias: [512]f32 = @splat(0);
    logits[511] = -@log(@as(f32, 3));
    bias[511] = 0.3;
    const r = routeRef(&logits, &bias);
    try std.testing.expectEqual(511, r.ids[0]);
    try std.testing.expectEqual(8, r.ids[9]);
    try std.testing.expectApproxEqAbs(@as(f32, 3.16 / 19.0), r.weights[0], 1e-6);

    // Flash logit-space routing: logits[511] = -ln(3) ≈ -1.0986, so +0.3 bias does NOT beat 0.0,
    // while +1.5 bias DOES beat 0.0; weight still uses raw sigmoid(logits[511]) = 0.25!
    const r_logit_miss = routeRefOpts(&logits, &bias, .{ .bias_on_score = false });
    try std.testing.expectEqual(0, r_logit_miss.ids[0]);
    try std.testing.expectEqual(9, r_logit_miss.ids[9]);
    bias[511] = 1.5;
    const r_logit_hit = routeRefOpts(&logits, &bias, .{ .bias_on_score = false });
    try std.testing.expectEqual(511, r_logit_hit.ids[0]);
    try std.testing.expectEqual(8, r_logit_hit.ids[9]);
    try std.testing.expectApproxEqAbs(@as(f32, 3.16 / 19.0), r_logit_hit.weights[0], 1e-6);
}
test "mistral5 routed BF16 barrier and MXFP4 pair order across blocks" {
    try std.testing.expectEqual(@as(f32, 1), mlp.activationRef(1, true));
    var w: [32]u8 = @splat(0);
    w[0] = 0xf1;
    w[16] = 0x42;
    var x: [64]f32 = @splat(1);
    x[0] = 2;
    try std.testing.expectEqual(@as(f32, 1), dotRef(&x, &w, &.{ 127, 128 }));
}
test "mistral5 two matrix routing normalizes after weighted sum" {
    const x: [32]f32 = @splat(1);
    const w1: [32 * 16]u8 = @splat(0x11);
    var w2: [32 * 16]u8 = @splat(0);
    w2[0] = 0x02;
    const scales: [32]u8 = @splat(127);
    const bank = RefBank{ .w1 = &w1, .s1 = &scales, .w2 = &w2, .s2 = &scales };
    var tmp: [32]f32 = undefined;
    var out: [32]f32 = undefined;
    const routes = Routes{ .ids = @splat(0), .weights = @splat(0.316) };
    routedRef(&x, bank, routes, &x, 1e-5, &tmp, &out);
    try std.testing.expectEqual(@as(f32, 5.65625), out[0]);
    try std.testing.expectEqual(@as(f32, 0), out[1]);
}

test "mistral5 router excludes already picked lanes even with negative infinite keys" {
    const logits: [512]f32 = @splat(0);
    const biases: [512]f32 = @splat(-std.math.inf(f32));
    const r = routeRef(&logits, &biases);
    try std.testing.expectEqual(9, r.ids[9]);
}

test "mistral5 shortcut and shared paths consume distinct inputs" {
    const down: [32]f32 = @splat(1);
    const up: [32]f32 = @splat(1);
    const gate: [512]f32 = @splat(0);
    const w1: [10 * 32 * 16]u8 = @splat(0x11);
    var w2: [10 * 32 * 16]u8 = @splat(0);
    for (0..10) |i| w2[i * 32 * 16] = 0x02;
    const scales: [10 * 32]u8 = @splat(127);
    var routed: [1]f32 = undefined;
    var shared: [1]f32 = undefined;
    forwardRef(&.{1}, &.{-1}, .{
        .expert_width = 32,
        .down = &down,
        .up = &up,
        .gate = &gate,
        .bias = &gate,
        .norm = &down,
        .bank = .{ .w1 = &w1, .s1 = &scales, .w2 = &w2, .s2 = &scales },
        .shared_w1 = &.{-1},
        .shared_w2 = &.{2},
    }, 1e-5, &routed, &shared);
    try std.testing.expectEqual(@as(f32, 5.65625), routed[0]);
    try std.testing.expectEqual(@as(f32, 1.9921875), shared[0]);
}
