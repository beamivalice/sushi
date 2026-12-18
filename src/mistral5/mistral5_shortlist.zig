//! Draft-only H128 shortlist. Each strided bucket contributes one FAST8 rerank candidate.
//! For Gaussian weights, 1.23 times mean absolute weight is about 0.98 standard deviations.
const std = @import("std");
const mlp = @import("mistral5_mlp.zig");
const api = @import("../tensor/api.zig");
const A = api.Arr;
const input = mlp.input;
const output = mlp.output;
pub const specs = [_]mlp.custom.KernelSpec{
    .{
        .name = "sushi_m5_build_coarse2",
        .inputs = &.{ input("w", .int8), input("sc", .float16) },
        .outputs = &.{ output("codes", .uint32), output("scales", .float16) },
        .params = &.{},
        .source =
        \\const uint v=threadgroup_position_in_grid.x, l=thread_index_in_simdgroup;
        \\const uint d=w_shape[1], n=w_shape[0];
        \\const device char4* row=(const device char4*)(w+v*d);
        \\float sum=0;
        \\for(uint j=l;j<d/4;j+=32)
        \\    sum+=dot(abs(float4(row[j])),float4(float(sc[(j/32)*n+v])));
        \\const float scale=simd_sum(sum)*(1.23f/float(d));
        \\if(l==0) scales[v]=half(scale);
        \\for(uint j=l;j<d/16;j+=32){
        \\    const float g=float(sc[(j/8)*n+v]);
        \\    uint word=0;
        \\    #pragma unroll
        \\    for(uint k=0;k<4;k++){
        \\        float4 z=float4(row[4*j+k])*g;
        \\        uint4 q=select(uint4(0),uint4(1),z>=-scale)+select(uint4(0),uint4(1),z>=0.f)+select(uint4(0),uint4(1),z>=scale);
        \\        word|=(q.x|(q.y<<2)|(q.z<<4)|(q.w<<6))<<(8*k);
        \\    }
        \\    codes[v*(d/16)+j]=word;
        \\}
        ,
    },
    .{
        .name = "sushi_m5_coarse2_topk",
        .inputs = &.{ input("x", .bfloat16), input("codes", .uint32), input("scales", .float16) },
        .outputs = &.{output("ids", .uint32)},
        .params = &.{},
        .source =
        \\const uint b=threadgroup_position_in_grid.x, l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
        \\const uint width=codes_shape[1], stride=threadgroups_per_grid.x;
        \\threadgroup uint4 x_s[768];
        \\const device uint4* x4=(const device uint4*)x;
        \\const bool cached=width<=384;
        \\if(cached){
        \\    for(uint i=sg*32+l;i<2*width;i+=128) x_s[i]=x4[i];
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\}
        \\// Reuse the last 16 BF16 slots for reduction. Only a full cache reads them.
        \\threadgroup uint* peaks=(threadgroup uint*)(x_s+766);
        \\threadgroup uint* winners=(threadgroup uint*)(x_s+767);
        \\float best=-INFINITY;
        \\uint id=0xffffffffu;
        \\for(uint v=b+sg*stride;v<uint(codes_shape[0]);v+=4*stride){
        \\    float acc=0.f;
        \\    for(uint j=l;j<width;j+=32){
        \\        uint bits;
        \\        if((width&3u)==0){
        \\            // Route each word back to its original lane to preserve the FP32 reduction.
        \\            const uint base=j-l;
        \\            uint4 words=0;
        \\            if(l<8 && base+4*l<width)
        \\                words=((const device uint4*)(codes+v*width+base))[l];
        \\            words=simd_shuffle(words,ushort(l>>2));
        \\            bits=words[l&3];
        \\        }else bits=codes[v*width+j];
        \\        const uint4 lo=cached?x_s[2*j]:x4[2*j];
        \\        const uint4 hi=cached?x_s[2*j+1]:x4[2*j+1];
        \\        const bfloat4 a[4]={as_type<bfloat4>(lo.xy),as_type<bfloat4>(lo.zw),
        \\                            as_type<bfloat4>(hi.xy),as_type<bfloat4>(hi.zw)};
        \\        #pragma unroll
        \\        for(uint k=0;k<4;k++){
        \\            float4 q=float4((uint4(bits)>>uint4(0,2,4,6))&3u)-1.5f;
        \\            acc+=dot(float4(a[k]),q);
        \\            bits>>=8;
        \\        }
        \\    }
        \\    float score=simd_sum(acc)*float(scales[v]);
        \\    if(score>best){best=score;id=v;}
        \\}
        \\if(width==384) threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(l==0){peaks[sg]=as_type<uint>(best); winners[sg]=id;}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(sg==0){
        \\    float val=as_type<float>(peaks[l&3]);
        \\    float peak=simd_max(val);
        \\    uint win=simd_min(val==peak?winners[l&3]:0xffffffffu);
        \\    if(l==0) ids[b]=win==0xffffffffu?b:win;
        \\}
        ,
    },
    .{
        .name = "sushi_m5_fast8_rerank",
        .inputs = &.{ input("x", .bfloat16), input("w", .int8), input("sc", .float16), input("ids", .uint32) },
        .outputs = &.{output("scores", .float32)},
        .params = &.{},
        .source =
        \\const uint i=threadgroup_position_in_grid.x*4+simdgroup_index_in_threadgroup;
        \\const uint l=thread_index_in_simdgroup, v=ids[i], d=w_shape[1];
        \\float acc=0.f;
        \\for(uint j=l*16;j<d;j+=512){
        \\    const device char4* p=(const device char4*)(w+v*d+j);
        \\    const device bfloat4* a=(const device bfloat4*)(x+j);
        \\    float z=0.f;
        \\    #pragma unroll
        \\    for(uint k=0;k<4;k++) z+=dot(float4(a[k]),float4(p[k]));
        \\    acc=fma(z,float(sc[(j/128)*uint(w_shape[0])+v]),acc);
        \\}
        \\float score=simd_sum(acc);
        \\if(l==0) scores[i]=score;
        ,
    },
    .{
        .name = "sushi_m5_draft_pick",
        .inputs = &.{ input("scores", .float32), input("ids", .uint32) },
        .outputs = &.{ output("token", .uint32), output("confidence", .float32) },
        .params = &.{.{ .name = "MAPPED", .kind = .fc_bool }},
        .source =
        \\const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup, t=sg*32+l;
        \\const uint n=scores_shape[0];
        \\threadgroup float partial[8];
        \\threadgroup uint winners[8];
        \\float best=-INFINITY;
        \\uint id=0xffffffffu;
        \\for(uint i=t;i<n;i+=256){
        \\    float z=scores[i];
        \\    uint v=MAPPED?ids[i]:i;
        \\    if(z>best || (z==best && v<id)){best=z;id=v;}
        \\}
        \\float high=simd_max(best);
        \\uint win=simd_min(best==high?id:0xffffffffu);
        \\if(l==0){partial[sg]=high;winners[sg]=win;}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float local=partial[l&7];
        \\float peak=simd_max(local);
        \\uint chosen=simd_min(local==peak?winners[l&7]:0xffffffffu);
        \\float sum=0.f;
        \\for(uint i=t;i<n;i+=256) sum+=exp(scores[i]-peak);
        \\sum=simd_sum(sum);
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(l==0) partial[sg]=sum;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(sg==0){
        \\    float total=simd_sum(l<8?partial[l]:0.f);
        \\    if(l==0){
        \\        token[0]=chosen;
        \\        float logit=clamp(-log(max(total-1.0f,1e-6f)),-12.0f,12.0f);
        \\        confidence[0]=logit;
        \\    }
        \\}
        ,
    },
};

const buckets = 1024;
pub const Pick = struct { id: u32, conf: f32 };

const Model = @import("mistral5_model.zig").Model;
const fast8 = @import("../fast8_dense.zig");
var full: ?bool = null;

// Model storage owns both allocations so a reloaded weight cannot hit a stale handle.
fn coarse(m: *Model, d: c_int, v: c_int) !?[2]A {
    const o = m.weights.output;
    const store = &m.storage;
    var buf: [64]u8 = undefined;
    const key = try std.fmt.bufPrint(&buf, "\x00draft.{x}.q", .{@intFromPtr(o.weight.ctx)});
    const scale_key = key[0 .. key.len - 2];
    if (store.get(key)) |q| return .{ q, store.get(scale_key) orelse return error.InvalidFast8Weight };
    const core = api.core_mod;
    // Scratch recorded in a plan cannot escape into persistent storage.
    if (core.planActive() or core.poolGate() != .open) return null;
    if (core.poolLimit()) |limit| {
        const bytes = @as(u64, @intCast(v)) * (@as(u64, @intCast(d)) / 4 + 2);
        if (bytes > limit -| (core.poolTotal() -| core.poolFree())) return null;
    }
    try store.map.ensureUnusedCapacity(2);
    const k = try store.allocator.dupe(u8, key);
    errdefer store.allocator.free(k);
    const sk = try store.allocator.dupe(u8, scale_key);
    errdefer store.allocator.free(sk);
    var cfg: api.KernelConfig = .{ .grid = .{ 32 * v, 1, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(&.{ v, @divExact(d, 16) }, .uint32);
    try cfg.addOutput(&.{v}, .float16);
    const pair = try api.launch2(try mlp.kernel(specs[0]), &.{ o.weight, o.scales }, &cfg);
    store.map.putAssumeCapacityNoClobber(k, pair[0]);
    store.map.putAssumeCapacityNoClobber(sk, pair[1]);
    return pair;
}

// Confidence is normalized over candidates only. Target verification still uses every row.
fn pick(scores: A, ids: ?A, vocab: u32) !Pick {
    var cfg: api.KernelConfig = .{ .grid = .{ 256, 1, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{1}, .uint32);
    try cfg.addOutput(&.{1}, .float32);
    try cfg.addTemplate("MAPPED", .{ .boolean = ids != null });
    const dummy = if (ids == null) try api.newData(&@as(u32, 0), &.{1}, .uint32) else api.none;
    defer api.free(dummy);
    const result = try api.launch2(try mlp.kernel(specs[3]), &.{ scores, ids orelse dummy }, &cfg);
    defer api.free(result[0]);
    defer api.free(result[1]);
    try api.evalAll(&result);
    return .{ .id = (try api.hostResult(u32, result[0], vocab))[0], .conf = (try api.hostResult(f32, result[1], null))[0] };
}

pub fn pickDraft(m: *Model, h: A) !Pick {
    const o = m.weights.output;
    const v: c_int = @intCast(m.config.vocab_size);
    const d: c_int = @intCast(m.config.dim);
    if (try mlp.rows(h, d) != 1) return error.TensorShape;
    if (o.mode == .fast8 and v >= buckets and !@import("../io_util.zig").diagEnvOnCached(&full, "SUSHI_LMHEAD_FULL")) {
        if (try coarse(m, d, v)) |pair| {
            const x = try fast8.rotateA16Rows(m.s, h);
            defer api.free(x);
            var cfg: api.KernelConfig = .{ .grid = .{ 128 * buckets, 1, 1 }, .group = .{ 128, 1, 1 } };
            try cfg.addOutput(&.{buckets}, .uint32);
            const ids = try api.launch1(try mlp.kernel(specs[1]), &.{ x, pair[0], pair[1] }, &cfg);
            defer api.free(ids);
            var rerank: api.KernelConfig = .{ .grid = .{ 32 * buckets, 1, 1 }, .group = .{ 128, 1, 1 } };
            try rerank.addOutput(&.{buckets}, .float32);
            const scores = try api.launch1(try mlp.kernel(specs[2]), &.{ x, o.weight, o.scales, ids }, &rerank);
            defer api.free(scores);
            return pick(scores, ids, m.config.vocab_size);
        }
    }
    const logits = try m.lmHead(h);
    defer api.free(logits);
    const flat = try api.reshape(logits, &.{v});
    defer api.free(flat);
    return pick(flat, null, m.config.vocab_size);
}

fn pack(row: [16]f32, s: f32) u32 {
    var bits: u32 = 0;
    for (row, 0..) |v, i| {
        const code: u32 = if (v < -s) 0 else if (v < 0) 1 else if (v < s) 2 else 3;
        bits |= code << @intCast(i * 2);
    }
    return bits;
}

fn unpack(word: u32, j: usize) f32 {
    return @as(f32, @floatFromInt((word >> @intCast(j * 2)) & 3)) - 1.5;
}

fn referencePick(scores: []const f32, ids: []const u32) Pick {
    var best: usize = 0;
    for (scores, 0..) |v, i| if (v > scores[best] or (v == scores[best] and ids[i] < ids[best])) {
        best = i;
    };
    var sum: f32 = 0;
    for (scores) |v| sum += @exp(v - scores[best]);
    return .{ .id = ids[best], .conf = std.math.clamp(-@log(@max(sum - 1, 1e-6)), -12, 12) };
}

pub fn checkPacking() !void {
    const row = [_]f32{ -2, -1, 0, 1, -2, -1, 0, 1, -2, -1, 0, 1, -2, -1, 0, 1 };
    try std.testing.expectEqual(@as(u32, 0xe4e4e4e4), pack(row, 1));
    for (0..16) |j| try std.testing.expectEqual(row[j] + 0.5, unpack(pack(row, 1), j));
}

pub fn checkConfidence() !void {
    const p = referencePick(&.{ 1000, 999, 1000 }, &.{ 17, 2, 5 });
    try std.testing.expectEqual(5, p.id);
    try std.testing.expectApproxEqAbs(@as(f32, -@log(1 + @exp(-1.0))), p.conf, 1e-6);
    try std.testing.expectEqual(0, referencePick(&.{ 0, 0 }, &.{ 1, 2 }).conf);
    try std.testing.expectApproxEqAbs(@as(f32, 2.944439), referencePick(&.{ @log(19.0), 0 }, &.{ 1, 2 }).conf, 1e-5);
    try std.testing.expectEqual(12, referencePick(&.{-999}, &.{7}).conf);
}

pub fn checkRecall() !void {
    const Batch = @Vector(128, f32);
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    const x = try std.testing.allocator.alloc(Batch, 3072);
    defer std.testing.allocator.free(x);
    for (x) |*vec| {
        var a: [128]f32 = undefined;
        for (&a) |*f| f.* = rng.floatNorm(f32);
        vec.* = a;
    }
    const neg: Batch = @splat(-std.math.inf(f32));
    var peak = neg;
    var retained = neg;
    for (0..buckets) |_| {
        var best = neg;
        var exact = neg;
        for (0..4096 / buckets) |_| {
            var w: [3072]f32 = undefined;
            var sum: f32 = 0;
            for (&w) |*f| {
                f.* = rng.floatNorm(f32);
                sum += @abs(f.*);
            }
            const scale = sum * (1.23 / 3072.0);
            var a: Batch = @splat(0);
            var b: Batch = @splat(0);
            for (0..192) |i| {
                const word = pack(w[i * 16 ..][0..16].*, scale);
                for (0..16) |j| {
                    const k = i * 16 + j;
                    a = @mulAdd(Batch, x[k], @splat(w[k]), a);
                    b = @mulAdd(Batch, x[k], @splat(unpack(word, j)), b);
                }
            }
            b *= @as(Batch, @splat(scale));
            peak = @max(peak, a);
            exact = @select(f32, b > best, a, exact);
            best = @max(best, b);
        }
        retained = @max(retained, exact);
    }
    var hits: usize = 0;
    inline for (0..128) |i| hits += @intFromBool(peak[i] == retained[i]);
    try std.testing.expect(hits * 100 > 99 * 128);
}

pub fn checkGpu() !void {
    for ([_]f32{ 0, @log(19.0), 100 }, [_]f32{ 0, 2.944439, 12 }) |gap, expected| {
        const scores = try api.newData(&[2]f32{ gap, 0 }, &.{2}, .float32);
        defer api.free(scores);
        try std.testing.expectApproxEqAbs(expected, (try pick(scores, null, 2)).conf, 1e-5);
    }
    const previous = full;
    defer full = previous;
    full = false;
    var m: Model = undefined;
    m.s = api.stream();
    m.storage = @import("../trunk.zig").Weights.init(std.testing.allocator);
    defer m.storage.deinit();
    var cfg: @import("mistral5_config.zig").Config = undefined;
    cfg.dim = 128;
    cfg.vocab_size = 2048;
    m.config = cfg;
    var h: [128]u16 = @splat(0);
    h[0] = 0x3f80;
    const x = try api.newData(&h, &.{ 1, 128 }, .bfloat16);
    defer api.free(x);
    const rotated = try @import("../fast8_dense.zig").rotateA16Rows(m.s, x);
    defer api.free(rotated);
    const data = try api.data(u16, rotated);
    const w = try std.testing.allocator.alloc(i8, 2048 * 128);
    defer std.testing.allocator.free(w);
    @memset(w, 0);
    for (data, 0..) |bits, i| w[1573 * 128 + i] = if (bits & 0x8000 == 0) 1 else -1;
    const scales: [2048]f16 = @splat(1);
    var weights: @import("mistral5_weights.zig").ModelWeights = undefined;
    weights.output = .{ .mode = .fast8, .weight = try api.newData(w.ptr, &.{ 2048, 128 }, .int8) };
    m.weights = weights;
    defer api.free(m.weights.output.weight);
    m.weights.output.scales = try api.newData(&scales, &.{ 1, 2048 }, .float16);
    defer api.free(m.weights.output.scales);
    const first = try pickDraft(&m, x);
    try std.testing.expectEqual(1573, first.id);
    const value: f32 = @bitCast(@as(u32, data[0] & 0x7fff) << 16);
    const tail = @exp(-128 * value);
    try std.testing.expectApproxEqAbs(@min(12, -@log((buckets - 1) * tail)), first.conf, 1e-4);
    try std.testing.expectEqual(first, try pickDraft(&m, x));
    try std.testing.expectEqual(2, m.storage.map.count());

    full = true;
    const all = try pickDraft(&m, x);
    try std.testing.expectEqual(first.id, all.id);
    try std.testing.expectApproxEqAbs(@min(12, -@log(2047 * tail)), all.conf, 1e-4);

    full = false;
    const table = try api.zeros(&.{ 2048, 128 }, .bfloat16);
    defer api.free(table);
    const saved = m.weights.output;
    defer m.weights.output = saved;
    m.weights.output = .{ .weight = table };
    const tied = try pickDraft(&m, x);
    try std.testing.expectEqual(0, tied.id);
    try std.testing.expectApproxEqAbs(@as(f32, -@log(2047.0)), tied.conf, 1e-6);
}
