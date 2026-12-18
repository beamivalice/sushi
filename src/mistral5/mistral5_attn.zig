//! NoPE MQA on a contiguous byte cache: [capacity,528] FP8+scales (trunk) or
//! [capacity,1024] BF16 (MTP when fp8_kv_cache=false). Decode and prefill use
//! the same per-query reduction order, including across the dense cutoff.
const std = @import("std");
const api = @import("../tensor/api.zig");
const A = api.Arr;
const mlp = @import("mistral5_mlp.zig");
const input = mlp.input;
const output = mlp.output;

const idx = @import("mistral5_index.zig");
pub const fp8_row_bytes: c_int = 528;
pub const bf16_row_bytes: c_int = 1024;

pub const store_source =
    \\uint g=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\uint lane=thread_position_in_threadgroup.x;
    \\const device bfloat16_t* src=(g<2?k:v)+size_t(t)*256+(g%2)*128;
    \\if (FP8) {
    \\    device uchar* row=cache+size_t(start[0]+t)*528;
    \\    float a[4], peak=0;
    \\    for(uint i=0;i<4;i++) {
    \\        a[i]=float(src[lane+32*i]);
    \\        peak=max(peak,abs(a[i]));
    \\    }
    \\    float scale=m5_scale(simd_max(peak));
    \\    if(lane==0) reinterpret_cast<device float*>(row+512)[g]=scale;
    \\    for(uint i=0;i<4;i++) row[g*128+lane+32*i]=scale==0 ? 0 : m5_encode(a[i]/scale);
    \\} else {
    \\    device bfloat16_t* row=reinterpret_cast<device bfloat16_t*>(cache+size_t(start[0]+t)*1024);
    \\    for(uint i=0;i<4;i++) row[g*128+lane+32*i]=src[lane+32*i];
    \\}
;

pub const attention_source =
    \\uint h=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
    \\uint visible=uint(start[0])+t+1, n=min(visible,2048u);
    \\size_t base=size_t(t)*size_t(N_HEADS)*256u+size_t(h)*256u;
    \\float query[8], acc[8]={};
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<8;i++) query[i]=float(q[base+lane+32*i]);
    \\float m=-INFINITY,z=0;
    \\for(uint p=sg;p<n;p+=8) {
    \\    uint j=visible<=2048 ? p : uint(ids[size_t(t)*2048u+p]);
    \\    if(j>=visible) continue;
    \\    float dotp=0;
    \\    if (FP8) {
    \\        const device uchar* row=cache+size_t(j)*528;
    \\        const device float* scales=reinterpret_cast<const device float*>(row+512);
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<8;i++) dotp+=query[i]*(m5_decode(row[lane+32*i])*scales[i/4]);
    \\        float s=simd_sum(dotp)*0.0625f;
    \\        float next=max(s,m), a=z>0 ? precise::exp(m-next) : 0.f, b=precise::exp(s-next);
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<8;i++) acc[i]=a*acc[i]+b*(m5_decode(row[256+lane+32*i])*scales[2+i/4]);
    \\        z=z*a+b;
    \\        m=next;
    \\    } else {
    \\        const device bfloat16_t* row=reinterpret_cast<const device bfloat16_t*>(cache+size_t(j)*1024);
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<8;i++) dotp+=query[i]*float(row[lane+32*i]);
    \\        float s=simd_sum(dotp)*0.0625f;
    \\        float next=max(s,m), a=z>0 ? precise::exp(m-next) : 0.f, b=precise::exp(s-next);
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<8;i++) acc[i]=a*acc[i]+b*float(row[256+lane+32*i]);
    \\        z=z*a+b;
    \\        m=next;
    \\    }
    \\}
    \\threadgroup float part[8][128];
    \\if(lane==0) { part[0][sg]=m; part[0][8+sg]=z; }
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float peak=-INFINITY;
    \\for(uint i=0;i<8;i++) peak=max(peak,part[0][i]);
    \\float total=0, w[8];
    \\for(uint i=0;i<8;i++) {
    \\    float s=part[0][8+i];
    \\    float factor=s>0 ? precise::exp(part[0][i]-peak) : 0;
    \\    w[i]=factor;
    \\    total+=factor*s;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for(uint i=0;i<4;i++) part[sg][lane+32*i]=acc[i];
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if(tid<128) {
    \\    float value=0;
    \\    for(uint i=0;i<8;i++) value+=w[i]*part[i][tid];
    \\    out[base+tid]=bfloat16_t(total>0 ? value/total : 0);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for(uint i=0;i<4;i++) part[sg][lane+32*i]=acc[4+i];
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if(tid>=128) {
    \\    float value=0;
    \\    for(uint i=0;i<8;i++) value+=w[i]*part[i][tid-128];
    \\    out[base+tid]=bfloat16_t(total>0 ? value/total : 0);
    \\}
;
pub const specs: []const mlp.custom.KernelSpec = &.{
    .{ .name = "sushi_m5_kv_write", .source = store_source, .header = idx.fp8_header, .inputs = &.{ input("k", .bfloat16), input("v", .bfloat16), input("start", .int32) }, .outputs = &.{output("cache", .uint8)}, .params = &.{.{ .name = "FP8", .kind = .fc_bool }} },
    .{ .name = "sushi_m5_sparse_mqa", .source = attention_source, .header = idx.fp8_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("ids", .int32), input("start", .int32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
};

/// Auto-detects head count (16 Nano / 32 Flash) from `q` and FP8 (528 B) vs BF16 (1024 B) from `cache`.
pub fn attention(q: A, k: A, v: A, cache: A, p0: c_int, picks: ?A) !A {
    const q_dims = api.getShape(q);
    if (q_dims.len != 2 or q_dims[0] <= 0 or q_dims[1] <= 0 or @rem(q_dims[1], 256) != 0 or api.dtype(q) != .bfloat16) return error.TensorShape;
    const t = q_dims[0];
    const q_width = q_dims[1];
    const n_heads = @divExact(q_width, 256);
    if (n_heads > 128) return error.TensorShape;
    try mlp.check(k, .bfloat16, &.{ t, 256 });
    try mlp.check(v, .bfloat16, &.{ t, 256 });
    const c_dims = api.getShape(cache);
    if (c_dims.len != 2 or (c_dims[1] != fp8_row_bytes and c_dims[1] != bf16_row_bytes)) return error.TensorShape;
    const fp8 = c_dims[1] == fp8_row_bytes;
    try idx.capacity(cache, c_dims[1], p0, t);
    if (picks) |ids| try mlp.check(ids, .int32, &.{ t, idx.topk }) else if (p0 + t > idx.topk) return error.MissingIndices;
    const start = try api.newData(&p0, &.{1}, .int32);
    defer api.free(start);
    var cfg: api.KernelConfig = .{ .grid = .{ 128, t, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(c_dims, .uint8);
    try cfg.addTemplate("FP8", .{ .boolean = fp8 });
    try api.launchInPlace(try mlp.kernel(specs[0]), &.{ k, v, start }, &cfg, &.{cache});
    cfg = .{ .grid = .{ n_heads * 256, t, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{ t, q_width }, .bfloat16);
    try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
    try cfg.addTemplate("FP8", .{ .boolean = fp8 });
    return api.launch1(try mlp.kernel(specs[1]), &.{ q, cache, picks orelse start, start }, &cfg);
}

pub const Weights = struct { wq: A, wk: A, wv: A, wo: A };
pub fn forward(x: A, w: Weights, cache: A, p0: c_int, picks: ?A) !A {
    const q = try mlp.linear(x, w.wq);
    defer api.free(q);
    const k = try mlp.linear(x, w.wk);
    defer api.free(k);
    const v = try mlp.linear(x, w.wv);
    defer api.free(v);
    const y = try attention(q, k, v, cache, p0, picks);
    defer api.free(y);
    return mlp.linear(y, w.wo);
}

pub const Row = extern struct { data: [512]u8, scales: [4]f32 };
pub const Bf16Row = struct { k: [256]f32, v: [256]f32 };

pub fn packRef(k: *const [256]f32, v: *const [256]f32) Row {
    var row: Row = undefined;
    for (0..4) |g| {
        const x = if (g < 2) k else v;
        const block = idx.quantRef(x[(g % 2) * 128 ..][0..128], 0);
        @memcpy(row.data[g * 128 ..][0..128], &block.data);
        row.scales[g] = block.scale;
    }
    return row;
}

pub fn packBf16Ref(k: *const [256]f32, v: *const [256]f32) Bf16Row {
    var row: Bf16Row = undefined;
    for (&row.k, k) |*d, s| d.* = mlp.bf(s);
    for (&row.v, v) |*d, s| d.* = mlp.bf(s);
    return row;
}

/// Single head FP8 KV, explicit subset when picks are supplied.
pub fn attendRef(q: *const [256]f32, cache: []const Row, visible: usize, picks: ?[]const i32) [256]f32 {
    var y: [256]f32 = @splat(0);
    var m = -std.math.inf(f32);
    var z: f32 = 0;
    for (0..if (picks) |ids| ids.len else visible) |p| {
        const j = if (picks) |ids| std.math.cast(usize, ids[p]) orelse continue else p;
        if (j >= visible) continue;
        const row = &cache[j];
        var s: f32 = 0;
        for (q, 0..) |a, i| s += mlp.bf(a) * idx.decode(row.data[i]) * row.scales[i / 128];
        s /= 16;
        const next = @max(m, s);
        const a = if (z > 0) @exp(m - next) else 0;
        const b = @exp(s - next);
        for (&y, 0..) |*r, i| r.* = r.* * a + b * idx.decode(row.data[256 + i]) * row.scales[2 + i / 128];
        z = z * a + b;
        m = next;
    }
    if (z > 0) for (&y) |*r| {
        r.* = mlp.bf(r.* / z);
    };
    return y;
}

/// Single head BF16 KV (MTP when fp8_kv_cache=false), explicit subset when picks are supplied.
pub fn attendBf16Ref(q: *const [256]f32, cache: []const Bf16Row, visible: usize, picks: ?[]const i32) [256]f32 {
    var y: [256]f32 = @splat(0);
    var m = -std.math.inf(f32);
    var z: f32 = 0;
    for (0..if (picks) |ids| ids.len else visible) |p| {
        const j = if (picks) |ids| std.math.cast(usize, ids[p]) orelse continue else p;
        if (j >= visible) continue;
        const row = &cache[j];
        var s: f32 = 0;
        for (q, 0..) |a, i| s += mlp.bf(a) * row.k[i];
        s /= 16;
        const next = @max(m, s);
        const a = if (z > 0) @exp(m - next) else 0;
        const b = @exp(s - next);
        for (&y, 0..) |*r, i| r.* = r.* * a + b * row.v[i];
        z = z * a + b;
        m = next;
    }
    if (z > 0) for (&y) |*r| {
        r.* = mlp.bf(r.* / z);
    };
    return y;
}

test "mistral5 NoPE FP8 and BF16 row scales, causal mask and sparse gather" {
    var k: [256]f32 = @splat(0);
    var v: [256]f32 = @splat(0);
    k[128] = 448;
    v[0] = 2;
    const a = packRef(&k, &v);
    const a_bf = packBf16Ref(&k, &v);
    try std.testing.expectEqual(528, @sizeOf(Row));
    try std.testing.expectEqualSlices(f32, &.{ 0, 1, 1.0 / 128.0, 0 }, &a.scales);
    k[0] = 16;
    v[0] = 6;
    const rows = [_]Row{ a, packRef(&k, &v) };
    const bf_rows = [_]Bf16Row{ a_bf, packBf16Ref(&k, &v) };
    var q: [256]f32 = @splat(0);
    q[0] = 1;
    try std.testing.expectEqual(@as(f32, 2), attendRef(&q, &rows, 1, null)[0]);
    try std.testing.expectEqual(@as(f32, 4.9375), attendRef(&q, &rows, 2, null)[0]);
    try std.testing.expectEqual(@as(f32, 6), attendRef(&q, &rows, 2, &.{ 1, -1 })[0]);
    try std.testing.expectEqual(@as(f32, 2), attendBf16Ref(&q, &bf_rows, 1, null)[0]);
    try std.testing.expectEqual(@as(f32, 4.9375), attendBf16Ref(&q, &bf_rows, 2, null)[0]);
    try std.testing.expectEqual(@as(f32, 6), attendBf16Ref(&q, &bf_rows, 2, &.{ 1, -1 })[0]);
}
