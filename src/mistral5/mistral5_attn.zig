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

const mma_header = idx.fp8_header ++ "\n" ++
    \\inline float m5_kv(const device uchar* cache,uint row,uint d,bool fp8) {
    \\    if(fp8) {
    \\        const device uchar* p=cache+size_t(row)*528;
    \\        const device float* scales=reinterpret_cast<const device float*>(p+512);
    \\        return m5_decode(p[d])*scales[d/128];
    \\    }
    \\    return float(reinterpret_cast<const device bfloat16_t*>(cache+size_t(row)*1024)[d]);
    \\}
    \\// Keep the unrolled tile loads out of the outer loop's live register set.
    \\__attribute__((noinline)) simdgroup_float8x8 m5_qk(
    \\    threadgroup float A_s[][66], threadgroup float B_s[][66],
    \\    uint r_sg, uint c_sg, simdgroup_float8x8 s_acc) {
    \\    #pragma clang loop unroll(full)
    \\    for(uint kk=0;kk<64;kk+=8) {
    \\        simdgroup_float8x8 qa,kb;
    \\        simdgroup_load(qa,&A_s[r_sg][kk],66);
    \\        simdgroup_load(kb,&B_s[c_sg][kk],66,ulong2(0,0),true);
    \\        simdgroup_multiply_accumulate(s_acc,qa,kb,s_acc);
    \\    }
    \\    return s_acc;
    \\}
;

pub const mma_source =
    \\uint h0=threadgroup_position_in_grid.x*16, t=threadgroup_position_in_grid.y;
    \\uint tid=thread_position_in_threadgroup.x, sg=tid/32, lane=tid%32;
    \\uint visible=uint(start[0])+t+1, n=min(visible,2048u);
    \\size_t base=(size_t(t)*N_HEADS+h0)*256;
    \\uint r_sg=(sg>>1)*8, c_sg=(sg&1)*8;
    \\threadgroup float O_s[16][258], A_s[16][66], B_s[16][66], S_s[16][18];
    \\threadgroup float m_s[16], z_s[16], alpha_s[16];
    \\threadgroup uint idx_s[16];
    \\threadgroup uchar val_s[16];
    \\
    \\for(uint i=tid;i<16*256;i+=128) O_s[i/256][i%256]=0.f;
    \\if(tid<16) { m_s[tid]=-INFINITY; z_s[tid]=0.f; }
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for(uint b0=0;b0<n;b0+=16) {
    \\    if(tid<16) {
    \\        uint p=b0+tid;
    \\        bool ok=p<n;
    \\        uint j=ok ? (visible<=2048u ? p : uint(ids[size_t(t)*2048u+p])) : 0u;
    \\        idx_s[tid]=j;
    \\        val_s[tid]=ok && j<visible;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    // Each SIMD group owns one quadrant of Q K^T.
    \\    simdgroup_float8x8 s_acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
    \\    for(uint k0=0;k0<256;k0+=64) {
    \\        for(uint b=sg/2;b<16;b+=2) {
    \\            uint dk=(sg&1)*32+lane;
    \\            A_s[b][dk]=float(q[base+b*256+k0+dk]);
    \\            B_s[b][dk]=val_s[b] ? m5_kv(cache,idx_s[b],k0+dk,FP8) : 0.f;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        s_acc=m5_qk(A_s,B_s,r_sg,c_sg,s_acc);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    simdgroup_store(s_acc,&S_s[r_sg][c_sg],18);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    if(tid<16) {
    \\        uint h=tid;
    \\        float peak=-INFINITY;
    \\        for(uint b=0;b<16;b++) {
    \\            float s=val_s[b] ? S_s[h][b]*0.0625f : -INFINITY;
    \\            S_s[h][b]=s;
    \\            peak=max(peak,s);
    \\        }
    \\        float next=max(m_s[h],peak);
    \\        float a=z_s[h]>0.f ? precise::exp(m_s[h]-next) : 0.f;
    \\        float sum_p=0.f;
    \\        for(uint b=0;b<16;b++) {
    \\            float p=val_s[b] && next>-INFINITY ? precise::exp(S_s[h][b]-next) : 0.f;
    \\            S_s[h][b]=p;
    \\            sum_p+=p;
    \\        }
    \\        alpha_s[h]=a;
    \\        z_s[h]=z_s[h]*a+sum_p;
    \\        m_s[h]=next;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for(uint i=tid;i<16*256;i+=128) O_s[i/256][i%256]*=alpha_s[i/256];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    // Reuse query storage for V. Each group updates eight heads by 32 columns.
    \\    for(uint d0=0;d0<256;d0+=64) {
    \\        for(uint b=sg/2;b<16;b+=2) {
    \\            uint dk=(sg&1)*32+lane;
    \\            A_s[b][dk]=val_s[b] ? m5_kv(cache,idx_s[b],256+d0+dk,FP8) : 0.f;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        simdgroup_float8x8 pa0,pa1;
    \\        simdgroup_load(pa0,&S_s[r_sg][0],18);
    \\        simdgroup_load(pa1,&S_s[r_sg][8],18);
    \\        for(uint j=0;j<4;j++) {
    \\            uint col=(sg&1)*32+j*8;
    \\            simdgroup_float8x8 o_acc,vb0,vb1;
    \\            simdgroup_load(o_acc,&O_s[r_sg][d0+col],258);
    \\            simdgroup_load(vb0,&A_s[0][col],66);
    \\            simdgroup_multiply_accumulate(o_acc,pa0,vb0,o_acc);
    \\            simdgroup_load(vb1,&A_s[8][col],66);
    \\            simdgroup_multiply_accumulate(o_acc,pa1,vb1,o_acc);
    \\            simdgroup_store(o_acc,&O_s[r_sg][d0+col],258);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\}
    \\for(uint i=tid;i<16*256;i+=128) {
    \\    uint h=i/256;
    \\    out[base+i]=bfloat16_t(z_s[h]>0.f ? O_s[h][i%256]/z_s[h] : 0.f);
    \\}
;

pub const specs: []const mlp.custom.KernelSpec = &.{
    .{ .name = "sushi_m5_kv_write", .source = store_source, .header = idx.fp8_header, .inputs = &.{ input("k", .bfloat16), input("v", .bfloat16), input("start", .int32) }, .outputs = &.{output("cache", .uint8)}, .params = &.{.{ .name = "FP8", .kind = .fc_bool }} },
    .{ .name = "sushi_m5_sparse_mqa", .source = attention_source, .header = idx.fp8_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("ids", .int32), input("start", .int32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
    .{ .name = "sushi_m5_sparse_mqa_mma", .source = mma_source, .header = mma_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("ids", .int32), input("start", .int32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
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
    const kernel_index = try attentionConfig(&cfg, t, n_heads, fp8);
    const kernel = switch (kernel_index) {
        inline 1, 2 => |i| try mlp.kernel(specs[i]),
        else => unreachable,
    };
    return api.launch1(kernel, &.{ q, cache, picks orelse start, start }, &cfg);
}

fn attentionConfig(cfg: *api.KernelConfig, t: c_int, n_heads: c_int, fp8: bool) !usize {
    const mma = @rem(n_heads, 16) == 0;
    cfg.* = if (mma)
        .{ .grid = .{ @divExact(n_heads, 16) * 128, t, 1 }, .group = .{ 128, 1, 1 } }
    else
        .{ .grid = .{ n_heads * 256, t, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{ t, n_heads * 256 }, .bfloat16);
    try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
    try cfg.addTemplate("FP8", .{ .boolean = fp8 });
    return if (mma) 2 else 1;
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

test "mistral5 sparse MQA Nano and Flash launch geometry and cache modes" {
    for ([_]c_int{ 16, 32, 17 }) |heads| {
        for ([_]bool{ true, false }) |fp8| {
            for ([_]c_int{ 1, 19 }) |t| {
                var cfg: api.KernelConfig = .{};
                const spec = specs[try attentionConfig(&cfg, t, heads, fp8)];
                const fallback = heads == 17;
                try std.testing.expectEqualStrings(if (fallback) "sushi_m5_sparse_mqa" else "sushi_m5_sparse_mqa_mma", spec.name);
                try std.testing.expectEqual([3]c_int{ if (fallback) 4352 else if (heads == 16) 128 else 256, t, 1 }, cfg.grid);
                try std.testing.expectEqual([3]c_int{ if (fallback) 256 else 128, 1, 1 }, cfg.group);
                try std.testing.expectEqual(1, cfg.n_out);
                try std.testing.expectEqual(2, cfg.out_ndims[0]);
                try std.testing.expectEqualSlices(c_int, &.{ t, heads * 256 }, cfg.out_shapes[0][0..2]);
                try std.testing.expectEqual(.bfloat16, cfg.out_dtypes[0]);
                try std.testing.expectEqual(heads, cfg.targs[0].value.int);
                try std.testing.expectEqual(fp8, cfg.targs[1].value.boolean);
            }
        }
    }
}
