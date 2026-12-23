//! Pure Metal source templates for `coop_rows2.zig`. Zero `tensor_host` imports.
const std = @import("std");
const src_fused = @import("kernels_source_fused.zig");

fn replace(comptime source: []const u8, comptime old: []const u8, comptime value: []const u8) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    const at = comptime std.mem.indexOf(u8, source, old) orelse return source ++ "";
    return source[0..at] ++ value ++ replace(source[at + old.len ..], old, value);
}

const MEMBERS =
    \\const uint first=uint(threadgroup_position_in_grid.y);
    \\const uint group_lane=uint(thread_index_in_simdgroup);
    \\const uint group_eid=uint(slots[first]);
    \\if (group_eid == 0xffffffffu) return;
    \\uint rank=0u, partner=first;
    \\for(uint b=0u;b<uint(NSLOTS);b+=32u) {
    \\ const bool hit=b+group_lane<uint(NSLOTS) && uint(slots[b+group_lane])==group_eid;
    \\ const uint mask=uint(static_cast<simd_vote::vote_t>(simd_ballot(hit)));
    \\ if(b+32u<=first) rank+=popcount(mask);
    \\ else if(b<=first) rank+=popcount(mask & ((1u<<(first-b))-1u));
    \\ const uint low=uint(max(int(first+1u)-int(b),0));
    \\ const uint after=low>=32u?0u:(mask & (0xffffffffu<<low));
    \\ if(partner==first && after!=0u) partner=b+ctz(after);
    \\}
    \\if((rank&1u)!=0u) return;
    \\threadgroup float partial[SERIAL_REDUCTION?1024:2048];
;

// Three verification rows have 24 routes, so their matching slots fit one ballot.
const THREE_MEMBERS =
    \\const uint first=uint(threadgroup_position_in_grid.y);
    \\const uint group_lane=uint(thread_index_in_simdgroup);
    \\const uint group_eid=uint(slots[first]);
    \\if (group_eid == 0xffffffffu) return;
    \\const bool hit=group_lane<uint(NSLOTS) && uint(slots[group_lane])==group_eid;
    \\const uint mask=uint(static_cast<simd_vote::vote_t>(simd_ballot(hit)));
    \\const uint rank=popcount(mask&((1u<<first)-1u));
    \\if(rank%3u!=0u)return;
    \\uint after=first>=31u?0u:(mask&(0xffffffffu<<(first+1u)));
    \\uint partner=after?ctz(after):first;
    \\if(after)after&=after-1u;
    \\uint third=after?ctz(after):first;
    \\threadgroup float partial[SERIAL_REDUCTION?1024:3072];
;

const EPILOGUE =
    \\if constexpr(SERIAL_REDUCTION) {
    \\ for(uint j=0u;j<2u;++j) {
    \\  for(uint si=0u;si<8u;++si) partial[sg*256u+pos[si]]=acc[j][si];
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if(lid<16u) {
    \\   float sum=0.0f;
    \\   for(uint r=0u;r<16u;++r) for(uint g=0u;g<SGS;++g) sum+=partial[g*256u+r*16u+lid];
    \\   const uint member=j==0u?first:partner;
    \\   y[size_t(member)*uint(ODIM)+ot*TILE+lid]=half(trellis_out(sum));
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\ }
    \\} else {
    \\ for(uint j=0u;j<2u;++j) for(uint si=0u;si<8u;++si) partial[j*1024u+sg*256u+pos[si]]=acc[j][si];
    \\ threadgroup_barrier(mem_flags::mem_threadgroup);
    \\ if(lid<32u) {
    \\  const uint j=lid/16u,col=lid%16u;
    \\  float sum=0.0f;
    \\  for(uint r=0u;r<16u;++r) for(uint g=0u;g<SGS;++g) sum+=partial[j*1024u+g*256u+r*16u+col];
    \\  const uint member=j==0u?first:partner;
    \\  y[size_t(member)*uint(ODIM)+ot*TILE+col]=half(trellis_out(sum));
    \\ }
    \\ threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
;

fn tileKLoops(comptime source: []const u8) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    const loop = "for (uint tk = tk0 + sg; tk < tk1; tk += SGS) {";
    const at = std.mem.indexOf(u8, source, loop) orelse return source ++ "";
    const begin = at + loop.len;
    var depth: usize = 1;
    var end = begin;
    while (depth != 0) : (end += 1) {
        if (source[end] == '{') depth += 1;
        if (source[end] == '}') depth -= 1;
    }
    return source[0..begin] ++ "\nfor(uint tile=0;tile<uint(TILES);++tile){\nconst uint ot=ot0+tile;\n" ++
        replace(source[begin .. end - 1], "acc[", "acc[tile][") ++ "\n}\n}" ++ tileKLoops(source[end..]);
}

fn outputTiles(comptime source: []const u8, comptime members: usize) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    const marker = if (members == 1) "for (uint si = 0u; si < 8u; si++)" else "if constexpr(SERIAL_REDUCTION)";
    const cut = std.mem.indexOf(u8, source, marker).?;
    var body = replace(source[0..cut], "uint ot = uint(threadgroup_position_in_grid.x);", "uint ot0=uint(threadgroup_position_in_grid.x)*uint(TILES);");
    body = if (members == 1)
        replace(body, "float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};", "float acc[TILES][8] = {};")
    else
        replace(body, std.fmt.comptimePrint("float acc[{d}][8] = {{}};", .{members}), std.fmt.comptimePrint("float acc[TILES][{d}][8] = {{}};", .{members}));
    return tileKLoops(body) ++ "\nfor(uint tile=0;tile<uint(TILES);++tile){\nconst uint ot=ot0+tile;\n" ++
        replace(source[cut..], "acc[", "acc[tile][") ++ "\nthreadgroup_barrier(mem_flags::mem_threadgroup);\n}\n";
}

fn groupedSource(comptime triples: bool, comptime tiled: bool) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    const original = replace(src_fused.INDEXED_COOP_SOURCE, "threadgroup float partial[4 * 256];", "");
    const cut = std.mem.indexOf(u8, original, "for (uint si = 0u; si < 8u; si++)").?;
    var paired: []const u8 = original[0..cut];
    paired = replace(paired, "float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};", "float acc[2][8] = {};");
    paired = replace(paired, "const size_t xb = (size_t)slot * (size_t)(IDIM);", "const size_t xb = size_t(first)*uint(IDIM), xb1=size_t(partner)*uint(IDIM);");
    for (0..4) |r| {
        const old = std.fmt.comptimePrint("const float in{d} = float(x[xb + tk * TILE + row{d}]);", .{ r, r });
        const new = std.fmt.comptimePrint("const float2 in{d} = float2(float(x[xb + tk * TILE + row{d}]),float(x[xb1 + tk * TILE + row{d}]));", .{ r, r, r });
        paired = replace(paired, old, new);
    }
    paired = replace(paired, "const float ins[8]", "const float2 ins[8]");
    paired = replace(paired, "acc[p * 2u] = fma(ins[p * 2u], w.x, acc[p * 2u]);", "acc[0][p*2u]=fma(ins[p*2u].x,w.x,acc[0][p*2u]); acc[1][p*2u]=fma(ins[p*2u].y,w.x,acc[1][p*2u]);");
    paired = replace(paired, "acc[p * 2u + 1u] = fma(ins[p * 2u + 1u], w.y, acc[p * 2u + 1u]);", "acc[0][p*2u+1u]=fma(ins[p*2u+1u].x,w.y,acc[0][p*2u+1u]); acc[1][p*2u+1u]=fma(ins[p*2u+1u].y,w.y,acc[1][p*2u+1u]);");
    if (tiled) return MEMBERS ++ "\nif(partner==first) {\n" ++ outputTiles(original, 1) ++ "\n} else {\n" ++ outputTiles(paired ++ EPILOGUE, 2) ++ "\n}\n";
    if (!triples) return MEMBERS ++ "\nif(partner==first) {\n" ++ original ++ "\n} else {\n" ++ paired ++ EPILOGUE ++ "\n}\n";
    var triple = replace(paired, "float acc[2][8]", "float acc[3][8]");
    triple = replace(triple, "xb1=size_t(partner)*uint(IDIM);", "xb1=size_t(partner)*uint(IDIM), xb2=size_t(third)*uint(IDIM);");
    for (0..4) |r| {
        const old = std.fmt.comptimePrint("const float2 in{d} = float2(float(x[xb + tk * TILE + row{d}]),float(x[xb1 + tk * TILE + row{d}]));", .{ r, r, r });
        const new = std.fmt.comptimePrint("const float3 in{d} = float3(float(x[xb + tk * TILE + row{d}]),float(x[xb1 + tk * TILE + row{d}]),float(x[xb2 + tk * TILE + row{d}]));", .{ r, r, r, r });
        triple = replace(triple, old, new);
    }
    triple = replace(triple, "const float2 ins[8]", "const float3 ins[8]");
    triple = replace(triple, "acc[1][p*2u]=fma(ins[p*2u].y,w.x,acc[1][p*2u]);", "acc[1][p*2u]=fma(ins[p*2u].y,w.x,acc[1][p*2u]); acc[2][p*2u]=fma(ins[p*2u].z,w.x,acc[2][p*2u]);");
    triple = replace(triple, "acc[1][p*2u+1u]=fma(ins[p*2u+1u].y,w.y,acc[1][p*2u+1u]);", "acc[1][p*2u+1u]=fma(ins[p*2u+1u].y,w.y,acc[1][p*2u+1u]); acc[2][p*2u+1u]=fma(ins[p*2u+1u].z,w.y,acc[2][p*2u+1u]);");
    const epilogue = replace(replace(replace(EPILOGUE, "j<2u", "j<3u"), "j==0u?first:partner", "j==0u?first:(j==1u?partner:third)"), "if(lid<32u)", "if(lid<48u)");
    return THREE_MEMBERS ++ "\nif(partner==first) {\n" ++ outputTiles(original, 1) ++ "\n} else if(third==first) {\n" ++ outputTiles(paired ++ EPILOGUE, 2) ++ "\n} else {\n" ++ outputTiles(triple ++ epilogue, 3) ++ "\n}\n";
}

pub const SOURCE = groupedSource(false, false);
const THREE_SOURCE = groupedSource(true, false);
const TILED_SOURCE = groupedSource(false, true);

fn pairSource(comptime source: []const u8) [:0]const u8 {
    return "const bool upper=threadgroup_position_in_grid.z!=0u;\nconst device half* x=upper?xu:xg;\nconst device ushort* trellis=upper?tu:tg;\ndevice half* y=upper?yu:yg;\n" ++
        replace(source, "uint split = uint(threadgroup_position_in_grid.z);", "uint split=0u;");
}

pub const PAIR_SOURCE = pairSource(SOURCE);
const TILED_PAIR_SOURCE = pairSource(TILED_SOURCE);

fn laneSource(comptime source: []const u8) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    var result: []const u8 = source;
    const names = [_][]const u8{ "x", "y", "z", "w" };
    for (0..4) |r| {
        const single_old = std.fmt.comptimePrint("const float in{d} = float(x[xb + tk * TILE + row{d}]);", .{ r, r });
        const single_new = (if (r == 0) "const float4 in4=float4(*((const device half4*)(x+xb+tk*TILE+(lane&3u)*4u)));\n" else "") ++ std.fmt.comptimePrint("const float in{d}=in4.{s};", .{ r, names[r] });
        result = replace(result, single_old, single_new);
        const pair_old = std.fmt.comptimePrint("const float2 in{d} = float2(float(x[xb + tk * TILE + row{d}]),float(x[xb1 + tk * TILE + row{d}]));", .{ r, r, r });
        const pair_new = (if (r == 0) "const float4 in4a=float4(*((const device half4*)(x+xb+tk*TILE+(lane&3u)*4u)));\nconst float4 in4b=float4(*((const device half4*)(x+xb1+tk*TILE+(lane&3u)*4u)));\n" else "") ++ std.fmt.comptimePrint("const float2 in{d}=float2(in4a.{s},in4b.{s});", .{ r, names[r], names[r] });
        result = replace(result, pair_old, pair_new);
        const triple_old = std.fmt.comptimePrint("const float3 in{d} = float3(float(x[xb + tk * TILE + row{d}]),float(x[xb1 + tk * TILE + row{d}]),float(x[xb2 + tk * TILE + row{d}]));", .{ r, r, r, r });
        const triple_new = (if (r == 0) "const float4 in4a=float4(*((const device half4*)(x+xb+tk*TILE+(lane&3u)*4u)));\nconst float4 in4b=float4(*((const device half4*)(x+xb1+tk*TILE+(lane&3u)*4u)));\nconst float4 in4c=float4(*((const device half4*)(x+xb2+tk*TILE+(lane&3u)*4u)));\n" else "") ++ std.fmt.comptimePrint("const float3 in{d}=float3(in4a.{s},in4b.{s},in4c.{s});", .{ r, names[r], names[r], names[r] });
        result = replace(result, triple_old, triple_new);
    }
    return result ++ "";
}

pub const LANE_TILED_SOURCE = laneSource(TILED_SOURCE);
pub const LANE_TILED_PAIR_SOURCE = laneSource(TILED_PAIR_SOURCE);
pub const LANE_THREE_SOURCE = laneSource(THREE_SOURCE);
pub const LANE_THREE_PAIR_SOURCE = laneSource(
    "const bool upper=threadgroup_position_in_grid.z!=0u;\nconst device half* x=upper?xu:xg;\nconst device ushort* trellis=upper?tu:tg;\ndevice half* y=upper?yu:yg;\n" ++
        replace(THREE_SOURCE, "uint split = uint(threadgroup_position_in_grid.z);", "uint split=0u;"),
);
