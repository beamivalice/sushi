//! Zero-implementation cross-unit client root for `sushi_trellis` under `-Dunits=true`.
//!
//! Deliberately imports ONLY `types.zig`, `call.zig`, `layout.zig`, `pack.zig`, `side_cache.zig`,
//! and `sushi_trellis_sources` — NEVER `rate_groups.zig`, `expert_trellis_kernels.zig`,
//! `linear.zig`, `project_rows*.zig`, `trunk*.zig`, `stq_*.zig`, `fold_*.zig`, `riders_gated.zig`,
//! `shared_trellis.zig`, or `root.zig`. Editing any trellis implementation file therefore
//! invalidates ONLY `trellis.o` (and zero caller units or Metal shaders).
const build_options = @import("build_options");
const mlx = @import("tensor_host").tensor;
const sources = @import("sushi_trellis_sources");
const types = @import("types.zig");
const trellis_call = @import("call.zig");

pub const device = sources.device;
pub const policy = sources.policy;
pub const format = sources.format;
pub const codebook_tables = sources.codebook_tables;
pub const kernels_source_f16 = sources.kernels_source_f16;
pub const kernels_source_i8 = sources.kernels_source_i8;
pub const kernels_source_fused = sources.kernels_source_fused;
pub const rate_groups_kernels = sources.rate_groups_kernels;

pub const pack = @import("pack.zig");
pub const group_layout = @import("layout.zig");
pub const GroupLayout = group_layout.Layout;
pub const side_cache = @import("side_cache.zig");

pub const kernels = trellis_call.kernels;
pub const project_rows = trellis_call.project_rows;
pub const riders_gated = trellis_call.riders_gated;
pub const shared_trellis = trellis_call.shared_trellis;
pub const fold_gated = trellis_call.fold_gated;
pub const rate_groups = trellis_call.rate_groups;
pub const Ragged = types.Ragged;
pub const linear = trellis_call.linear;
pub const trunk_gemm = trellis_call.trunk_gemm;
pub const trunk = trellis_call.trunk;
pub const stq_bank = trellis_call.stq_bank;
pub const stq_embed = trellis_call.stq_embed;
pub const synth = if (build_options.test_seams) @import("synth.zig") else struct {};
pub const f32_truth = if (build_options.test_seams) @import("f32_truth.zig") else struct {};

pub const Proj = types.Proj;
pub const Bank = types.Bank;
pub const ClampMode = types.ClampMode;
pub const signedClampLimit = types.signedClampLimit;
pub const validateClampedProjection = types.validateClampedProjection;
pub const Spec = types.Spec;
pub const parseExpertQuant = types.parseExpertQuant;
pub const parseQuantBlock = types.parseQuantBlock;
pub const shardTileOrderAgrees = types.shardTileOrderAgrees;
pub const shardStampAgrees = types.shardStampAgrees;
pub const admitTopK = types.admitTopK;
pub const trellisAdmitted = types.trellisAdmitted;

pub fn dropHostArrays(side: u1) void {
    return trellis_call.call("root_dropHostArrays", .{side});
}

pub fn moe(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, verify_rows: bool) anyerror!mlx.mlx_array {
    return trellis_call.call("root_moe", .{ s, x, bank, inds, scores, dec, verify_rows });
}

pub fn moeWithShared(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, verify_rows: bool, shared: mlx.mlx_array) anyerror!mlx.mlx_array {
    return trellis_call.call("root_moeWithShared", .{ s, x, bank, inds, scores, dec, verify_rows, shared });
}

pub fn moeWithGatedShared(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, verify_rows: bool, down: mlx.mlx_array, gate: mlx.mlx_array) anyerror!mlx.mlx_array {
    return trellis_call.call("root_moeWithGatedShared", .{ s, x, bank, inds, scores, dec, verify_rows, down, gate });
}

pub fn moeClamped(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, limit: c_int) anyerror!mlx.mlx_array {
    return trellis_call.call("root_moeClamped", .{ s, x, bank, inds, scores, dec, limit });
}

pub fn moeClampedWithShared(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, limit: c_int, shared: ?mlx.mlx_array) anyerror!mlx.mlx_array {
    return trellis_call.call("root_moeClampedWithShared", .{ s, x, bank, inds, scores, dec, limit, shared });
}

pub fn moePostSiluClamped(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, limit: c_int) anyerror!mlx.mlx_array {
    return trellis_call.call("root_moePostSiluClamped", .{ s, x, bank, inds, scores, dec, limit });
}

pub fn moePostSiluClampedWithShared(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, limit: c_int, shared: ?mlx.mlx_array) anyerror!mlx.mlx_array {
    return trellis_call.call("root_moePostSiluClampedWithShared", .{ s, x, bank, inds, scores, dec, limit, shared });
}

pub fn moeRagged(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, verify_rows: bool, shared: ?mlx.mlx_array, shared_gate: ?mlx.mlx_array) anyerror!mlx.mlx_array {
    return trellis_call.call("root_moeRagged", .{ s, x, rb, inds, scores, dec, verify_rows, shared, shared_gate });
}

pub fn moeGroups(s: mlx.mlx_stream, x: mlx.mlx_array, banks: []const Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, verify_rows: bool) anyerror!mlx.mlx_array {
    return trellis_call.call("root_moeGroups", .{ s, x, banks, inds, scores, dec, verify_rows });
}
