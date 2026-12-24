//! Strictly MLX-free static D97 memory billing for Muse-Glimmer-1.5:
//! - 39 SWA-2048 layers in BF16 fixed ring buffers (`78.00 MiB` steady-state, `97.50 MiB` w/ 512 slack)
//! - 13 Global NoPE layers in `sym_i8_gs16` (`7,488 B/tok`), BF16 (`13,312 B/tok`), or `kv4` (`3,744 B/tok`)
//! - Optional DFlash-2 drafter weights + `40.31 MiB` (`42,270,720 B`) BF16 KV ring per request
//! - Exact activation & logits scratch bills, zero hidden multipliers.
const std = @import("std");
const cfg = @import("glimmer_config.zig");
const types = @import("glimmer_types.zig");
const ModelConfig = @import("../model.zig").ModelConfig;
const ledger = @import("../billing/ledger.zig");
const safetensors = @import("../safetensors.zig");

pub const Config = cfg.Config;
pub const Terms = ledger.RequestTerms;
pub const WarmPrefix = ledger.WarmPrefix;

/// Steady-state SWA BF16 KV bytes across all sliding layers (`sliding_window` rows):
/// 39 * 2(KV) * 2(H_kv) * 128(D) * 2(BF16) * 2048 = 81,788,928 B = 78.00 MiB.
pub fn swaSteadyBytes(c: *const Config) u64 {
    const row_b: u64 = 2 *| @as(u64, c.num_key_value_heads) *| @as(u64, c.head_dim) *| 2;
    return @as(u64, c.num_sliding_layers) *| row_b *| @as(u64, c.sliding_window);
}

/// Allocated SWA BF16 ring-buffer bytes including `swa_chunk_slack` (`2048 + 512 = 2560` rows):
/// 39 * 1024 * 2560 = 102,236,160 B = 97.50 MiB.
pub fn swaRingBytes(c: *const Config) u64 {
    const row_b: u64 = 2 *| @as(u64, c.num_key_value_heads) *| @as(u64, c.head_dim) *| 2;
    return @as(u64, c.num_sliding_layers) *| row_b *| @as(u64, c.swaRingCapacity());
}

/// Global NoPE KV bytes per token across all `num_full_layers` for `kv_bits` (`8` = sym_i8_gs16 -> 7,488 B/tok,
/// `0`/`16` = BF16 -> 13,312 B/tok, `4` = kv4 affine gs=64 -> 3,744 B/tok).
pub fn globalBytesPerToken(c: *const Config, kv_bits: u64) u64 {
    const mode = types.GlobalKvMode.fromBits(kv_bits);
    const row_b: u64 = mode.rowBytes(c.num_key_value_heads, c.head_dim);
    return @as(u64, c.num_full_layers) *| row_b;
}

pub fn kvBytesPerToken(c: *const Config, kv_bits: u64) u64 {
    return globalBytesPerToken(c, kv_bits);
}

/// Per-request DFlash-2 BF16 KV ring bytes (`5 * 2 * 8 * 2064 * 128 * 2 = 42,270,720 B = 40.31 MiB`).
pub fn dflash2RingBytes(c: *const Config) u64 {
    return c.dflash2.kvRingBytes();
}

/// Resident DFlash-2 drafter weight bytes when `--draft-model` is active, else 0.
pub fn dflash2WeightBytes(c: *const Config) u64 {
    return if (c.dflash2.enabled) c.dflash2.weight_bytes else 0;
}

/// Pure-host header-only probe of a DFlash-2 `--draft-model` directory (BF16 `-assistant` or
/// QAD INT4 `-INT4-assistant`): parses `config.json` and sums safetensors tensor byte sizes
/// without mapping or loading GPU buffers.
pub fn probeDraftDir(io: std.Io, allocator: std.mem.Allocator, draft_dir: []const u8) ?types.DFlash2Meta {
    var dir = std.Io.Dir.cwd().openDir(io, draft_dir, .{}) catch return null;
    defer dir.close(io);
    const raw = dir.readFileAlloc(io, "config.json", allocator, .limited(1 << 20)) catch return null;
    defer allocator.free(raw);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{ .ignore_unknown_fields = true }) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const root = parsed.value.object;
    const dc_obj: ?std.json.ObjectMap = if (root.get("dflash_config")) |dc| (if (dc == .object) dc.object else null) else null;

    const getU32 = struct {
        fn get(o: std.json.ObjectMap, k: []const u8) ?u32 {
            const v = o.get(k) orelse return null;
            return if (v == .integer) std.math.cast(u32, v.integer) else null;
        }
    }.get;

    const bs = (if (dc_obj) |o| getU32(o, "block_size") else null) orelse getU32(root, "block_size") orelse return null;
    const has_mask = (if (dc_obj) |o| o.get("mask_token_id") != null else false) or root.get("mask_token_id") != null;
    const has_taps = (if (dc_obj) |o| o.get("target_layer_ids") != null else false) or root.get("target_layer_ids") != null;
    if (bs < 2 or !has_mask or !has_taps) return null;

    var meta: types.DFlash2Meta = .{
        .enabled = true,
        .num_layers = getU32(root, "num_hidden_layers") orelse 5,
        .num_kv_heads = getU32(root, "num_key_value_heads") orelse getU32(root, "num_attention_heads") orelse 8,
        .head_dim = getU32(root, "head_dim") orelse 128,
        .sliding_window = getU32(root, "sliding_window") orelse 2048,
        .block_size = bs,
        .weight_bytes = probeSafetensorsBytes(io, allocator, draft_dir),
    };
    _ = &meta;
    return meta;
}

fn probeSafetensorsBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) u64 {
    var total: u64 = 0;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var dir = std.Io.Dir.cwd().openDir(io, model_dir, .{ .iterate = true }) catch return 0;
    defer dir.close(io);
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        const file = dir.openFile(io, entry.name, .{}) catch continue;
        defer file.close(io);
        const hdr = safetensors.readHeaderFile(io, aa, file) catch continue;
        for (hdr.entries) |e| total +|= e.nbytes;
    }
    return total;
}

pub fn stateFixedBytes(c: *const Config) u64 {
    return swaRingBytes(c) +| dflash2RingBytes(c);
}

pub fn allocatedGlobalRows(seq: u64) u64 {
    const min_rows: u64 = 256;
    if (seq <= min_rows) return min_rows;
    return ((seq + 255) / 256) * 256;
}

/// Peak extra bytes during one-layer-at-a-time global KV growth copy.
pub fn globalGrowthCopyBytes(c: *const Config, kv_bits: u64, seq: u64) u64 {
    if (c.num_full_layers == 0) return 0;
    const mode = types.GlobalKvMode.fromBits(kv_bits);
    const layer_row_b: u64 = mode.rowBytes(c.num_key_value_heads, c.head_dim);
    return layer_row_b *| allocatedGlobalRows(seq);
}

pub fn stateBytesFor(c: *const Config, kv_bits: u64, seq: u64) u64 {
    return stateFixedBytes(c) +| globalBytesPerToken(c, kv_bits) *| allocatedGlobalRows(seq);
}

/// Peak activation scratch for `rows` tokens during forward (attention & MLP sublayers are
/// scoped in separate blocks so attention temporaries free before MLP runs):
/// - residual (`h` + `h_next`): `2 * rows * hidden * 2 B`
/// - attention sublayer peak: `x_in` (`h`) + `qkvg` (`2*q_dim + 2*kv_dim`) + rotated `qk_rot`
///   (`q_dim + kv_dim`) + `attn_out` (`q_dim`) + `attn_gated` (`q_dim`) + `o_out` (`h`) + split-K
/// - MLP sublayer peak: `x_ff` (`h`) + `gate/up/swiglu` (`3*inter`) + `mlp_out` (`h`) + W4A8 act quant
pub fn prefillScratchBytesFor(c: *const Config, rows: u64) u64 {
    const r = @max(rows, 1);
    const h: u64 = c.hidden_size;
    const inter: u64 = c.intermediate_size;
    const q_dim: u64 = @as(u64, c.num_attention_heads) *| @as(u64, c.head_dim);
    const kv_dim: u64 = @as(u64, c.num_key_value_heads) *| @as(u64, c.head_dim);

    const resid = 2 *| r *| h *| 2;
    const attn_proj = r *| (5 *| q_dim +| 3 *| kv_dim +| 2 *| h) *| 2;
    const mlp_act = r *| (3 *| inter +| 2 *| h) *| 2;
    const w4a8_act = r *| (inter +| 4 *| (inter / 256) +| 16);
    const split_k_rows = @min(r, 16);
    const split_k = split_k_rows *| @as(u64, c.num_attention_heads) *| 16 *| (@as(u64, c.head_dim) +| 2) *| 4;
    const peak_sublayer = @max(attn_proj +| split_k, mlp_act +| w4a8_act);
    return resid +| peak_sublayer;
}

pub fn logitsBytes(c: *const Config, rows: u64) u64 {
    return 2 *| @as(u64, c.vocab_size) *| @sizeOf(f32) *| @max(rows, 1);
}

pub fn ledgerTermsFor(c: *const Config, kv_bits: u64, chunk: u64, copy_cap: u64) Terms {
    const rate = globalBytesPerToken(c, kv_bits);
    // Include the 256-row global allocation floor/quantum in fixed so short requests never under-bill.
    const fixed = stateFixedBytes(c) +| rate *| 256 +| logitsBytes(c, 1) +| prefillScratchBytesFor(c, chunk);
    return .{
        .per_token = rate,
        .fixed = fixed,
        .copy_cap = copy_cap,
    };
}

pub fn ledgerTerms(config: *const ModelConfig, kv_bits: u64, chunk: u64) ?Terms {
    const c = Config.ofPtr(config) orelse return null;
    return ledgerTermsFor(c, kv_bits, @max(chunk, 1), 0);
}

pub fn requestBill(config: *const ModelConfig, prompt: u64, max_tokens: u32, kv_bits: u64, chunk: u64, _: WarmPrefix) ?u64 {
    const c = Config.ofPtr(config) orelse return null;
    const seq = prompt +| @as(u64, max_tokens);
    const fwd_rows = @min(@max(chunk, 1), @max(prompt, 1));
    return stateBytesFor(c, kv_bits, seq) +| globalGrowthCopyBytes(c, kv_bits, seq) +| logitsBytes(c, 1) +| prefillScratchBytesFor(c, fwd_rows);
}

pub fn loadWarmup(config: *const ModelConfig, _: bool) ?u64 {
    const c = Config.ofPtr(config) orelse return null;
    return stateBytesFor(c, 8, 16) +| logitsBytes(c, 1) +| prefillScratchBytesFor(c, 16);
}

pub fn prefillChunkCap(config: *const ModelConfig, free_bytes: u64, kv_bits: u64, seq: u64, requested_chunk: u64) ?u64 {
    const c = Config.ofPtr(config) orelse return null;
    const state = stateBytesFor(c, kv_bits, seq) +| logitsBytes(c, 1);
    if (free_bytes <= state) return 1;
    const room = free_bytes - state;
    const max_c = @min(@max(requested_chunk, 1), @as(u64, cfg.widest_chunk));
    var lo: u64 = 1;
    var hi: u64 = max_c;
    while (lo < hi) {
        const mid = lo + (hi - lo + 1) / 2;
        if (prefillScratchBytesFor(c, mid) <= room) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

pub fn diskTokenBytes(config: *const ModelConfig, kv_bits: u64) ?u64 {
    const c = Config.ofPtr(config) orelse return null;
    return globalBytesPerToken(c, kv_bits);
}

test "glimmer_bill: exact SWA-2048 BF16 (78 MiB) and Global sym_i8_gs16 (7,488 B/tok) byte math" {
    const fixtures = @import("glimmer_fixtures.zig");
    const c = try Config.parseJsonText(std.testing.allocator, fixtures.config);

    // 39 SWA layers * 2(KV) * 2(H_kv) * 128(D) * 2 B * 2048 = 78.00 MiB exact.
    try std.testing.expectEqual(@as(u64, 78 * 1024 * 1024), swaSteadyBytes(&c));
    // With 512 slack (2560 rows) = 97.50 MiB exact.
    try std.testing.expectEqual(@as(u64, 97 * 1024 * 1024 + 512 * 1024), swaRingBytes(&c));

    // 13 Global NoPE layers:
    try std.testing.expectEqual(@as(u64, 7488), globalBytesPerToken(&c, 8));
    try std.testing.expectEqual(@as(u64, 13312), globalBytesPerToken(&c, 16));
    try std.testing.expectEqual(@as(u64, 13312), globalBytesPerToken(&c, 0));
    try std.testing.expectEqual(@as(u64, 3744), globalBytesPerToken(&c, 4));

    // 256K context at sym_i8_gs16 + BF16 SWA steady state ~1.90 GiB (< 2.0 GiB).
    const kv_256k = swaSteadyBytes(&c) + globalBytesPerToken(&c, 8) * 262_144;
    try std.testing.expect(kv_256k > 1900 * 1024 * 1024 and kv_256k < 2060 * 1024 * 1024);

    // Monotonic prefill scratch.
    var prev: u64 = 0;
    for ([_]u64{ 1, 8, 32, 128, 512, 2048, 4096 }) |r| {
        const s = prefillScratchBytesFor(&c, r);
        try std.testing.expect(s >= prev);
        prev = s;
    }

    // DFlash-2 drafter KV ring: 5 * 2 * 8 * (2048 + 16) * 128 * 2 = 42,270,720 B = 40.3125 MiB exact!
    var c_df = c;
    try std.testing.expectEqual(@as(u64, 0), dflash2RingBytes(&c_df));
    c_df.dflash2.enabled = true;
    c_df.dflash2.weight_bytes = 2_400_000_000;
    try std.testing.expectEqual(@as(u64, 42_270_720), dflash2RingBytes(&c_df));
    try std.testing.expectEqual(@as(u64, 2_400_000_000), dflash2WeightBytes(&c_df));
    try std.testing.expectEqual(swaRingBytes(&c) + 42_270_720, stateFixedBytes(&c_df));
}
