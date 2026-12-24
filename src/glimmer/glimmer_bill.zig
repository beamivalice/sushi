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
    if (root.get("is_causal")) |ic| {
        if (ic == .bool and ic.bool) return null;
    }
    const tv = (if (dc_obj) |o| o.get("target_layer_ids") else null) orelse root.get("target_layer_ids") orelse return null;
    if (tv != .array or tv.array.items.len == 0 or tv.array.items.len > types.max_tap_layers) return null;
    var prev_lid: ?u32 = null;
    for (tv.array.items) |elem| {
        if (elem != .integer) return null;
        const lid = std.math.cast(u32, elem.integer) orelse return null;
        if (prev_lid) |p| if (lid <= p) return null;
        prev_lid = lid;
    }
    const has_mask = (if (dc_obj) |o| o.get("mask_token_id") != null else false) or root.get("mask_token_id") != null;
    if (bs < 2 or bs > types.dflash2_max_block or !has_mask) return null;

    const num_layers = getU32(root, "num_hidden_layers") orelse 5;
    const num_kv_heads = getU32(root, "num_key_value_heads") orelse getU32(root, "num_attention_heads") orelse 8;
    const head_dim = getU32(root, "head_dim") orelse 128;
    const sliding_window = getU32(root, "sliding_window") orelse 0;
    if (num_layers == 0 or num_kv_heads == 0 or head_dim < 4 or head_dim > 128 or head_dim % 4 != 0 or sliding_window == 1) return null;

    const probed = probeSafetensorsInfo(io, allocator, draft_dir) orelse return null;
    var elem_bytes: u8 = probed.elem_bytes;
    if (elem_bytes == 0) {
        const dt_str = if (root.get("dtype")) |v| (if (v == .string) v.string else null) else if (root.get("torch_dtype")) |v| (if (v == .string) v.string else null) else null;
        elem_bytes = if (dt_str) |s| (if (std.mem.eql(u8, s, "float32")) 4 else 2) else 2;
    }

    return .{
        .enabled = true,
        .num_layers = num_layers,
        .num_kv_heads = num_kv_heads,
        .head_dim = head_dim,
        .sliding_window = sliding_window,
        .block_size = bs,
        .elem_bytes = elem_bytes,
        .weight_bytes = probed.weight_bytes,
    };
}

const SafetensorsProbe = struct {
    weight_bytes: u64,
    elem_bytes: u8,
};

fn isSafeShardName(name: []const u8) bool {
    if (name.len == 0 or !std.mem.endsWith(u8, name, ".safetensors")) return false;
    if (std.mem.indexOfAny(u8, name, "/\\") != null) return false;
    if (std.mem.indexOf(u8, name, "..") != null) return false;
    return true;
}

fn probeOneShard(io: std.Io, aa: std.mem.Allocator, dir: std.Io.Dir, name: []const u8, total: *u64, elem_bytes: *u8) bool {
    const file = dir.openFile(io, name, .{}) catch return false;
    defer file.close(io);
    const hdr = safetensors.readHeaderFile(io, aa, file) catch return false;
    for (hdr.entries) |e| {
        total.* +|= e.nbytes;
        if (elem_bytes.* == 0 and (std.mem.eql(u8, e.key, "hidden_norm.weight") or std.mem.eql(u8, e.key, "encoder.output_norm_enc.weight"))) {
            elem_bytes.* = if (e.wire_dtype == .f32) 4 else 2;
        }
    }
    return true;
}

fn probeSafetensorsInfo(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) ?SafetensorsProbe {
    var total: u64 = 0;
    var elem_bytes: u8 = 0;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var dir = std.Io.Dir.cwd().openDir(io, model_dir, .{}) catch return null;
    defer dir.close(io);

    // Mirror `glimmer_dflash2.zig:loadDirTensors` exactly: single `model.safetensors` first,
    // else only the shards named in `model.safetensors.index.json` (never billing stray shards).
    if (dir.openFile(io, "model.safetensors", .{})) |file| {
        defer file.close(io);
        const hdr = safetensors.readHeaderFile(io, aa, file) catch return null;
        for (hdr.entries) |e| {
            total +|= e.nbytes;
            if (elem_bytes == 0 and (std.mem.eql(u8, e.key, "hidden_norm.weight") or std.mem.eql(u8, e.key, "encoder.output_norm_enc.weight"))) {
                elem_bytes = if (e.wire_dtype == .f32) 4 else 2;
            }
        }
        return if (total > 0) .{ .weight_bytes = total, .elem_bytes = elem_bytes } else null;
    } else |_| {}

    const raw_idx = dir.readFileAlloc(io, "model.safetensors.index.json", aa, .limited(16 << 20)) catch return null;
    var parsed = std.json.parseFromSlice(std.json.Value, aa, raw_idx, .{ .ignore_unknown_fields = true }) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const wm = parsed.value.object.get("weight_map") orelse return null;
    if (wm != .object) return null;

    var seen = std.StringHashMap(void).init(aa);
    var found_any = false;
    for (wm.object.values()) |val| {
        if (val != .string) return null;
        const fname = val.string;
        if (!isSafeShardName(fname)) return null;
        if (seen.contains(fname)) continue;
        seen.put(fname, {}) catch return null;
        found_any = true;
        if (!probeOneShard(io, aa, dir, fname, &total, &elem_bytes)) return null;
    }
    if (!found_any or total == 0) return null;
    return .{ .weight_bytes = total, .elem_bytes = elem_bytes };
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

/// Extra peak scratch when DFlash-2 drafter is attached:
/// - retained target taps (`5 * rows * hidden * 2 B`) during forward + concat/fc/norm over `<= ring_cap` rows.
pub fn dflash2ScratchBytesFor(c: *const Config, rows: u64) u64 {
    if (!c.dflash2.enabled) return 0;
    const r = @max(rows, 1);
    const h: u64 = c.hidden_size;
    const eb: u64 = if (c.dflash2.elem_bytes >= 4) 4 else 2;
    const kept_rows = @min(r, c.dflash2.ringCapacity());
    const taps_bytes = 5 *| r *| h *| 2;
    const ingest_peak = kept_rows *| (5 *| h +| 2 *| h) *| eb;
    return taps_bytes +| ingest_peak;
}

pub fn verifyLogitsRows(c: *const Config) u64 {
    return if (c.dflash2.enabled) @max(@as(u64, c.dflash2.block_size), 1) else 1;
}

/// Peak activation scratch for `rows` tokens during forward (attention & MLP sublayers are
/// scoped in separate blocks so attention temporaries free before MLP runs):
/// - residual (`h` + `h_next`): `2 * rows * hidden * 2 B`
/// - attention sublayer peak: `x_in` (`h`) + `qkvg` (`2*q_dim + 2*kv_dim`) + rotated `qk_rot`
///   (`q_dim + kv_dim`) + `attn_out` (`q_dim`) + `attn_gated` (`q_dim`) + `o_out` (`h`) + split-K
/// - MLP sublayer peak: `x_ff` (`h`) + `gate/up/swiglu` (`3*inter`) + `mlp_out` (`h`) + W4A8 act quant
/// - DFlash-2 tap retention + concat/projection scratch when `--draft-model` is active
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
    return resid +| peak_sublayer +| dflash2ScratchBytesFor(c, r);
}

pub fn logitsBytes(c: *const Config, rows: u64) u64 {
    return 2 *| @as(u64, c.vocab_size) *| @sizeOf(f32) *| @max(rows, 1);
}

pub fn ledgerTermsFor(c: *const Config, kv_bits: u64, chunk: u64, copy_cap: u64) Terms {
    const rate = globalBytesPerToken(c, kv_bits);
    // Include the 256-row global allocation floor/quantum in fixed so short requests never under-bill.
    const fixed = stateFixedBytes(c) +| rate *| 256 +| logitsBytes(c, verifyLogitsRows(c)) +| prefillScratchBytesFor(c, chunk);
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
    const v_rows = verifyLogitsRows(c);
    const fwd_rows = @max(@min(@max(chunk, 1), @max(prompt, 1)), v_rows);
    return stateBytesFor(c, kv_bits, seq) +| globalGrowthCopyBytes(c, kv_bits, seq) +| logitsBytes(c, v_rows) +| prefillScratchBytesFor(c, fwd_rows);
}

pub fn loadWarmup(config: *const ModelConfig, mtp_on: bool) ?u64 {
    const c = Config.ofPtr(config) orelse return null;
    var eff = c.*;
    if (!mtp_on) {
        eff.dflash2.enabled = false;
        eff.dflash2.weight_bytes = 0;
    }
    const kv_mode = types.GlobalKvMode.ofModelConfig(config) orelse .sym_i8_gs16;
    const kv_bits = kv_mode.toKvBits();
    return stateBytesFor(&eff, kv_bits, 16) +| logitsBytes(&eff, verifyLogitsRows(&eff)) +| prefillScratchBytesFor(&eff, 16);
}

/// Byte budget one prefill forward's transient may claim before stepping the chunk down
/// (`BillingTraits.prefill_chunk_cap`). Allows up to half of free headroom while reserving
/// `ctx_kv_bytes + 512 MiB` for KV growth and runtime safety.
pub fn prefillChunkCap(
    config: *const ModelConfig,
    ceiling: u64,
    active_mem: u64,
    ctx_kv_bytes: u64,
    hot_cache_ask: u64,
) ?u64 {
    if (Config.ofPtr(config) == null) return null;
    const free: u64 = ceiling -| (active_mem +| hot_cache_ask);
    const share_bar: u64 = free / 2;
    const safety_floor: u64 = 512 << 20;
    const ctx_bar: u64 = (free -| ctx_kv_bytes) -| safety_floor;
    return @min(share_bar, ctx_bar);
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
    // Active DFlash-2 bills multi-row verify logits and tap/concat scratch.
    try std.testing.expectEqual(@as(u64, 16), verifyLogitsRows(&c_df));
    try std.testing.expect(dflash2ScratchBytesFor(&c_df, 16) > 0);
    try std.testing.expect(prefillScratchBytesFor(&c_df, 16) > prefillScratchBytesFor(&c, 16));

    // Missing sliding_window (0) -> 4096 ring rows matching DFlash2Config.ringCapacity(); f32 elem_bytes -> 4 B.
    var c_f32 = c_df;
    c_f32.dflash2.sliding_window = 0;
    c_f32.dflash2.elem_bytes = 4;
    try std.testing.expectEqual(@as(u64, 5 * 2 * 8 * 4096 * 128 * 4), dflash2RingBytes(&c_f32));
}

test "glimmer_bill: probeDraftDir accepts symlinked safetensors, detects f32 elem_bytes, and refuses unreadable shards" {
    const io = std.testing.io;
    const al = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const hdr_json = "{\"hidden_norm.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
    var st_buf: [256]u8 = undefined;
    std.mem.writeInt(u64, st_buf[0..8], hdr_json.len, .little);
    @memcpy(st_buf[8..][0..hdr_json.len], hdr_json);
    @memset(st_buf[8 + hdr_json.len ..][0..16], 0);
    const st_bytes = st_buf[0 .. 8 + hdr_json.len + 16];

    // Write target safetensors outside draft subdir and symlink it (matches HF Hub cache layout).
    try tmp.dir.writeFile(io, .{ .sub_path = "blob.safetensors", .data = st_bytes });
    try tmp.dir.createDirPath(io, "draft");
    try tmp.dir.symLink(io, "../blob.safetensors", "draft/model.safetensors", .{});
    try tmp.dir.writeFile(io, .{
        .sub_path = "draft/config.json",
        .data = "{\"num_hidden_layers\":5,\"num_key_value_heads\":8,\"head_dim\":128,\"dflash_config\":{\"block_size\":16,\"mask_token_id\":201818,\"target_layer_ids\":[1,13,25,37,49]}}",
    });

    const draft_path = try tmp.dir.realPathFileAlloc(io, "draft", al);
    defer al.free(draft_path);
    const meta = probeDraftDir(io, al, draft_path) orelse return error.TestUnexpectedResult;
    try std.testing.expect(meta.enabled);
    try std.testing.expectEqual(@as(u64, 16), meta.weight_bytes);
    try std.testing.expectEqual(@as(u8, 4), meta.elem_bytes);
    try std.testing.expectEqual(@as(u32, 0), meta.sliding_window);
    try std.testing.expectEqual(@as(u64, 4096), meta.ringCapacity());

    // Corrupt safetensors must fail closed (null) instead of silently billing 0 B.
    try tmp.dir.writeFile(io, .{ .sub_path = "blob.safetensors", .data = "not-safetensors" });
    try std.testing.expect(probeDraftDir(io, al, draft_path) == null);
}

test "glimmer_bill: prefillChunkCap returns byte budget (warm admission + KV safety floor)" {
    const fixtures = @import("glimmer_fixtures.zig");
    const c = try Config.parseJsonText(std.testing.allocator, fixtures.config);
    var mc: ModelConfig = .{};
    c.applyToModelConfig(&mc);
    const gib: u64 = 1024 * 1024 * 1024;
    // Warm admission passes (headroom, 0, 0, 0) -> half of headroom (never a 1-row count!).
    try std.testing.expectEqual(@as(u64, 10 * gib), prefillChunkCap(&mc, 20 * gib, 0, 0, 0).?);
    // Serving check: ceiling=32G, active=16G, kv=2G -> free=16G, share=8G, ctx_bar=13.5G -> 8G.
    try std.testing.expectEqual(@as(u64, 8 * gib), prefillChunkCap(&mc, 32 * gib, 16 * gib, 2 * gib, 0).?);
    // Tight KV: ceiling=20G, active=16G, kv=3G -> free=4G, share=2G, ctx_bar=0.5G -> 512 MiB.
    try std.testing.expectEqual(@as(u64, 512 << 20), prefillChunkCap(&mc, 20 * gib, 16 * gib, 3 * gib, 0).?);
}

test "glimmer_bill: probeDraftDir honors index shards, ignores stray shards, rejects causal/oversized blocks, and bills short-prompt verify + warmup kv/mtp" {
    const io = std.testing.io;
    const al = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const makeSt = struct {
        fn build(hdr_json: []const u8, payload_len: usize, buf: []u8) []const u8 {
            std.mem.writeInt(u64, buf[0..8], hdr_json.len, .little);
            @memcpy(buf[8..][0..hdr_json.len], hdr_json);
            @memset(buf[8 + hdr_json.len ..][0..payload_len], 0);
            return buf[0 .. 8 + hdr_json.len + payload_len];
        }
    }.build;

    var st1: [256]u8 = undefined;
    var st2: [256]u8 = undefined;
    const shard1 = makeSt("{\"hidden_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}", 8, &st1);
    const stray = makeSt("{\"stray.weight\":{\"dtype\":\"BF16\",\"shape\":[64],\"data_offsets\":[0,128]}}", 128, &st2);

    // 1. Indexed draft dir with stray shard must bill ONLY indexed shards (8 B, not 136 B).
    try tmp.dir.createDirPath(io, "indexed");
    try tmp.dir.writeFile(io, .{ .sub_path = "indexed/model-00001-of-00001.safetensors", .data = shard1 });
    try tmp.dir.writeFile(io, .{ .sub_path = "indexed/stray.safetensors", .data = stray });
    try tmp.dir.writeFile(io, .{
        .sub_path = "indexed/model.safetensors.index.json",
        .data = "{\"weight_map\":{\"hidden_norm.weight\":\"model-00001-of-00001.safetensors\"}}",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "indexed/config.json",
        .data = "{\"num_hidden_layers\":5,\"num_key_value_heads\":8,\"head_dim\":128,\"sliding_window\":2048,\"dflash_config\":{\"block_size\":16,\"mask_token_id\":201818,\"target_layer_ids\":[1,13,25,37,49]}}",
    });
    const indexed_path = try tmp.dir.realPathFileAlloc(io, "indexed", al);
    defer al.free(indexed_path);
    const idx_meta = probeDraftDir(io, al, indexed_path) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 8), idx_meta.weight_bytes);

    // 2. Unindexed non-standard filename (which loadDirTensors cannot load) must fail closed (null).
    try tmp.dir.createDirPath(io, "unindexed");
    try tmp.dir.writeFile(io, .{ .sub_path = "unindexed/custom.safetensors", .data = shard1 });
    try tmp.dir.writeFile(io, .{
        .sub_path = "unindexed/config.json",
        .data = "{\"num_hidden_layers\":5,\"num_key_value_heads\":8,\"head_dim\":128,\"sliding_window\":2048,\"dflash_config\":{\"block_size\":16,\"mask_token_id\":201818,\"target_layer_ids\":[1,13,25,37,49]}}",
    });
    const unindexed_path = try tmp.dir.realPathFileAlloc(io, "unindexed", al);
    defer al.free(unindexed_path);
    try std.testing.expect(probeDraftDir(io, al, unindexed_path) == null);

    // 3. Causal config or block_size > 16 must fail closed (null).
    try tmp.dir.writeFile(io, .{
        .sub_path = "indexed/config.json",
        .data = "{\"is_causal\":true,\"num_hidden_layers\":5,\"num_key_value_heads\":8,\"head_dim\":128,\"dflash_config\":{\"block_size\":16,\"mask_token_id\":201818,\"target_layer_ids\":[1]}}",
    });
    try std.testing.expect(probeDraftDir(io, al, indexed_path) == null);

    try tmp.dir.writeFile(io, .{
        .sub_path = "indexed/config.json",
        .data = "{\"num_hidden_layers\":5,\"num_key_value_heads\":8,\"head_dim\":128,\"dflash_config\":{\"block_size\":32,\"mask_token_id\":201818,\"target_layer_ids\":[1]}}",
    });
    try std.testing.expect(probeDraftDir(io, al, indexed_path) == null);

    // 4. Short prompt (< block_size) with DFlash-2 enabled must bill verifyBlock's block_size rows;
    //    loadWarmup must honor both mtp_on=false and configured BF16 (--kv-quant 16).
    const fixtures = @import("glimmer_fixtures.zig");
    var c = try Config.parseJsonText(al, fixtures.config);
    c.dflash2.enabled = true;
    c.dflash2.block_size = 16;
    var mc: ModelConfig = .{};
    c.applyToModelConfig(&mc);
    const req_short = requestBill(&mc, 4, 32, 8, 4096, .{}).?;
    const want_short = stateBytesFor(&c, 8, 36) +| globalGrowthCopyBytes(&c, 8, 36) +| logitsBytes(&c, 16) +| prefillScratchBytesFor(&c, 16);
    try std.testing.expectEqual(want_short, req_short);

    const wu_mtp_i8 = loadWarmup(&mc, true).?;
    const wu_nomtp_i8 = loadWarmup(&mc, false).?;
    try std.testing.expect(wu_mtp_i8 > wu_nomtp_i8);
    mc.overrides.kv_quant = .dense;
    const wu_nomtp_bf16 = loadWarmup(&mc, false).?;
    try std.testing.expect(wu_nomtp_bf16 > wu_nomtp_i8);
}
