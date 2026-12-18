const std = @import("std");
const cfg = @import("mistral5_config.zig");
const Config = cfg.Config;
const DsaConfig = cfg.DsaConfig;

const CheckpointCatalog = @import("../checkpoint_catalog.zig").CheckpointCatalog;

pub fn isPair1(c: *const Config) bool {
    return c.pack != null and c.pack.?.expert_format == .pair1;
}

/// The draft sign bits and row means live in separate pool buffers for the model lifetime.
pub fn draftTableBytes(c: *const Config) u64 {
    const pack = c.pack orelse return 0;
    if (c.mtp == null or pack.output_codec == .bf16) return 0;
    const draft = @import("mistral5_shortlist.zig");
    if (!draft.coarseGeometry(c.vocab_size, c.dim)) return 0;
    const poolBytes = @import("../tensor/pool_class.zig").poolBytes;
    const rows: u64 = c.vocab_size;
    return poolBytes(rows * c.dim / 8) + poolBytes(rows * 2);
}

fn isWidenedKey(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".read_logit") or
        std.mem.endsWith(u8, name, ".write_logit") or
        std.mem.endsWith(u8, name, ".retention_logit") or
        std.mem.endsWith(u8, name, ".A_log") or
        std.mem.endsWith(u8, name, ".dt_bias");
}

pub fn heldTensorBytes(catalog: *const CheckpointCatalog, entry: *const @import("../checkpoint_catalog.zig").TensorEntry, c: *const Config) u64 {
    const k = entry.name;
    if (c.pack != null) if (std.mem.indexOf(u8, k, ".experts.")) |at| {
        // A probe can mix PAIR1 groups with whole MXFP4 banks. Only the
        // expert_h entry charges the expanded ragged bank and its tables.
        const field = k[at + ".experts.".len ..];
        if (isPair1(c) and (std.mem.eql(u8, field, "pair1_meta") or std.mem.startsWith(u8, field, "g"))) return entry.nbytes;
        return @import("../expert_store.zig").mxfp4RaggedResidentBytes(catalog, entry);
    };
    if (isWidenedKey(k) and entry.wire_dtype == .bf16) return entry.nbytes * 2;
    if (c.fp8_trunk) {
        if (std.mem.endsWith(u8, k, ".qscale_weight") and entry.wire_dtype == .f32) return entry.nbytes / 4;
        if (std.mem.endsWith(u8, k, ".weight") and entry.wire_dtype == .bf16) {
            var qbuf: [256]u8 = undefined;
            const stem = k[0 .. k.len - "weight".len];
            if (std.fmt.bufPrint(&qbuf, "{s}qscale_weight", .{stem})) |qkey| {
                if (catalog.hasWeight(qkey)) return entry.nbytes / 2;
            } else |_| {}
        }
    }
    return entry.nbytes;
}

const ModelConfig = @import("../model.zig").ModelConfig;
pub const Terms = @import("../billing/ledger.zig").RequestTerms;
pub const max_verify_rows: u64 = @import("mistral5_drafter.zig").Hooks.max_verify_rows;

/// FP8 rows carry one f32 scale per 128 elements, independently for K, V and the index key.
fn rowBytes(width: u64) u64 {
    return width +| ((width +| 127) / 128) *| 4;
}

/// K+V payload per token for one sparse MQA layer: FP8 (528 B) or BF16 (1024 B) at head_dim=256.
pub fn kvEntryBytes(c: *const Config, fp8_kv: bool) u64 {
    const n_kv: u64 = c.n_kv_heads;
    return if (fp8_kv)
        2 *| n_kv *| rowBytes(c.head_dim)
    else
        2 *| n_kv *| @as(u64, c.head_dim) *| 2;
}

/// Indexer key payload per token: FP8 (132 B) or BF16 (256 B) at dsa.head_dim=128.
pub fn indexEntryBytes(d: DsaConfig) u64 {
    return if (d.fp8_indexer) rowBytes(d.head_dim) else @as(u64, d.head_dim) *| 2;
}

pub fn kvRowBytes(c: *const Config, _: u64) u64 {
    return kvEntryBytes(c, c.dsa.fp8_kv_cache) +| indexEntryBytes(c.dsa);
}

pub fn kvBytesPerToken(c: *const Config) u64 {
    return kvRowBytes(c, 8) *| c.num_dsa_blocks;
}

/// Q appears once per token. Each Householder update has its own K and V channels.
pub fn gdpStateBytes(c: *const Config) u64 {
    const g = c.gdp;
    const qk = @as(u64, g.n_qk_heads) * g.qk_head_dim;
    const v = @as(u64, g.n_v_heads) * g.v_head_dim;
    const recurrent = v *| g.qk_head_dim;
    const channels = qk +| @as(u64, g.num_householder) *| (qk +| v);
    const history = channels *| (g.conv_kernel_size -| 1);
    return (recurrent +| history) *| @sizeOf(f32) *| c.num_gdp_blocks;
}

/// Replay verify keeps one post-state, `(rows + 1)` conv histories, and `rows` compact inputs.
pub fn gdpVerifyBytes(c: *const Config, rows: u64) u64 {
    const g = c.gdp;
    const qk = @as(u64, g.n_qk_heads) * g.qk_head_dim;
    const v = @as(u64, g.n_v_heads) * g.v_head_dim;
    const recurrent = v *| g.qk_head_dim;
    const channels = qk +| @as(u64, g.num_householder) *| (qk +| v);
    const history = channels *| (g.conv_kernel_size -| 1);
    const gates = @as(u64, g.n_v_heads) *| (1 +| g.num_householder);
    const f32_elems = recurrent +| (rows +| 1) *| history +| rows *| channels;
    return (f32_elems *| @sizeOf(f32) +| rows *| gates *| @sizeOf(u16)) *| c.num_gdp_blocks;
}

pub fn stateBytesPerToken(c: *const Config, _: u64) u64 {
    return kvBytesPerToken(c);
}

pub fn stateFixedBytes(c: *const Config, _: u64) u64 {
    return gdpStateBytes(c);
}

pub fn stateBytes(c: *const Config, kv_bits: u64, rows: u64) u64 {
    return stateFixedBytes(c, kv_bits) +| stateBytesPerToken(c, kv_bits) *| rows;
}

/// MTP head stores KV at `head.dsa.fp8_kv_cache` precision (BF16 = 1024 B/tok on Nano & Flash)
/// plus the indexer key row (`head.dsa.fp8_indexer` -> 132 B/tok). Draft depth reuses one layer.
pub fn drafterBytesPerToken(c: *const Config) u64 {
    const head = c.mtp orelse return 0;
    return (kvEntryBytes(c, head.dsa.fp8_kv_cache) +| indexEntryBytes(head.dsa)) *| head.n_layers;
}

pub fn logitsBytes(c: *const Config, rows: u64) u64 {
    return 2 *| @as(u64, c.vocab_size) *| @sizeOf(f32) *| @max(1, rows);
}

pub fn ledgerTermsFor(c: *const Config, kv_bits: u64, joined: u64, copy_cap: u64) Terms {
    return ledgerTermsForWithMtp(c, kv_bits, joined, copy_cap, false);
}

pub fn ledgerTermsForWithMtp(c: *const Config, kv_bits: u64, _: u64, copy_cap: u64, mtp_on: bool) Terms {
    const active = mtp_on and c.mtp != null;
    const rows: u64 = if (active) max_verify_rows else 1;
    const rate = stateBytesPerToken(c, kv_bits) +| if (active) drafterBytesPerToken(c) else 0;
    const hidden = @as(u64, c.dim) *| @sizeOf(f32);
    const rollback = if (active) gdpVerifyBytes(c, rows) +| rate *| (rows - 1) +| (rows + 1) *| hidden else 0;
    return .{
        .per_token = rate,
        .fixed = stateFixedBytes(c, kv_bits) +| logitsBytes(c, rows) +| rows *| hidden +| rollback,
        .copy_cap = copy_cap,
    };
}

/// Transient GPU activation scratch for one prefill chunk of `chunk` rows
/// (wide residual streams + embeddings + worst single-block peak across GDP, MoE, dense FFN, and DSA).
pub fn prefillScratchBytes(c: *const Config, chunk: u64) u64 {
    if (chunk == 0) return 0;
    const streams = chunk *| c.wide_res.num_streams *| c.dim *| @sizeOf(f32);
    const emb = chunk *| c.dim *| 6;
    const g = c.gdp;
    const qk: u64 = @as(u64, g.n_qk_heads) *| g.qk_head_dim;
    const v: u64 = @as(u64, g.n_v_heads) *| g.v_head_dim;
    const ch = qk +| @as(u64, g.num_householder) *| (qk +| v);
    const proj = ch +| v;
    const gdp_peak = chunk *| (proj *| 4 +| ch *| 4 +| v *| 8);
    const h: u64 = if (isPair1(c)) std.mem.alignForward(u64, c.moe.expert_hidden_dim, 128) else c.moe.expert_hidden_dim;
    const l: u64 = c.moe.latent_dim;
    // PAIR1 reuses the FP32 up-projection in place for the hidden transform, keeping at most
    // one FP32 hidden buffer, one FP32 latent buffer, and per-route order/windows/desc (<= 8 u32)
    // live simultaneously (which also dominates the hybrid MXFP4 scratch h + 4*l).
    const routed = if (isPair1(c)) (h +| l) *| @sizeOf(f32) +| @sizeOf(u32) * 8 else h +| l *| 4;
    const moe_peak = chunk *| (@as(u64, c.moe.top_k) *| routed +|
        @as(u64, c.moe.num_shared_experts) *| c.moe.expert_hidden_dim *| 4);
    const dense_peak = chunk *| c.hidden_dim *| 6;
    const dsa_peak = chunk *| (@as(u64, c.n_heads) *| c.head_dim *| 6 +| (@as(u64, c.dsa.topk) +| chunk) *| 4);
    const block_peak = @max(@max(gdp_peak, moe_peak), @max(dense_peak, dsa_peak));
    const raw = streams +| emb +| block_peak;
    return raw +| raw / 4;
}

// Each slot pays for its own share of the joined activations, even on a short cache hit.
fn scratchRows(c: *const Config, prefill: u64, mtp: bool) u64 {
    return @max(prefill, if (mtp and c.mtp != null) max_verify_rows else 1);
}

pub fn ledgerTerms(config: *const ModelConfig, kv_bits: u64, chunk: u64) ?Terms {
    const c = config.mistral5 orelse return null;
    var t = ledgerTermsForWithMtp(&c, kv_bits, 1, 0, config.stream_mtp_head);
    t.fixed +|= prefillScratchBytes(&c, scratchRows(&c, chunk, config.stream_mtp_head));
    return t;
}

pub fn requestBill(config: *const ModelConfig, seq: u64, max_tokens: u32, kv_bits: u64, chunk: u64, warm: @import("../billing/policy.zig").WarmPrefix) ?u64 {
    const c = config.mistral5 orelse return null;
    const mtp = config.stream_mtp_head or warm.mtp_on;
    const t = ledgerTermsForWithMtp(&c, kv_bits, 1, 0, mtp);
    const total = seq +| max_tokens;
    const fwd = @min(chunk, total -| warm.matched_tokens);
    return t.at(total) +| prefillScratchBytes(&c, scratchRows(&c, fwd, mtp));
}

pub fn loadWarmup(config: *const ModelConfig, _: bool) ?u64 {
    const c = config.mistral5 orelse return null;
    return gdpStateBytes(&c) +| prefillScratchBytes(&c, 512);
}

pub fn diskTokenBytes(config: *const ModelConfig, kv_bits: u64) ?u64 {
    const c = config.mistral5 orelse return null;
    return stateBytesPerToken(&c, kv_bits) +| if (config.stream_mtp_head) drafterBytesPerToken(&c) else 0;
}

const fixtures = @import("mistral5_fixtures.zig");

test "mistral5 Nano GDP history and DSA token cost" {
    var c = try Config.parseParamsJson(std.testing.allocator, fixtures.config);
    defer c.deinit(std.testing.allocator);
    try std.testing.expectEqual(5280, kvBytesPerToken(&c));
    try std.testing.expectEqual(31653888, gdpStateBytes(&c));
    try std.testing.expectEqual(31653888 + 5280 * 1048576, stateBytes(&c, 8, 1048576));
    try std.testing.expectEqual(std.math.maxInt(u64), stateBytes(&c, 8, std.math.maxInt(u64)));
}

test "mistral5 Flash-422B GDP history, DSA token cost, and MTP BF16 KV billing" {
    var c = try Config.parseParamsJson(std.testing.allocator, fixtures.flash_config);
    defer c.deinit(std.testing.allocator);
    try std.testing.expectEqual(660, kvRowBytes(&c, 8));
    try std.testing.expectEqual(12 * 660, kvBytesPerToken(&c));
    try std.testing.expectEqual(40 * (40 * 64 * 128 + 3 * (40 * 128 + 3 * (40 * 128 + 40 * 64))) * 4, gdpStateBytes(&c));
    try std.testing.expectEqual(65945600, gdpStateBytes(&c));
    try std.testing.expectEqual(1024 + 132, drafterBytesPerToken(&c));
    const base = ledgerTermsFor(&c, 8, 1, 0);
    const spec = ledgerTermsForWithMtp(&c, 8, 32, 4096, true);
    try std.testing.expectEqual(7920, base.per_token);
    try std.testing.expectEqual(7920 + 1156, spec.per_token);
    try std.testing.expectEqual(spec.fixed + 4096 + 7 * 9076, spec.at(7));
}

test "mistral5 one shared draft layer and fixed GDP history" {
    var c = try Config.parseParamsJson(std.testing.allocator, fixtures.config);
    defer c.deinit(std.testing.allocator);
    try std.testing.expectEqual(1156, drafterBytesPerToken(&c));
    c.mtp.?.dsa.fp8_kv_cache = true;
    try std.testing.expectEqual(660, drafterBytesPerToken(&c));
    c.mtp = null;
    try std.testing.expectEqual(0, drafterBytesPerToken(&c));
    c.gdp.conv_kernel_size = 1;
    try std.testing.expectEqual(32 * 24 * 128 * 64 * 4, gdpStateBytes(&c));
    c.gdp.conv_kernel_size = 4;
    c.gdp.num_householder = 1;
    try std.testing.expectEqual(32 * (24 * 128 * 64 + 3 * (3072 + 3072 + 1536)) * 4, gdpStateBytes(&c));
    c.num_gdp_blocks = 0;
    try std.testing.expectEqual(0, stateFixedBytes(&c, 8));
    c.num_dsa_blocks = 0;
    try std.testing.expectEqual(0, kvBytesPerToken(&c));
}

test "mistral5 ledger charges one MTP row per token and a bounded copy" {
    var c = try Config.parseParamsJson(std.testing.allocator, fixtures.config);
    defer c.deinit(std.testing.allocator);
    const base = ledgerTermsFor(&c, 8, 1, 0);
    const spec = ledgerTermsForWithMtp(&c, 8, 32, 4096, true);
    try std.testing.expectEqual(5280, base.per_token);
    try std.testing.expectEqual(6436, spec.per_token);
    try std.testing.expectEqual(spec.fixed + 4096 + 7 * 6436, spec.at(7));
    const hidden = @as(u64, c.dim) * @sizeOf(f32);
    const rollback = gdpVerifyBytes(&c, max_verify_rows) + (max_verify_rows - 1) * spec.per_token + (max_verify_rows + 1) * hidden;
    try std.testing.expectEqual(stateFixedBytes(&c, 8) + logitsBytes(&c, max_verify_rows) + max_verify_rows * hidden + rollback, spec.fixed);
    c.mtp = null;
    try std.testing.expectEqualDeep(base, ledgerTermsForWithMtp(&c, 8, 32, 0, true));
}

test "mistral5 joined decode bills each request for its own maximum width" {
    var config: ModelConfig = .{ .model_type = "mistral5", .mistral5 = try Config.parseParamsJson(std.testing.allocator, fixtures.config) };
    defer config.mistral5.?.deinit(std.testing.allocator);
    for ([_]bool{ false, true }) |mtp_on| {
        config.stream_mtp_head = mtp_on;
        const one = ledgerTerms(&config, 8, 1).?;
        const c = &config.mistral5.?;
        const width: u64 = if (mtp_on) max_verify_rows else 1;
        const base = ledgerTermsForWithMtp(c, 8, 1, 0, mtp_on);
        try std.testing.expectEqual(base.fixed + prefillScratchBytes(c, width), one.fixed);
        for ([_]u32{ 1, 4, 8, 16 }) |n| {
            config.max_concurrent = @intCast(n);
            try std.testing.expectEqualDeep(one, ledgerTerms(&config, 8, 1).?);
            try std.testing.expectEqual(one.at(20), requestBill(&config, 19, 1, 8, 1, .{}).?);
        }
    }
}

test "mistral5 replay storage charges one post-state and compact per-row buffers" {
    inline for (.{ fixtures.config, fixtures.flash_config }, .{ 24, 40 }, .{ 32, 40 }) |json, heads, layers| {
        var c = try Config.parseParamsJson(std.testing.allocator, json);
        defer c.deinit(std.testing.allocator);
        for ([_]u64{ 1, max_verify_rows }) |rows| {
            const post = heads * 64 * 128 * @sizeOf(f32);
            const histories = (rows + 1) * 3 * heads * 704 * @sizeOf(f32);
            const inputs = rows * heads * (704 * @sizeOf(f32) + 4 * @sizeOf(u16));
            try std.testing.expectEqual(layers * (post + histories + inputs), gdpVerifyBytes(&c, rows));
        }
        try std.testing.expectEqual(std.math.maxInt(u64), gdpVerifyBytes(&c, std.math.maxInt(u64)));
    }
}

test "M5 hybrid probe charges ragged resident streams and PAIR1 payload separately" {
    const t = std.testing;
    var c = try Config.parseParamsJson(t.allocator, fixtures.config);
    defer c.deinit(t.allocator);
    c.pack = .{ .expert_format = .pair1, .hybrid_probe = true };
    var cat = CheckpointCatalog{
        .arena = .init(t.allocator),
        .dir_path = "",
        .shards = &.{.{ .name = "bank", .file_size = 12, .data_start = 0, .meta = &.{}, .tensor_count = 3 }},
        .tensors = &.{
            .{ .name = "layers.5.experts.expert_h", .shard_idx = 0, .nbytes = 4, .wire_dtype = .u32, .dtype = .uint32, .file_offset = 0, .rel_offset = 0 },
            .{ .name = "layers.5.experts.0.w1.weight", .shard_idx = 0, .nbytes = 0, .wire_dtype = .u8, .dtype = .uint8, .shape = .{ 0, 64, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .file_offset = 0, .rel_offset = 0 },
            .{ .name = "layers.5.experts.0.w2.weight", .shard_idx = 0, .nbytes = 0, .wire_dtype = .u8, .dtype = .uint8, .shape = .{ 128, 0, 0, 0, 0, 0, 0, 0 }, .ndim = 2, .file_offset = 0, .rel_offset = 0 },
        },
    };
    defer cat.arena.deinit();
    const h = &cat.tensors[0];
    for (cat.tensors, 0..) |entry, i| try cat.by_name.put(cat.arena.allocator(), entry.name, @intCast(i));
    // Both empty projections expand to 32 neutral rows plus raw scales.
    try t.expectEqual(4 + 2 * (21 + 4 + 128 * 16 + 128 + 7), heldTensorBytes(&cat, h, &c));
    var tensor = h.*;
    tensor.name = "layers.5.experts.offsets";
    try t.expectEqual(0, heldTensorBytes(&cat, &tensor, &c));
    tensor.name = "layers.2.experts.g0.w1.suh";
    try t.expectEqual(4, heldTensorBytes(&cat, &tensor, &c));
    var plain = try Config.parseParamsJson(t.allocator, fixtures.config);
    defer plain.deinit(t.allocator);
    try t.expect(prefillScratchBytes(&c, 64) > prefillScratchBytes(&plain, 64));
}
