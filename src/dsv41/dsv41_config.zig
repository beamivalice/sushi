//! DeepSeek-V4.1-Flash (`deepseek_v41`) geometry, read from `config.json`'s `text_config`.
//! Anything the forward does not implement is refused here by name.
const std = @import("std");
const log = @import("../log.zig");
const sushi_trellis = @import("sushi_trellis");
const pool_class = @import("../tensor/pool_class.zig");
const engram = @import("../engram_store_types.zig");
const bills_policy = @import("../billing/policy.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const max_layers = 64;
pub const max_head_dim: u32 = 65_536;
pub const max_window: u32 = 1 << 24;
pub const max_index_head_dim: u32 = 65_536;
pub const max_index_topk: u32 = 1 << 20;
pub const max_cand_span: u32 = 1 << 24;
pub const max_rope_dim: u32 = 512; // One frequency per pair in the model's 256-entry buffer.
pub const max_non_bos_per_layer = 16;

/// DeepSeek-V4.1's DSpark drafter runs TP-sharded across ranks (single source of truth for
/// `dsv41/arch.zig`'s `TpModelSpec.drafter_locality` and `dsv41_serving.zig`'s `shardedDrafter`).
pub const tp_drafter_locality: @import("../tp/contract.zig").Locality = .tp_sharded;

pub const NonBosMask = struct {
    counts: [max_layers]u8 = @splat(0),
    experts: [max_layers][max_non_bos_per_layer]u16 = @splat(@splat(0)),
    has_any: bool = false,
    /// True whenever `config.json` explicitly declares `non_bos_expert_mask` (including `{}` to opt out).
    explicit: bool = false,

    /// SHA-256 of the first 4096 bytes of unquantized `layers.0.hc_attn_fn` (F32) for `DeepSeek-V4.1-Flash-1214`.
    /// Distinct from `1017` (`7c5f65a3...`) and byte-identical across raw FP4/FP8 and STQ/tuned `1214` packs.
    pub const dsv41_1214_hc_attn_fn_head_bytes: usize = 4096;
    pub const dsv41_1214_hc_attn_fn_sha256: [32]u8 = .{
        0x52, 0x04, 0xb5, 0xe0, 0x6d, 0xb2, 0xeb, 0xa8,
        0x52, 0x0c, 0x56, 0xba, 0xf8, 0x30, 0x45, 0xe5,
        0xa5, 0xe1, 0x29, 0x6f, 0xb0, 0x93, 0xf8, 0x36,
        0xf8, 0x75, 0x04, 0x6b, 0xe5, 0xea, 0x95, 0xdd,
    };

    pub fn matches1214Head(head_bytes: []const u8) bool {
        if (head_bytes.len < dsv41_1214_hc_attn_fn_head_bytes) return false;
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(head_bytes[0..dsv41_1214_hc_attn_fn_head_bytes], &digest, .{});
        return std.mem.eql(u8, &digest, &dsv41_1214_hc_attn_fn_sha256);
    }

    pub const dsv41_1214_gate_row_head_bytes: usize = 128;

    pub const GateRowHash = struct { layer: u8, hash64: u64 };

    /// Permutation-invariant SHA-256 (low 64 bits LE) of the first 128 BF16 bytes of each of the
    /// 22 BOS-spine rows in `layers.<L>.ffn.gate.weight` for `DeepSeek-V4.1-Flash-1214`. Because
    /// mixed-rate STQ packs permute expert indices per layer by rate group while keeping unquantized
    /// `gate.weight` rows intact, matching row hashes resolves the exact permuted expert IDs across
    /// raw FP4/FP8 and every STQ pack.
    pub const dsv41_1214_gate_row_hashes = [_]GateRowHash{
        .{ .layer = 15, .hash64 = 0x536e554e23750f14 }, // raw E355
        .{ .layer = 16, .hash64 = 0x31363d90bf397c8f }, // raw E3
        .{ .layer = 18, .hash64 = 0x0d7e78d0d47ff032 }, // raw E147
        .{ .layer = 20, .hash64 = 0xbdf6d6bb2e9bdd46 }, // raw E180
        .{ .layer = 21, .hash64 = 0xff195ce287e1c5ea }, // raw E320
        .{ .layer = 22, .hash64 = 0x86a02090b73a4aeb }, // raw E121
        .{ .layer = 23, .hash64 = 0x30f2ba5e001981f4 }, // raw E268
        .{ .layer = 24, .hash64 = 0x312de3609f33a9b5 }, // raw E339
        .{ .layer = 25, .hash64 = 0x1a46cc88457c24d5 }, // raw E244
        .{ .layer = 26, .hash64 = 0xa26da9c3a1d2e07f }, // raw E170
        .{ .layer = 27, .hash64 = 0xfa66c762940dd816 }, // raw E223
        .{ .layer = 28, .hash64 = 0x633fb9e1f0ae523e }, // raw E7
        .{ .layer = 29, .hash64 = 0x5d6e866de9f96c7d }, // raw E18
        .{ .layer = 29, .hash64 = 0xbbd9f8ab69864f88 }, // raw E243
        .{ .layer = 30, .hash64 = 0xcb388e25e243e3b3 }, // raw E50
        .{ .layer = 31, .hash64 = 0x2113c92be8a1e2a3 }, // raw E370
        .{ .layer = 33, .hash64 = 0xb608bcb304560993 }, // raw E332
        .{ .layer = 34, .hash64 = 0x378433945e87e0d4 }, // raw E344
        .{ .layer = 35, .hash64 = 0xdc79ee7bb5d18546 }, // raw E282
        .{ .layer = 35, .hash64 = 0x62b4e4b96a84d728 }, // raw E316
        .{ .layer = 35, .hash64 = 0x322eb1eae3633690 }, // raw E364
        .{ .layer = 37, .hash64 = 0xac77864ded296890 }, // raw E290
    };

    pub fn gateRowHash64(row_head: []const u8) u64 {
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(row_head[0..dsv41_1214_gate_row_head_bytes], &digest, .{});
        return std.mem.readInt(u64, digest[0..8], .little);
    }

    pub fn has1214Targets(li: usize) bool {
        for (dsv41_1214_gate_row_hashes) |entry| if (entry.layer == li) return true;
        return false;
    }

    /// Scans `[experts, row_bytes]` raw BF16 bytes of `layers.<li >.ffn.gate.weight` and records
    /// every expert row whose first 128 bytes match a `1214` BOS-spine target for layer `li`.
    pub fn resolve1214Layer(self: *NonBosMask, li: usize, gate_bf16_bytes: []const u8, experts_n: usize, row_bytes: usize) usize {
        if (li >= max_layers) return 0;
        var targets: [max_non_bos_per_layer]u64 = undefined;
        var n_targets: usize = 0;
        for (dsv41_1214_gate_row_hashes) |entry| {
            if (entry.layer == li) {
                targets[n_targets] = entry.hash64;
                n_targets += 1;
            }
        }
        return self.resolveLayerHashes(li, targets[0..n_targets], gate_bf16_bytes, experts_n, row_bytes);
    }

    fn resolveLayerHashes(self: *NonBosMask, li: usize, targets: []const u64, gate_bf16_bytes: []const u8, experts_n: usize, row_bytes: usize) usize {
        if (li >= max_layers or targets.len == 0 or targets.len > max_non_bos_per_layer) return 0;
        if (row_bytes < dsv41_1214_gate_row_head_bytes or experts_n > std.math.maxInt(u16) + 1) return 0;
        const need = std.math.mul(usize, experts_n, row_bytes) catch return 0;
        if (gate_bf16_bytes.len < need) return 0;
        var found: [max_non_bos_per_layer]bool = @splat(false);
        var distinct_found: usize = 0;
        var matched: usize = 0;
        for (0..experts_n) |e| {
            const h = gateRowHash64(gate_bf16_bytes[e * row_bytes ..][0..dsv41_1214_gate_row_head_bytes]);
            for (targets, 0..) |want, ti| {
                if (h == want) {
                    const id: u16 = @intCast(e);
                    if (std.mem.indexOfScalar(u16, self.layerSlice(li), id) == null and self.counts[li] < max_non_bos_per_layer) {
                        self.experts[li][self.counts[li]] = id;
                        self.counts[li] += 1;
                        self.has_any = true;
                        matched += 1;
                    }
                    if (!found[ti]) {
                        found[ti] = true;
                        distinct_found += 1;
                    }
                    break;
                }
            }
            if (distinct_found == targets.len) break;
        }
        return matched;
    }

    /// Built-in 22 BOS-spine experts across 19 layers (`L15..L37`) for unpermuted `DeepSeek-V4.1-Flash-1214`.
    pub fn builtin1214() NonBosMask {
        const Entry = struct { layer: usize, ids: []const u16 };
        const table = [_]Entry{
            .{ .layer = 15, .ids = &.{355} },
            .{ .layer = 16, .ids = &.{3} },
            .{ .layer = 18, .ids = &.{147} },
            .{ .layer = 20, .ids = &.{180} },
            .{ .layer = 21, .ids = &.{320} },
            .{ .layer = 22, .ids = &.{121} },
            .{ .layer = 23, .ids = &.{268} },
            .{ .layer = 24, .ids = &.{339} },
            .{ .layer = 25, .ids = &.{244} },
            .{ .layer = 26, .ids = &.{170} },
            .{ .layer = 27, .ids = &.{223} },
            .{ .layer = 28, .ids = &.{7} },
            .{ .layer = 29, .ids = &.{ 18, 243 } },
            .{ .layer = 30, .ids = &.{50} },
            .{ .layer = 31, .ids = &.{370} },
            .{ .layer = 33, .ids = &.{332} },
            .{ .layer = 34, .ids = &.{344} },
            .{ .layer = 35, .ids = &.{ 282, 316, 364 } },
            .{ .layer = 37, .ids = &.{290} },
        };
        var out: NonBosMask = .{ .has_any = true };
        for (table) |e| {
            for (e.ids, 0..) |id, i| out.experts[e.layer][i] = id;
            out.counts[e.layer] = @intCast(e.ids.len);
        }
        return out;
    }

    pub fn layerSlice(self: *const NonBosMask, li: usize) []const u16 {
        if (li >= max_layers) return &.{};
        return self.experts[li][0..self.counts[li]];
    }

    fn read(self: *NonBosMask, value: std.json.Value, layers: u32, experts_n: u32) !void {
        if (value != .object) return refuse("non_bos_expert_mask must be an object", .{});
        self.explicit = true;
        var it = value.object.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            for (key) |ch| if (!std.ascii.isDigit(ch)) return refuse("invalid non_bos_expert_mask layer '{s}'", .{key});
            const li = std.fmt.parseInt(usize, key, 10) catch return refuse("invalid non_bos_expert_mask layer '{s}'", .{key});
            if (li >= layers or li >= max_layers) return refuse("non_bos_expert_mask layer {d} outside backbone", .{li});
            if (entry.value_ptr.* != .array) return refuse("non_bos_expert_mask[{d}] must be an array", .{li});
            for (entry.value_ptr.array.items) |v| {
                if (v != .integer or v.integer < 0 or v.integer >= experts_n or v.integer > std.math.maxInt(u16))
                    return refuse("non_bos_expert_mask[{d}] requires integer expert ids below {d} fitting u16", .{ li, experts_n });
                const id: u16 = @intCast(v.integer);
                if (std.mem.indexOfScalar(u16, self.layerSlice(li), id) != null) continue;
                if (self.counts[li] == max_non_bos_per_layer) return refuse("non_bos_expert_mask[{d}] exceeds {d} distinct experts", .{ li, max_non_bos_per_layer });
                self.experts[li][self.counts[li]] = id;
                self.counts[li] += 1;
                self.has_any = true;
            }
        }
    }
};

pub fn guardEnabledWith(raw: ?[]const u8) bool {
    const s = std.mem.trim(u8, raw orelse return true, " \t\r\n");
    return !std.mem.eql(u8, s, "0") and !std.ascii.eqlIgnoreCase(s, "off") and !std.ascii.eqlIgnoreCase(s, "false");
}

pub const max_engram = engram.max_modules;
pub const max_ngram = engram.max_ngram;
pub const max_heads = engram.max_heads;
pub const max_targets = 8;
pub const max_block = 16;
/// Default rows a backbone window ring keeps past the window while DSpark is on, so a verify chunk writes its rows
/// and still rolls back to any accepted prefix.
pub const ring_slack: u32 = 16;
/// Maximum runtime verify slack when `SUSHI_DSV41_BURST_EDIT=1` widens verify passes (matches `NAX_ROWS_MAX`).
pub const max_verify_slack: u32 = 64;

/// Runtime BurstEdit & wide-verify configuration (`SUSHI_DSV41_BURST_EDIT=1`, optional `SUSHI_DSV41_BURST_MAX_ROWS`,
/// optional `SUSHI_DSV41_BURST_EXACT_T0`). Off by default so baseline control runs stay bit-identical.
pub const BurstEditConfig = struct {
    enabled: bool = false,
    max_rows: u32 = ring_slack,
    exact_t0: bool = true,
};

fn parseEnvToggle(raw_opt: ?[]const u8, default: bool) bool {
    const raw = raw_opt orelse return default;
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0) return default;
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on")) return true;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off")) return false;
    return default;
}

pub fn parseBurstEditConfig(raw_on: ?[]const u8, raw_max_rows: ?[]const u8, raw_exact_t0: ?[]const u8) BurstEditConfig {
    const enabled = parseEnvToggle(raw_on, false);
    if (!enabled) return .{};
    const requested_rows: u32 = if (raw_max_rows) |r| blk: {
        const s = std.mem.trim(u8, r, " \t\r\n");
        break :blk std.fmt.parseInt(u32, s, 10) catch max_verify_slack;
    } else max_verify_slack;
    return .{
        .enabled = true,
        .max_rows = std.math.clamp(requested_rows, ring_slack, max_verify_slack),
        .exact_t0 = parseEnvToggle(raw_exact_t0, true),
    };
}

pub fn burstEditConfig() BurstEditConfig {
    if (comptime @import("build_options").test_seams) {
        if (@import("../test_seam_cells.zig").state().burst_edit_override) |ov| {
            return .{
                .enabled = ov.enabled,
                .max_rows = if (ov.enabled) std.math.clamp(ov.max_rows, ring_slack, max_verify_slack) else ring_slack,
                .exact_t0 = ov.exact_t0,
            };
        }
    }
    const raw_on: ?[]const u8 = if (std.c.getenv("SUSHI_DSV41_BURST_EDIT")) |p| std.mem.span(p) else null;
    const raw_max: ?[]const u8 = if (std.c.getenv("SUSHI_DSV41_BURST_MAX_ROWS")) |p| std.mem.span(p) else null;
    const raw_exact: ?[]const u8 = if (std.c.getenv("SUSHI_DSV41_BURST_EXACT_T0")) |p| std.mem.span(p) else null;
    return parseBurstEditConfig(raw_on, raw_max, raw_exact);
}

/// Active verify ring slack (`16` when BurstEdit is off; up to `64` when `SUSHI_DSV41_BURST_EDIT=1`).
pub fn verifySlack() u32 {
    return burstEditConfig().max_rows;
}

/// True when `slack` is a valid verify rollback slack: `0` (no verify slack) or `ring_slack..=max_verify_slack`.
pub fn isValidVerifySlackCap(slack: usize) bool {
    return slack == 0 or (slack >= ring_slack and slack <= max_verify_slack);
}

/// True when `cap` is a valid window ring row capacity for `base_window`: `base_window + slack` for a valid verify slack.
pub fn isValidWindowCap(cap: usize, base_window: usize) bool {
    if (cap < base_window) return false;
    return isValidVerifySlackCap(cap - base_window);
}

/// Self-identifying footer appended by `dsv41_snapshot.packState` whenever `slack > ring_slack` so
/// `unpackRestoredState` never suffers byte-length collisions across `(has_ds, slack)` pairs (e.g.
/// `stq_tiny_config` where `layers=8, window=8, n_mtp=3` makes `(true, 16)` and `(false, 19)` identical
/// in raw byte length). Legacy `slack in {0, ring_slack}` buffers stay untagged and wire-compatible.
pub const packed_slack_footer_magic = "DS41SLK1";
pub const packed_slack_footer_bytes: usize = packed_slack_footer_magic.len + 2;

pub const PackedStateLayout = struct {
    has_ds: bool,
    slack: usize,
    payload_len: usize,
};

pub fn packedStateTotalBytes(c: *const Config, base_non_win_bytes: usize, win_row_bytes: usize, has_ds: bool, slack: usize) usize {
    const win_rows: usize = @as(usize, c.layers) * (@as(usize, c.window) + slack) +
        (if (has_ds) @as(usize, c.n_mtp) * @as(usize, c.window) else 0);
    return base_non_win_bytes + win_rows * win_row_bytes;
}

/// Unambiguously resolves `(has_ds, slack, payload_len)` for a packed state buffer:
/// 1. Explicit `DS41SLK1` footer (`slack > ring_slack`, or any tagged buffer) verified against expected length.
/// 2. Legacy untagged standard layouts `{(false, 0), (false, ring_slack), (true, ring_slack)}` (strictly
///    ordered in byte length on every valid config, so `(true, 16)` never mis-matches `(false, 19)`).
/// 3. Fallback untagged wider slacks `ring_slack + 1 ..= max_verify_slack`, accepted only when unique
///    across all `(cand_ds, sl)` pairs (multi-match ambiguity returns `error.Dsv41CheckpointMismatch`).
pub fn resolvePackedStateLayout(
    c: *const Config,
    base_non_win_bytes: usize,
    win_row_bytes: usize,
    dst_has_ds: bool,
    dst_slack: usize,
    src: []const u8,
) error{Dsv41CheckpointMismatch}!PackedStateLayout {
    if (src.len >= packed_slack_footer_bytes and
        std.mem.eql(u8, src[src.len - packed_slack_footer_bytes ..][0..packed_slack_footer_magic.len], packed_slack_footer_magic))
    {
        const ds_byte = src[src.len - 2];
        const sl_byte = src[src.len - 1];
        const payload_len = src.len - packed_slack_footer_bytes;
        if (ds_byte <= 1 and isValidVerifySlackCap(sl_byte)) {
            const has_ds = ds_byte == 1;
            if (!has_ds or c.n_mtp > 0) {
                if (payload_len == packedStateTotalBytes(c, base_non_win_bytes, win_row_bytes, has_ds, sl_byte)) {
                    return .{ .has_ds = has_ds, .slack = sl_byte, .payload_len = payload_len };
                }
            }
        }
    }

    // Legacy standard layouts (`slack in {0, ring_slack}`): strictly distinct in byte length whenever
    // `layers > 0`, `ring_slack > 0`, and (`n_mtp == 0` or `window > 0`). Check these before wider slacks
    // so an untagged `(true, 16)` never collides with `(false, 19)` even when `dst` uses wider slack.
    const legacy = [_]struct { has_ds: bool, slack: usize }{
        .{ .has_ds = false, .slack = 0 },
        .{ .has_ds = false, .slack = ring_slack },
        .{ .has_ds = true, .slack = ring_slack },
    };
    for (legacy) |cand| {
        if (cand.has_ds and c.n_mtp == 0) continue;
        if (src.len == packedStateTotalBytes(c, base_non_win_bytes, win_row_bytes, cand.has_ds, cand.slack)) {
            return .{ .has_ds = cand.has_ds, .slack = cand.slack, .payload_len = src.len };
        }
    }

    // Untagged wider slacks (`17..=max_verify_slack`): scan all candidates and reject multi-match ambiguity.
    // Check `(dst_has_ds, dst_slack)` only as part of the full uniqueness scan so colliding configs reject
    // untagged ambiguous buffers instead of guessing.
    _ = dst_has_ds;
    _ = dst_slack;
    var found: ?PackedStateLayout = null;
    inline for ([_]bool{ false, true }) |cand_ds| {
        if (!cand_ds or c.n_mtp > 0) {
            var sl: usize = ring_slack + 1;
            while (sl <= max_verify_slack) : (sl += 1) {
                if (src.len == packedStateTotalBytes(c, base_non_win_bytes, win_row_bytes, cand_ds, sl)) {
                    if (found != null) return error.Dsv41CheckpointMismatch;
                    found = .{ .has_ds = cand_ds, .slack = sl, .payload_len = src.len };
                }
            }
        }
    }
    return found orelse error.Dsv41CheckpointMismatch;
}
/// The exclusive upper bound of a `swiglu_limit`: the STQ paths narrow it to `c_int`, and the largest `f32` below
/// `maxInt(c_int)` is the last value that narrowing takes.
pub const max_swiglu_limit: f32 = @floatFromInt(std.math.maxInt(c_int));
/// The inclusive lower bound of a `swiglu_limit`, for the same narrowing: `minInt(c_int)` is exact in `f32`, so a
/// limit at or above it always converts. A non-positive limit means "no clamp" (`clampedSwiglu`), not an error.
pub const min_swiglu_limit: f32 = @floatFromInt(std.math.minInt(c_int));

/// The widest decode pass that queues its routed chains before their picks are read (`dsv41_model.specOn`). The queue
/// saves a wait a layer and loses a layer's work when a pick is outside the cache map; each row brings `top_k` picks.
pub const route_spec_rows: u32 = 8;

pub const Engram = engram.Geometry;

/// The DSpark drafter the checkpoint ships in its `mtp.*` stages: a block `[t, noise...]` drafted in one pass over
/// `n_mtp` sliding-window stages that read the main stream of the target layers.
pub const Dspark = struct {
    block: u32 = 0,
    noise_id: u32 = 0,
    targets: [max_targets]u32 = @splat(0),
    n_targets: u32 = 0,
    rank: u32 = 0,
    experts: u32 = 0,
    top_k: u32 = 0,
};

/// The release's vision tower (`vision_config`): a ViT over 14 px patches, then an aligner that folds
/// `downsample x downsample` patches into one text-width token.
pub const Vision = struct {
    layers: u32,
    hidden: u32,
    heads: u32,
    inter: u32,
    patch: u32,
    rope_theta: f64,
    downsample: u32,
    max_tokens: u32,
    min_pixels: u32,
    /// An image wider than this many heights is stretched into the capped canvas; 0 = no cap.
    max_wh_ratio: u32,

    pub fn headDim(self: Vision) u32 {
        return self.hidden / self.heads;
    }

    /// The most ViT patches one image can hold: its span has `max_tokens - 2` aligner rows at most.
    pub fn maxPatches(self: Vision) u64 {
        return (@as(u64, self.downsample) *| self.downsample) *| (self.max_tokens -| 2);
    }
};

/// A wide forward's hyper-connection expand (the fused kernel, or `hcExpandOps`'s chain), Engram gate (the kernel, or
/// `engramGateOps`'s chain) and attention heads (every span's epilogue writing one grouped buffer, or a buffer a span
/// joined after): the chains hold planes the kernels do not.
pub const WideArms = struct {
    expand_fused: bool,
    engram_fused: bool,
    grouped_heads: bool,
    /// Extra core window rings held per request when `--loop` runs at depth > 1 (`(depth - 1) * core_len`), 0 when off.
    loop_extra_layers: u32 = 0,
    /// Resident device bytes held by attached `--loop` entry and LoRA weights, 0 when off.
    loop_resident_bytes: u64 = 0,

    /// The served kernels' arms: a matrix-unit GPU with its fused kernels on.
    pub const kernels: WideArms = .{ .expand_fused = true, .engram_fused = true, .grouped_heads = true };

    /// A load's arms: `fused`, its kernels on; `expand_probed`, `hcExpandFused` reproduces this GPU's chain.
    pub fn of(fused: bool, expand_probed: bool) WideArms {
        return .{ .expand_fused = fused and expand_probed, .engram_fused = fused, .grouped_heads = fused };
    }
};

/// Who asked for decode on MLX instead of the engine of our own.
pub const Config = struct {
    /// DeepSeek's recommended serving for V4.1-Flash: a 1M window and a generation budget of at least 256K.
    pub fn serveDefaults(comptime D: type) D {
        return .{ .context = 1_000_000, .max_tokens = 256_000, .ram_budget = true };
    }

    bos_token_id: ?u32 = null,
    non_bos_mask: NonBosMask = .{},
    vocab: u32 = 0,
    dim: u32 = 0,
    layers: u32 = 0,
    heads: u32 = 0,
    head_dim: u32 = 0,
    rope_dim: u32 = 0,
    q_lora: u32 = 0,
    o_lora: u32 = 0,
    o_groups: u32 = 0,
    window: u32 = 0,
    eps: f32 = 0,
    max_pos: u32 = 0,

    experts: u32 = 0,
    top_k: u32 = 0,
    moe_inter: u32 = 0,
    swiglu_limit: f32 = 0,
    route_scale: f32 = 1,
    norm_topk: bool = true,

    rope_theta: f64 = 10000,
    compress_rope_theta: f64 = 10000,
    yarn_factor: f64 = 1,
    yarn_orig: u32 = 0,
    beta_fast: f64 = 32,
    beta_slow: f64 = 1,

    /// 0 = window only, r = compressed r-to-1; one entry per backbone layer.
    ratios: [max_layers]u8 = @splat(0),
    /// Bit l = layer l makes the shared compressed rows / the shared index selection.
    kv_sources: u64 = 0,
    index_sources: u64 = 0,
    index_heads: u32 = 0,
    index_head_dim: u32 = 0,
    index_topk: u32 = 0,
    cand_source: i32 = -1,
    cand_blocks: u32 = 0,
    cand_block_size: u32 = 0,

    hc_mult: u32 = 0,
    hc_iters: u32 = 0,
    hc_eps: f32 = 0,

    engram: Engram = .{},

    /// The DSpark stages (`n_mtp` of them; absent when `dspark.block` is 0).
    n_mtp: u32 = 0,
    dspark: Dspark = .{},
    /// Null when the checkpoint ships no tower or names no image token.
    vision: ?Vision = null,
    image_token_id: u32 = 0,

    /// An STQ pack's routed experts (`expert_quant`) and trunk banks (`trunk_quant`); null for the release's own
    /// FP4 experts and FP8 trunk.
    expert_dec: ?sushi_trellis.format.Decode = null,
    trunk_dec: ?sushi_trellis.format.Decode = null,
    /// The most rate groups one layer's routed experts span in an STQ pack (`ModelConfig.expert_rate_groups`, set
    /// once the pack's layout is read); 1 for an ungrouped pack.
    rate_groups: u8 = 1,
    /// The pack's routed-expert tile order (`ModelConfig.expert_tile_order`, propagated by `adoptLayout`).
    expert_tile_order: sushi_trellis.format.TileOrder = .pack,
    /// Whether a routed chain can read a spill pool beside each rate group's cache pool (`Ragged.initSplit`): a streamed
    /// plan's route does when an expert misses the cache; a resident plan's cache holds every expert, so its route makes
    /// none. The shape sum bills the pools the route makes. True until the plan says resident (`adoptPlan`, and the load's
    /// own plan, `dsv41_serving.initDsv41`).
    spill_pools: bool = true,
    /// The wide forward's arms the shape sum bills (`dsv41_wide_bytes`): what the parse predicts for this GPU until
    /// the load records its own (`dsv41_model.setFused`). Null only for a config no parse made.
    wide_arms: ?WideArms = null,
    /// Optional stored `sym_i8` compressed KV cache (`--kv-quant 8`). Default false = stock NVFP4 (`288 B/row`).
    comp_i8: bool = false,
    /// Scale group size for `comp_i8` (default 16 -> `576 B/row` at D=512: 512 B i8 + 64 B f16 scales).
    comp_i8_group: u32 = default_sym_i8_group,
    /// Eval toggle (`SUSHI_DSV41_I8_KEEP_FP4_QAT=1`): retain `.fp4_e4m3` rounding on `comp` KV before storing `sym_i8`.
    comp_i8_keep_fp4_qat: bool = false,

    pub fn loopExtraLayers(self: *const Config) u32 {
        return if (self.wide_arms) |wa| wa.loop_extra_layers else 0;
    }

    pub fn loopResidentBytes(self: *const Config) u64 {
        return if (self.wide_arms) |wa| wa.loop_resident_bytes else 0;
    }

    pub fn setLoopStats(self: *Config, extra_layers: u32, resident_bytes: u64) void {
        var wa = self.wide_arms orelse WideArms.kernels;
        wa.loop_extra_layers = extra_layers;
        wa.loop_resident_bytes = resident_bytes;
        self.wide_arms = wa;
    }

    pub fn isDsparkTarget(self: *const Config, l: usize) bool {
        for (self.dspark.targets[0..self.dspark.n_targets]) |t| if (t == l) return true;
        return false;
    }

    /// The pack's layout gives a row one arm at every width: trellis experts and trunk (`Model.widthExact` checks the
    /// loaded linears). The release's FP8 trunk and FP4 experts take a product plan by row count.
    pub fn widthExactLayout(self: *const Config) bool {
        return self.expert_dec != null and self.trunk_dec != null;
    }

    /// Whether head-less lookup speculation (`lookup_spec.zig`) runs on a load without DSpark: requires a width-exact
    /// layout (where verify rows match serial decode) and `lookup_spec.requested()` (default on; `SUSHI_LOOKUP_SPEC=0`
    /// opts out). Single source of truth shared by billing, Cooler manifests, and model load.
    pub fn lookupSpecOn(self: *const Config, has_dspark: bool) bool {
        return !has_dspark and self.widthExactLayout() and @import("../lookup_spec.zig").requested();
    }

    pub fn isKvSource(self: *const Config, l: usize) bool {
        return l < self.layers and (self.kv_sources >> @intCast(l)) & 1 != 0;
    }

    pub fn isIndexSource(self: *const Config, l: usize) bool {
        return l < self.layers and (self.index_sources >> @intCast(l)) & 1 != 0;
    }

    /// A layer that makes index keys: it compresses its own KV and is an index source.
    pub fn isOwner(self: *const Config, l: usize) bool {
        return self.isKvSource(l) and self.isIndexSource(l);
    }

    /// The latest layer at or below `l` that `pred` accepts; config parse proved one exists
    /// wherever a compressed layer asks.
    pub fn latest(self: *const Config, l: usize, comptime pred: fn (*const Config, usize) bool) usize {
        var j = l + 1;
        while (j > 0) : (j -= 1) if (pred(self, j - 1)) return j - 1;
        unreachable;
    }

    /// CED (the tech report's causal encoder-decoder): the decoder's first layer, when the layout has one. Every layer
    /// from the last KV source on reads its ratio-1 rows and picks of its own, so a wide prefill chunk can run them over
    /// its last `window` rows. Engram layers must sit in the encoder; the DSpark targets and the candidate source in
    /// the decoder, where the rows they read exist.
    pub fn cedSplit(self: *const Config) ?usize {
        if (self.window == 0 or self.kv_sources == 0) return null;
        const split: usize = 63 - @clz(self.kv_sources);
        if (split == 0 or split >= self.layers or !self.isIndexSource(split)) return null;
        for (split..self.layers) |l| if (self.ratios[l] != 1) return null;
        for (self.engram.layers[0..self.engram.n]) |l| if (l >= split) return null;
        for (self.dspark.targets[0..self.dspark.n_targets]) |l| if (l < split) return null;
        if (self.cand_source >= 0 and self.cand_source < split) return null;
        return split;
    }

    /// Pure parser for `SUSHI_DSV41_CED_CP_STRIDE`: returns 0 when CED is inactive or the env explicitly sets `0`
    /// (deferring to the base stride), a positive parsed stride when provided, else `default_ced_cp_stride`.
    pub fn cedCheckpointStrideWith(self: *const Config, env_raw: ?[]const u8) usize {
        if (self.cedSplit() == null) return 0;
        if (env_raw) |raw| {
            const trimmed = std.mem.trim(u8, raw, " \t\r\n");
            if (trimmed.len > 0) {
                if (std.fmt.parseInt(usize, trimmed, 10)) |v| return v else |_| {}
            }
        }
        return default_ced_cp_stride;
    }

    /// Wire format label for opt-in `sym_i8` compressed KV, or null for stock NVFP4.
    pub fn kvFormat(self: *const Config) ?[]const u8 {
        if (!self.comp_i8) return null;
        return if (self.comp_i8_keep_fp4_qat) "sym_i8_gs16-qat" else "sym_i8_gs16";
    }

    /// True iff `kv` is the sole explicit `--kv-quant` layout DeepSeek-V4.1 accepts (`sym_i8` gs=16).
    pub fn acceptsKvQuant(kv: @import("../kv_quant_config.zig").KVQuantConfig) bool {
        return kv.scheme == .sym_i8 and kv.bits == 8 and kv.group_size == default_sym_i8_group;
    }

    /// Compressed KV row bytes for this config (`288 B` NVFP4 default; `576 B` `sym_i8_gs16` at D=512).
    pub fn compRowBytesFor(self: *const Config) u64 {
        return if (self.comp_i8) compI8RowBytes(self.head_dim, self.comp_i8_group) else compRowBytes(self.head_dim);
    }

    fn compStoreBytesFor(self: *const Config, rows: u64) u64 {
        return if (self.comp_i8) packedI8StoreBytes(rows, self.head_dim, self.comp_i8_group) else packedStoreBytes(rows, self.head_dim, 16);
    }

    /// Bytes ONE token adds to a request's state: the compressed KV rows of each KV source (FP4 with an E4M3 scale per
    /// 16 by default, or `sym_i8` with f16 scales per `comp_i8_group` under `--kv-quant 8`) and the index keys of each
    /// owner (MXFP4), at their `ratio`-to-1 compression.
    pub fn stateBytesPerToken(self: *const Config) u64 {
        var raw: u64 = 0;
        for (0..self.layers) |l| {
            const r: u64 = @max(self.ratios[l], 1);
            var layer_row: u64 = 0;
            if (self.isKvSource(l)) layer_row +|= self.compRowBytesFor();
            if (self.isOwner(l)) layer_row +|= indexRowBytes(self.index_head_dim);
            raw +|= std.math.divCeil(u64, layer_row, r) catch unreachable;
        }
        return raw;
    }

    /// What a request holds whatever its length: every layer's window ring and open pooling group, and with DSpark
    /// on its stages' windows and the backbone rings' verify slack.
    pub fn stateFixedBytes(self: *const Config, dspark: bool) u64 {
        return self.stateFixedBytesWith(dspark, dspark);
    }

    /// `stateFixedBytes` splitting DSpark stage rings (`has_dspark`) from backbone verify rollback slack (`has_verify_slack`).
    pub fn stateFixedBytesWith(self: *const Config, has_dspark: bool, has_verify_slack: bool) u64 {
        var pending: u64 = 0;
        for (0..self.layers) |l| {
            // An open pooling group: up to ratio - 1 rows of kv and of gate, f32.
            if (self.isKvSource(l) and self.ratios[l] > 1) pending +|= (@as(u64, self.ratios[l]) - 1) *| self.head_dim *| 4 *| 2;
        }
        const base = @as(u64, self.layers) *| self.window *| self.head_dim *| act_bytes +| pending;
        const slack_on = has_dspark or has_verify_slack;
        if (!slack_on) return base;
        const ds_rows: u64 = if (has_dspark) @as(u64, self.n_mtp) *| self.window else 0;
        const slack_rows: u64 = @as(u64, self.layers) *| verifySlack();
        return base +| (ds_rows +| slack_rows) *| self.head_dim *| act_bytes;
    }

    /// The most one forward of `rows` ending at position `seq` may allocate beyond what is live when it starts: its
    /// transients and the state rows it appends. The transient cap installs it (`dsv41_borrow`) and admission bills it.
    /// A prefill-width forward holds the tensors `dsv41_wide_bytes` counts from its shapes, the state rows among them; a
    /// decode or verify block scores every key (`narrow_rows` rows, `score_copies` copies) beside `forward_held_bytes`.
    /// Both carry the bill's one margin; the row stores are made at the request's last row, so neither grows one.
    pub fn forwardCap(self: *const Config, rows: u64, seq: u64) u64 {
        const ctx = @max(seq, 1);
        if (rows > verify_rows) return wide_bytes.bytes(self, rows, ctx) +| bills_policy.BILL_MARGIN_BYTES;
        return narrow_rows * ctx * 4 * score_copies +| cap_fixed_bytes;
    }

    /// `forwardCap` on Sushi Cooler (`engine` parameter retained for external callers).
    pub fn forwardCapOn(self: *const Config, _: bool, rows: u64, seq: u64) u64 {
        return self.forwardCap(rows, seq);
    }

    /// The rows layer `l`'s row stores hold for a request that ends at token `end`, which they are made at up front
    /// (`dsv41_model.bindRequest`): the rows of `end` and of a verify block written past it.
    pub fn storeRows(self: *const Config, l: usize, end: u64) u64 {
        return (end +| verify_rows) / @max(self.ratios[l], 1);
    }

    /// What a request that ends at token `end` holds in its row stores, made at those rows up front: each store's codes
    /// and scales a pool buffer of their own on Sushi Cooler (`engine` parameter retained for external callers).
    pub fn stateReservedBytes(self: *const Config, _: bool, end: u64) u64 {
        var bytes: u64 = 0;
        for (0..self.layers) |l| {
            if (!self.isKvSource(l)) continue;
            const rows = self.storeRows(l, end);
            bytes += self.compStoreBytesFor(rows);
            if (self.isOwner(l)) bytes += packedStoreBytes(rows, self.index_head_dim, 32);
        }
        return bytes;
    }

    /// What the row stores of a state at token `n` keep once their request has ended (`dsv41_model.Request.reset`): the
    /// rows they hold and a sixteenth over (`reservedRows`), each buffer at its pool size class.
    pub fn keptStoreBytes(self: *const Config, n: u64) u64 {
        var bytes: u64 = 0;
        for (0..self.layers) |l| {
            if (!self.isKvSource(l)) continue;
            const rows = n / @max(self.ratios[l], 1);
            bytes += if (rows == 0) 0 else self.compStoreBytesFor(reservedRows(rows));
            if (self.isOwner(l) and rows > 0) bytes += packedStoreBytes(reservedRows(rows), self.index_head_dim, 32);
        }
        return bytes;
    }

    /// What a forward of `rows` rows from position `kv_len` makes of the row stores, which hold `caps` rows a layer: each
    /// store its rows overflow is regrown by `grownRows` (to the request's `end` when one is bound), its codes and its
    /// scales a buffer each at their pool size class. Returns those buffers' bytes; `caps` becomes what the stores hold after.
    pub fn growRowStores(self: *const Config, caps: *[max_layers]u32, kv_len: u64, rows: u64, end: ?u64) u64 {
        var bytes: u64 = 0;
        for (0..self.layers) |l| {
            if (!self.isKvSource(l)) continue;
            const r: u64 = @max(self.ratios[l], 1);
            const used = kv_len / r;
            const n = (kv_len +| rows) / r - used;
            if (used + n <= caps[l]) continue;
            const grown = grownRows(caps[l], used, n, if (end) |e| self.storeRows(l, e) else 0);
            caps[l] = @intCast(grown);
            bytes += self.compStoreBytesFor(grown);
            if (self.isOwner(l)) bytes += packedStoreBytes(grown, self.index_head_dim, 32);
        }
        return bytes;
    }

    /// `forwardCap` of a joined decode forward, a row per request at `seqs`: each request's scores are its own,
    /// `cap_fixed_bytes` the forward's.
    pub fn joinedCap(self: *const Config, seqs: []const u64) u64 {
        var sum: u64 = 0;
        for (seqs) |seq| sum +|= self.forwardCap(1, seq) -| cap_fixed_bytes;
        return sum +| cap_fixed_bytes;
    }

    /// `joinedCap` for a joined multi-row verify/decode forward where request `i` advances by `rows[i]` tokens to `seqs[i]`.
    pub fn joinedGroupsCap(self: *const Config, rows: []const u64, seqs: []const u64) u64 {
        var sum: u64 = 0;
        var total_rows: u64 = 0;
        var max_seq: u64 = 0;
        for (rows, seqs) |r, seq| {
            sum +|= self.forwardCap(r, seq) -| cap_fixed_bytes;
            total_rows +|= r;
            max_seq = @max(max_seq, seq);
        }
        const per_req = sum +| cap_fixed_bytes;
        // 17..32 joined rows (`> narrow_rows = 16`, past `DECODE_ROWS_MAX`) route MoE through `moePrefill*`;
        // ensure transient cap covers wide-MoE + row-32 scratch (note `verify_rows == 17`, so `forwardCap` alone
        // would skip wide sizing at `total_rows == 17`).
        if (total_rows > narrow_rows) {
            const wide_cap = wide_bytes.bytes(self, total_rows, @max(max_seq, 1)) +| bills_policy.BILL_MARGIN_BYTES;
            return @max(per_req, wide_cap);
        }
        return per_req;
    }

    /// Widest lossless F16/bf16 prefill width (`floor - 1`) strictly below `rows` when `rows` crosses
    /// `Class.s` pack-order's `32 * E` routed INT8 gate (`0` when unused).
    pub fn routedGateBelow(self: *const Config, rows: u64) u64 {
        if (self.expert_dec == null or !sushi_trellis.kernels.int8MoeActive()) return 0;
        const rows_u: usize = @intCast(@min(rows, std.math.maxInt(usize)));
        const topk_c: c_int = std.math.cast(c_int, self.top_k) orelse return 0;
        return sushi_trellis.policy.routedInt8GateWarmRowsFor(
            rows_u,
            self.experts,
            topk_c,
            sushi_trellis.device.current().class,
            self.expert_tile_order == .pair_major,
            sushi_trellis.kernels.int8MoeOverride(),
        )[0];
    }

    /// `forwardCap` of the widest forward a prefill of `seq` tokens runs at `chunk`-row chunks with the flat tail merge
    /// (`prefill_plan.widestForward`): a served request's is `bills.requestForwardRows`.
    pub fn chunkCap(self: *const Config, chunk: u64, seq: u64) u64 {
        const prefill_plan = @import("../prefill_plan.zig");
        const widest = prefill_plan.widestForward(@intCast(seq -| 1), @intCast(@max(chunk, 1)), false);
        const fwd = @max(@min(chunk, @max(seq, 1)), widest);
        const base = self.forwardCap(fwd, seq);
        const below = self.routedGateBelow(fwd);
        return if (below > 0) @max(base, self.forwardCap(below, seq)) else base;
    }
};

pub const act_bytes: u64 = 2;
pub const default_sym_i8_group: u32 = 16;

/// A compressed KV row: FP4 codes and one E4M3 scale per 16.
fn compRowBytes(width: u64) u64 {
    return width / 2 + width / 16;
}

/// A symmetric int8 compressed KV row: int8 codes and one f16 scale per `group`.
fn compI8RowBytes(width: u64, group: u64) u64 {
    return width + (width / group) * 2;
}

/// A packed store of `rows` rows of `width` values: its codes and its scales, each a pool buffer.
fn packedStoreBytes(rows: u64, width: u64, group: u64) u64 {
    return pool_class.poolBytes(@intCast(rows * (width / 2))) + pool_class.poolBytes(@intCast(rows * (width / group)));
}

/// A symmetric int8 store of `rows` rows of `width` values: u8 codes and f16 scales, each a pool buffer.
fn packedI8StoreBytes(rows: u64, width: u64, group: u64) u64 {
    return pool_class.poolBytes(@intCast(rows * width)) + pool_class.poolBytes(@intCast(rows * (width / group) * 2));
}

/// An index key: FP4 codes and one E8M0 scale per 32.
fn indexRowBytes(width: u64) u64 {
    return width / 2 + width / 32;
}
/// The prefill chunk a request starts at on the GPU named `chip` (`chip.chipBrand()`), stepping down where its bill does
/// not fit (a named `--prefill-chunk-max` replaces it): with CED the bulk of a chunk is the encoder's 20 layers, whose
/// experts a wider chunk reads once for more rows. One width for every chip until a chip measures another.
pub fn prefillWidthFor(chip: []const u8) u32 {
    _ = chip;
    return 8192;
}

/// The widest prefill chunk beside a decoding request (`arch_config.Facts.interleave_chunk`). A chunk costs a fixed
/// part (every routed expert is read, whatever the rows) plus its rows, so a narrower one loses prefill throughput for
/// a pause that stays long (dsv41-arch.md, "Interleave width").
pub const interleave_chunk: u32 = 2048;

/// The widest chunk the load's own kernel warm runs (`dsv41_serving.warmAll`); the served warm (`cooler_warm`) runs a
/// request's widest rung.
pub const warm_width: u32 = 2048;
/// Static-bill chunk bounds for DeepSeek-V4.1 (`arch_config.Facts`).
pub const widest_chunk: u32 = 16384;
/// Default wide rung for unpinned high-memory static-bill loads (`dsv41_bill.ledgerWideChunkMax`).
pub const default_wide_chunk: u32 = 8192;
pub const default_chunk: u32 = 2048;
/// Maximum weight elements for decoded dense FP16 trunk GEMM (`2 * trunk_decoded_max_weights` for 1-byte INT8).
pub const trunk_decoded_max_weights: u64 = @import("dsv41_wide_bytes.zig").trunk_decoded_max_weights;

/// Default interior SSM checkpoint capture stride for DeepSeek-V4.1 CED prefills (`cedSplit() != null`).
/// Lifting interior checkpoints from 8,192 to 32,768 lets interior 8,192-row chunks run encoder-only
/// `wideState` (skipping layers 20..39) while keeping prompt-end checkpointing untouched.
pub const default_ced_cp_stride: usize = 32768;

/// Pure parser for `SUSHI_DSV41_CED_CP_STRIDE`: delegates to `Config.cedCheckpointStrideWith`.
pub fn cedCheckpointStrideWith(c: *const Config, env_raw: ?[]const u8) usize {
    return c.cedCheckpointStrideWith(env_raw);
}

/// Interior SSM checkpoint capture stride for DeepSeek-V4.1 CED prefills, configurable via
/// `SUSHI_DSV41_CED_CP_STRIDE` (default `32768`).
pub fn cedCheckpointStride(c: *const Config) usize {
    const raw = if (std.c.getenv("SUSHI_DSV41_CED_CP_STRIDE")) |p| std.mem.sliceTo(p, 0) else null;
    return cedCheckpointStrideWith(c, raw);
}

/// Rows the router scores in one dense product on a prefill chunk (`dsv41_model.gateLogitsWide`): a divisor of every
/// ladder rung from 2048 up, so those chunks pad nothing. A narrower forward pads one f32 tile a layer at a time (42 MB
/// at the release width), inside the cap's margin: the measured chunk peaks the cap is fitted to are taken with it.
pub const gate_tile_rows: u64 = wide_bytes.gate_tile_rows;

/// The MLX buffer pool in decode, which holds under 1 GB; the ledger bills it.
pub const dsv41_pool_bytes: u64 = 1 << 30;
/// The small tensors and tables a forward holds whatever its rows: the 0.12 GiB a decode forward was measured to hold.
pub const forward_held_bytes: u64 = 123 << 20;
/// What a decode or verify forward's cap carries beyond its scores and its context.
pub const cap_fixed_bytes: u64 = forward_held_bytes + bills_policy.BILL_MARGIN_BYTES;
const score_copies: u64 = 3;
/// Rows of a wide chunk one attention span takes: a span's scores and gathered rows are freed before the next.
pub const attn_span: u64 = wide_bytes.attn_span;
/// Maximum compressed-KV row count hoisted into one coalesced `dequantCompFp4` BF16 table per layer (`131072` rows =
/// 128 MiB at D=512).
pub const default_hoist_fp4_max_nc: u64 = wide_bytes.default_hoist_fp4_max_nc;
/// Layers a prefill pass keeps in flight (`Model.pipe_depth`): their output streams stay in use until it waits on them.
pub const prefill_pipe_depth: usize = wide_bytes.prefill_pipe_depth;
const wide_bytes = @import("dsv41_wide_bytes.zig");
/// Keys one pass of a wide span's streamed index top-k scores, as `dsv41_model` runs them.
pub const index_stream_tile: u64 = wide_bytes.index_stream_tile;
/// Rows up to which the indexer scores a block with the scalar kernel, whole rows at a time.
pub const narrow_rows: u64 = 16;
/// The widest verify block, `t1` and 16 drafts: up to it a forward is a decode forward.
pub const verify_rows: u64 = 17;
/// Compile-time capacity of per-slot fixed owners (`PassFixed` slot arrays).
pub const max_joined_slots: usize = 64;
/// A row store grows by its length over this: slack is that fraction of the state, and each growth copies the store.
pub const rows_grow_div: u64 = 16;

pub const BosKind = enum {
    none,
    all,
    mixed,

    pub fn classify(ids: []const u32, bos: u32) BosKind {
        var count: usize = 0;
        for (ids) |id| count += @intFromBool(id == bos);
        return if (count == ids.len) .all else if (count == 0) .none else .mixed;
    }
};

pub fn drafterOn(config: anytype) bool {
    const c = ofPtr(config) orelse return false;
    return config.stream_mtp_head and c.dspark.block > 0;
}

var stochastic_draft_env: ?bool = null;
/// Test hook: overrides `stochasticDraftEnabled()` when non-null.
pub inline fn stochasticDraftForTestPtr() *?bool {
    return &@import("../test_seam_cells.zig").state().stochastic_draft_override;
}

/// True unless `SUSHI_DSV41_STOCHASTIC_DRAFT=0` explicitly disables stochastic DSpark drafting.
pub fn stochasticDraftEnabled() bool {
    if (comptime @import("build_options").test_seams) {
        if (stochasticDraftForTestPtr().*) |v| return v;
    }
    if (stochastic_draft_env) |v| return v;
    const v = if (std.c.getenv("SUSHI_DSV41_STOCHASTIC_DRAFT")) |raw| blk: {
        const s = std.mem.span(raw);
        break :blk !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off"));
    } else true;
    stochastic_draft_env = v;
    return v;
}

/// Pure parser for cumulative survival cutoff env vars (`SUSHI_DSV41_SURV_CUTOFF`,
/// `SUSHI_DSV41_VERIFY_MASK_TAU`): finite float in `(0.0, 1.0]` enables the cutoff,
/// while null/empty/`0`/`off`/`false`/out-of-range disables (`0.0`).
pub fn parseCutoffTau(raw: ?[]const u8) f32 {
    const text = raw orelse return 0.0;
    const s = std.mem.trim(u8, text, " \t\r\n");
    if (s.len == 0 or std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false")) return 0.0;
    const v = std.fmt.parseFloat(f32, s) catch return 0.0;
    if (!std.math.isFinite(v) or v <= 0.0 or v > 1.0) return 0.0;
    return v;
}

var surv_cutoff_env: ?f32 = null;
pub inline fn survCutoffForTestPtr() *?f32 {
    return &@import("../test_seam_cells.zig").state().surv_cutoff_override;
}

/// Opt-in cumulative survival cutoff (`SUSHI_DSV41_SURV_CUTOFF`, default off = `0.0`):
/// truncates DSpark verify rows whose cumulative survival `prod(p_1..p_k) < tau` before verify dispatch.
pub fn survCutoff() f32 {
    if (comptime @import("build_options").test_seams) {
        if (survCutoffForTestPtr().*) |v| return v;
    }
    if (surv_cutoff_env) |v| return v;
    const v = parseCutoffTau(if (std.c.getenv("SUSHI_DSV41_SURV_CUTOFF")) |raw| std.mem.span(raw) else null);
    surv_cutoff_env = v;
    return v;
}

var verify_mask_tau_env: ?f32 = null;
pub inline fn verifyMaskTauForTestPtr() *?f32 {
    return &@import("../test_seam_cells.zig").state().verify_mask_tau_override;
}

/// Opt-in in-graph MoE routing mask threshold (`SUSHI_DSV41_VERIFY_MASK_TAU`, default off = `0.0`):
/// during verify passes, low-survival tail rows copy the last kept row's MoE expert picks so expert
/// dedup skips loading dead-tail experts, while acceptance is strictly bounded to unmasked rows.
/// Row-copy multiplicity inflation can introduce ~1-ULP EXL3 `p1PreparedArm` drift under `SGS > 4`;
/// use `SUSHI_DSV41_SURV_CUTOFF` when strict `T=0` bit-exactness is required.
pub fn verifyMaskTau() f32 {
    if (comptime @import("build_options").test_seams) {
        if (verifyMaskTauForTestPtr().*) |v| return v;
    }
    if (verify_mask_tau_env) |v| return v;
    const v = parseCutoffTau(if (std.c.getenv("SUSHI_DSV41_VERIFY_MASK_TAU")) |raw| std.mem.span(raw) else null);
    verify_mask_tau_env = v;
    return v;
}

pub const vision_quant_group: u32 = 128;

pub fn visionQuantizesAtLoad(key: []const u8, bf16: bool, shape: []const u64) bool {
    if (!bf16 or shape.len != 2 or shape[1] % vision_quant_group != 0) return false;
    if (std.mem.eql(u8, key, "aligner.w1.weight") or std.mem.eql(u8, key, "aligner.w2.weight")) return true;
    if (!std.mem.startsWith(u8, key, "vision.blocks.")) return false;
    for ([_][]const u8{ ".attn.wqkv.weight", ".attn.wo.weight", ".mlp.w1.weight", ".mlp.w2.weight" }) |tail|
        if (std.mem.endsWith(u8, key, tail)) return true;
    return false;
}

pub fn visionQuantizedHeldBytes(out: u64, in: u64) u64 {
    return @import("../vision_common.zig").quantizedHeldBytes(out, in, vision_quant_group, true);
}

/// The rows a row store of `cap` rows that holds `used` has once it appends `n` (`dsv41_model.Rows.append`): as it is
/// while they fit, else the rows its request ends at (`goal`, the larger when the rows asked pass it) or, for a store no
/// request has bound (`goal` 0), the rows it needs or its capacity a sixteenth over, the larger, and at least 64.
pub fn grownRows(cap: u64, used: u64, n: u64, goal: u64) u64 {
    if (used + n <= cap) return cap;
    if (goal > 0) return @max(used + n, goal);
    return @max(used + n, @max(64, cap + cap / rows_grow_div));
}

/// The rows `dsv41_model.Rows.reserve` makes a store holding `used` rows: the slack its next append would have taken.
pub fn reservedRows(used: u64) u64 {
    return @max(64, used + @max(1, used / rows_grow_div));
}

fn refuse(comptime fmt: []const u8, args: anytype) error{UnsupportedDsv41Config} {
    log.err("deepseek_v41: " ++ fmt ++ "\n", args);
    return error.UnsupportedDsv41Config;
}

fn field(obj: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    const v = obj.get(key) orelse return null;
    return if (v == .null) null else v;
}

fn uint(comptime T: type, obj: std.json.ObjectMap, key: []const u8) !T {
    const v = field(obj, key) orelse return refuse("missing {s}", .{key});
    if (v != .integer) return refuse("{s} is not an integer", .{key});
    return std.math.cast(T, v.integer) orelse refuse("{s} is out of range", .{key});
}

fn num(obj: std.json.ObjectMap, key: []const u8) !f64 {
    const v = field(obj, key) orelse return refuse("missing {s}", .{key});
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => refuse("{s} is not a number", .{key}),
    };
}

fn str(obj: std.json.ObjectMap, key: []const u8) ![]const u8 {
    const v = field(obj, key) orelse return refuse("missing {s}", .{key});
    if (v != .string) return refuse("{s} is not a string", .{key});
    return v.string;
}

fn intList(obj: std.json.ObjectMap, key: []const u8) ![]const std.json.Value {
    const v = field(obj, key) orelse return refuse("missing {s}", .{key});
    if (v != .array) return refuse("{s} is not a list", .{key});
    return v.array.items;
}

fn layerMask(obj: std.json.ObjectMap, key: []const u8, layers: u32) !u64 {
    var mask: u64 = 0;
    for (try intList(obj, key)) |v| {
        if (v != .integer or v.integer < 0 or v.integer >= layers) return refuse("{s} names a layer outside the {d} backbone layers", .{ key, layers });
        mask |= @as(u64, 1) << @intCast(v.integer);
    }
    return mask;
}

fn parseDspark(text: std.json.ObjectMap, c: Config) !Dspark {
    var d: Dspark = .{};
    d.block = try uint(u32, text, "dspark_block_size");
    d.noise_id = try uint(u32, text, "dspark_noise_token_id");
    d.rank = try uint(u32, text, "dspark_markov_rank");
    d.experts = try uint(u32, text, "dspark_n_routed_experts");
    d.top_k = try uint(u32, text, "dspark_num_experts_per_tok");
    const targets = try intList(text, "dspark_target_layer_ids");
    if (targets.len == 0 or targets.len > max_targets) return refuse("{d} DSpark target layers", .{targets.len});
    for (targets, 0..) |v, i| {
        if (v != .integer or v.integer < 0 or v.integer >= c.layers) return refuse("dspark_target_layer_ids[{d}] is not a backbone layer", .{i});
        const lid: u32 = @intCast(v.integer);
        for (d.targets[0..i]) |prev| {
            if (prev == lid) return refuse("duplicate dspark_target_layer_ids entry {d}", .{lid});
        }
        d.targets[i] = lid;
    }
    d.n_targets = @intCast(targets.len);
    if (c.n_mtp == 0 or c.n_mtp > max_targets or d.block > max_block or d.rank == 0 or d.rank > std.math.maxInt(c_int) or d.experts == 0 or d.experts > 1024 or d.top_k == 0 or d.top_k > d.experts or d.noise_id >= c.vocab)
        return refuse("DSpark geometry (block {d}, {d} stages, rank {d}, experts {d}, top-k {d})", .{ d.block, c.n_mtp, d.rank, d.experts, d.top_k });
    return d;
}

fn parseVision(obj: std.json.ObjectMap) !Vision {
    const v: Vision = .{
        .layers = try uint(u32, obj, "num_hidden_layers"),
        .hidden = try uint(u32, obj, "hidden_size"),
        .heads = try uint(u32, obj, "num_attention_heads"),
        .inter = try uint(u32, obj, "intermediate_size"),
        .patch = try uint(u32, obj, "patch_size"),
        .rope_theta = if (field(obj, "rope_theta") != null) try num(obj, "rope_theta") else 10000,
        .downsample = try uint(u32, obj, "downsample_ratio"),
        .max_tokens = try uint(u32, obj, "max_image_tokens"),
        .min_pixels = try uint(u32, obj, "min_pixels"),
        .max_wh_ratio = if (field(obj, "max_wh_ratio") != null) try uint(u32, obj, "max_wh_ratio") else 0,
    };
    // The 2-D rotary splits a head into row and column halves of rotate-half pairs.
    const vision_dims_ok =
        (std.math.mul(u32, 3, std.math.mul(u32, v.patch, v.patch) catch 0) catch 0) != 0 and
        (std.math.mul(u32, v.hidden, std.math.mul(u32, v.downsample, v.downsample) catch 0) catch 0) != 0 and
        (std.math.mul(u32, 3, v.hidden) catch 0) != 0 and
        (std.math.mul(u32, 2, v.inter) catch 0) != 0;
    const max_image_tokens_cap: u32 = 1 << 20;
    const max_patches_ok = v.max_tokens >= 4 and v.max_tokens <= max_image_tokens_cap and
        v.maxPatches() <= std.math.maxInt(c_int);
    if (v.layers == 0 or v.hidden == 0 or v.heads == 0 or v.hidden % v.heads != 0 or v.headDim() % 4 != 0 or v.inter == 0 or v.patch == 0 or
        v.downsample == 0 or !max_patches_ok or !std.math.isFinite(v.rope_theta) or !(v.rope_theta > 0) or !vision_dims_ok)
        return refuse("vision geometry ({d} layers, hidden {d}, {d} heads, patch {d}, downsample {d}, max_tokens {d})", .{ v.layers, v.hidden, v.heads, v.patch, v.downsample, v.max_tokens });
    return v;
}

fn unwrapConfigPtr(c: anytype) @TypeOf(if (@typeInfo(@TypeOf(c)) == .pointer and @typeInfo(@typeInfo(@TypeOf(c)).pointer.child) == .pointer) c.* else c) {
    return if (@typeInfo(@TypeOf(c)) == .pointer and @typeInfo(@typeInfo(@TypeOf(c)).pointer.child) == .pointer) c.* else c;
}

pub fn of(c: anytype) ?Config {
    return if (unwrapConfigPtr(c).ownConfig(Config)) |p| p.* else null;
}

pub fn ofPtr(c: anytype) ?*const Config {
    return unwrapConfigPtr(c).ownConfig(Config);
}

pub fn ofMut(c: anytype) ?*Config {
    return unwrapConfigPtr(c).ownConfigMut(Config);
}

pub fn set(c: anytype, v: ?Config) void {
    const p = unwrapConfigPtr(c);
    if (v) |val| p.setOwnConfig(val) else p.clearOwnConfig();
}

/// The DeepSeek part of the parse, onto the shared `ModelConfig` (taken as `anytype`: this file stays free of `model.zig`).
pub fn parseFamily(config: anytype, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    var c = try parse(cfg_obj, root);
    // What a planner bills before the load probes its arms: the fused expand serves on the matrix-unit (NAX) GPUs.
    c.wide_arms = .of(true, sushi_trellis.kernels.gemmNaxOn());
    config.model_type = "deepseek_v41";
    config.weight_prefix = "";
    if (c.expert_dec != null) config.expert_tile_order = c.expert_tile_order else c.expert_tile_order = config.expert_tile_order;
    config.text_prompt_bos = config.bos_token_id;
    config.hidden_act = .silu;
    config.num_experts = c.experts;
    config.num_experts_per_tok = c.top_k;
    config.moe_intermediate_size = c.moe_inter;
    config.first_k_dense_replace = 0;
    config.rms_norm_eps = c.eps;
    config.has_vision = c.vision != null;
    if (c.vision) |v| {
        // The shared ViT geometry the media bills read.
        config.qv_depth = v.layers;
        config.qv_hidden = v.hidden;
        config.qv_heads = v.heads;
        config.qv_head_dim = v.headDim();
        config.qv_intermediate = v.inter;
        config.qv_out_hidden = c.dim;
        config.qv_patch = v.patch;
        config.qv_merge = v.downsample;
        config.qv_temporal_patch = 1;
    }
    if (root.get("trunk_quant")) |b| config.trunk_quant_rate = (try sushi_trellis.parseQuantBlock(b)).rate;
    config.setOwnConfig(c);
    config.serve_defaults = Config.serveDefaults(@TypeOf(config.serve_defaults));
}

/// DeepSeek-V4.1 recommended nucleus truncation (`top_p = 0.95`) when a checkpoint ships no `generation_config.json`.
/// Fills truncation only (never temperature), and only when null so explicit config/CLI/request overrides always win.
pub fn samplingDefaults(config: anytype) void {
    if (config.gen_top_p == null) config.gen_top_p = 0.95;
}

/// `text` is `text_config` (or the root of a flat config), `root` the file's top level.
pub fn parse(text: std.json.ObjectMap, root: std.json.ObjectMap) !Config {
    var c: Config = .{};
    c.vocab = try uint(u32, text, "vocab_size");
    c.dim = try uint(u32, text, "hidden_size");
    c.layers = try uint(u32, text, "num_hidden_layers");
    c.heads = try uint(u32, text, "num_attention_heads");
    c.head_dim = try uint(u32, text, "head_dim");
    c.rope_dim = try uint(u32, text, "qk_rope_head_dim");
    c.q_lora = try uint(u32, text, "q_lora_rank");
    c.o_lora = try uint(u32, text, "o_lora_rank");
    c.o_groups = try uint(u32, text, "o_groups");
    c.window = try uint(u32, text, "sliding_window");
    c.eps = @floatCast(try num(text, "rms_norm_eps"));
    c.max_pos = try uint(u32, text, "max_position_embeddings");
    c.experts = try uint(u32, text, "n_routed_experts");
    if (field(text, "bos_token_id") orelse field(root, "bos_token_id")) |v| {
        if (v == .integer) c.bos_token_id = std.math.cast(u32, v.integer);
    }
    if (root.get("non_bos_expert_mask") orelse text.get("non_bos_expert_mask")) |v| {
        try c.non_bos_mask.read(v, c.layers, c.experts);
        if (c.non_bos_mask.has_any and (c.bos_token_id orelse c.vocab) >= c.vocab)
            return refuse("non_bos_expert_mask requires a valid bos_token_id", .{});
    }
    c.top_k = try uint(u32, text, "num_experts_per_tok");
    c.moe_inter = try uint(u32, text, "moe_intermediate_size");
    c.swiglu_limit = @floatCast(try num(text, "swiglu_limit"));
    c.route_scale = @floatCast(try num(text, "routed_scaling_factor"));
    c.norm_topk = if (field(text, "norm_topk_prob")) |v| (v == .bool and v.bool) else true;
    c.rope_theta = try num(text, "rope_theta");
    c.compress_rope_theta = try num(text, "compress_rope_theta");
    const rs_val = field(text, "rope_scaling") orelse return refuse("missing rope_scaling", .{});
    if (rs_val != .object) return refuse("rope_scaling is not an object", .{});
    const rs = rs_val.object;
    if (!std.mem.eql(u8, try str(rs, "rope_type"), "yarn")) return refuse("rope_scaling.rope_type is not yarn", .{});
    c.yarn_factor = try num(rs, "factor");
    c.beta_fast = try num(rs, "beta_fast");
    c.beta_slow = try num(rs, "beta_slow");
    c.yarn_orig = try uint(u32, rs, "original_max_position_embeddings");

    if (!std.mem.eql(u8, try str(text, "scoring_func"), "sqrtsoftplus")) return refuse("scoring_func is not sqrtsoftplus", .{});
    if (!std.mem.eql(u8, try str(text, "topk_method"), "noaux_tc")) return refuse("topk_method is not noaux_tc", .{});
    if (!std.mem.eql(u8, try str(text, "hidden_act"), "silu")) return refuse("hidden_act is not silu", .{});
    if ((try uint(u32, text, "n_shared_experts")) != 1) return refuse("n_shared_experts is not 1", .{});
    if ((try uint(u32, text, "num_key_value_heads")) != 1) return refuse("num_key_value_heads is not 1", .{});
    if (field(text, "attention_bias")) |v| if (v == .bool and v.bool) return refuse("attention_bias is on", .{});

    const max_c_int: u32 = std.math.maxInt(c_int);
    const yarn_f32: f32 = @floatCast(c.yarn_factor);
    const rope_theta_f32: f32 = @floatCast(c.rope_theta);
    const comp_theta_f32: f32 = @floatCast(c.compress_rope_theta);
    const q_proj_dim = std.math.mul(u64, c.heads, c.head_dim) catch std.math.maxInt(u64);
    const o_lora_dim = std.math.mul(u64, c.o_groups, c.o_lora) catch std.math.maxInt(u64);
    const hc_dim = std.math.mul(u64, 4, c.dim) catch std.math.maxInt(u64);
    if (c.vocab == 0 or c.vocab > max_c_int or c.layers == 0 or c.layers > max_layers or
        c.dim == 0 or c.dim > max_c_int or hc_dim > max_c_int or
        c.heads == 0 or c.heads > max_c_int or c.head_dim == 0 or c.head_dim > max_head_dim or q_proj_dim > max_c_int or
        c.q_lora == 0 or c.q_lora > max_c_int or c.o_lora == 0 or c.o_lora > max_c_int or o_lora_dim > max_c_int or
        c.moe_inter == 0 or c.moe_inter > max_c_int or c.max_pos == 0 or c.max_pos > max_c_int or
        c.rope_dim == 0 or c.rope_dim > max_rope_dim or c.rope_dim > c.head_dim or c.rope_dim % 2 != 0 or c.window == 0 or c.window > max_window or
        c.experts == 0 or c.experts > std.math.maxInt(u16) or c.top_k == 0 or c.top_k > c.experts or c.o_groups == 0 or c.heads % c.o_groups != 0 or
        !std.math.isFinite(c.eps) or !(c.eps > 0) or !std.math.isFinite(c.swiglu_limit) or !(c.swiglu_limit < max_swiglu_limit) or !(c.swiglu_limit >= min_swiglu_limit) or !std.math.isFinite(c.route_scale) or
        !std.math.isFinite(rope_theta_f32) or !(rope_theta_f32 > 0) or
        !std.math.isFinite(comp_theta_f32) or !(comp_theta_f32 > 0) or
        !std.math.isFinite(yarn_f32) or !(yarn_f32 > 0) or !std.math.isFinite(1.0 / yarn_f32) or
        !std.math.isFinite(c.beta_fast) or !std.math.isFinite(c.beta_slow) or
        c.dim % 32 != 0 or c.head_dim % 32 != 0 or c.q_lora % 32 != 0)
        return refuse("geometry (layers {d}, dim {d}, heads {d}, head_dim {d}, rope {d}, experts {d}, top-k {d})", .{ c.layers, c.dim, c.heads, c.head_dim, c.rope_dim, c.experts, c.top_k });

    const ratios = try intList(text, "compress_ratios");
    if (ratios.len < c.layers) return refuse("compress_ratios lists {d} layers for {d}", .{ ratios.len, c.layers });
    for (ratios[0..c.layers], 0..) |v, l| {
        if (v != .integer or v.integer < 0 or v.integer > 128) return refuse("compress_ratios[{d}] is not a ratio", .{l});
        c.ratios[l] = @intCast(v.integer);
    }
    c.kv_sources = try layerMask(text, "kv_source_layer_ids", c.layers);
    c.index_sources = try layerMask(text, "index_source_layer_ids", c.layers);
    c.index_heads = try uint(u32, text, "index_n_heads");
    c.index_head_dim = try uint(u32, text, "index_head_dim");
    c.index_topk = try uint(u32, text, "index_topk");
    const idx_proj_dim = std.math.mul(u64, c.index_heads, c.index_head_dim) catch std.math.maxInt(u64);
    if (c.index_heads > max_c_int or c.index_head_dim > max_index_head_dim or idx_proj_dim > max_c_int or c.index_topk > max_index_topk)
        return refuse("index geometry (heads {d}, head_dim {d}, top-k {d})", .{ c.index_heads, c.index_head_dim, c.index_topk });
    if (field(text, "candidate_source_layer_id")) |v| {
        if (v != .integer) return refuse("candidate_source_layer_id is not an integer", .{});
        c.cand_source = std.math.cast(i32, v.integer) orelse return refuse("candidate_source_layer_id is out of range", .{});
        c.cand_blocks = try uint(u32, text, "candidate_topk_blocks");
        c.cand_block_size = try uint(u32, text, "candidate_block_size");
    }

    // A compressed layer reads the latest KV source at or below it and, when it has its own indexer
    // or borrows one, the latest index source and index-key owner: each must exist.
    for (0..c.layers) |l| {
        const compressed = c.ratios[l] > 0;
        const kv = c.isKvSource(l);
        const ix = c.isIndexSource(l);
        if ((kv or ix) and !compressed) return refuse("layer {d} is a source but has no compression ratio", .{l});
        if (c.isOwner(l) and c.index_head_dim % 32 != 0) return refuse("index_head_dim {d} is not a multiple of 32", .{c.index_head_dim});
        if (!compressed) continue;
        const through_layer = (@as(u64, 2) << @intCast(l)) -% 1;
        if (c.kv_sources & through_layer == 0) return refuse("layer {d} compresses with no KV source below it", .{l});
        if (c.index_sources & through_layer == 0) return refuse("layer {d} compresses with no index source below it", .{l});
        const kv_src = c.latest(l, Config.isKvSource);
        if (c.ratios[l] != c.ratios[kv_src]) return refuse("layer {d} ratio {d} disagrees with KV source {d} ratio {d}", .{ l, c.ratios[l], kv_src, c.ratios[kv_src] });
        const ix_src = c.latest(l, Config.isIndexSource);
        if (c.ratios[l] != c.ratios[ix_src]) return refuse("layer {d} ratio {d} disagrees with index source {d} ratio {d}", .{ l, c.ratios[l], ix_src, c.ratios[ix_src] });
        if (ix) {
            if (c.kv_sources & c.index_sources & through_layer == 0) return refuse("index source {d} has no index-key owner below it", .{l});
            const owner = c.latest(l, Config.isOwner);
            if (c.ratios[l] != c.ratios[owner]) return refuse("index source {d} ratio {d} disagrees with index-key owner {d} ratio {d}", .{ l, c.ratios[l], owner, c.ratios[owner] });
        }
    }
    if (c.cand_source >= 0) {
        const cs: usize = @intCast(c.cand_source);
        if (cs >= c.layers or !c.isIndexSource(cs)) return refuse("candidate source {d} is not an index source", .{c.cand_source});
        if (c.cand_blocks == 0 or c.cand_block_size == 0) return refuse("candidate source without blocks", .{});
        const cand_span = std.math.mul(u32, c.cand_blocks, c.cand_block_size) catch return refuse("candidate span overflows u32", .{});
        if (cand_span > max_cand_span) return refuse("candidate span {d} exceeds {d}", .{ cand_span, max_cand_span });
    }
    if (c.index_sources != 0) {
        if (c.index_heads == 0 or c.index_head_dim == 0 or c.index_topk == 0) return refuse("an index source without index geometry", .{});
        if (c.rope_dim > c.index_head_dim) return refuse("qk_rope_head_dim ({d}) exceeds index_head_dim ({d})", .{ c.rope_dim, c.index_head_dim });
    }

    c.hc_mult = try uint(u32, text, "hc_mult");
    c.hc_iters = try uint(u32, text, "hc_sinkhorn_iters");
    c.hc_eps = @floatCast(try num(text, "hc_eps"));
    if (c.hc_mult != 4 or c.hc_iters == 0 or c.hc_iters > 100 or !std.math.isFinite(c.hc_eps) or !(c.hc_eps > 0)) return refuse("hyper-connection geometry (mult {d}, {d} iterations)", .{ c.hc_mult, c.hc_iters });

    if (field(text, "engram_layer_ids")) |ids| {
        if (ids != .array) return refuse("engram_layer_ids is not a list", .{});
        if (ids.array.items.len > max_engram) return refuse("{d} engram layers", .{ids.array.items.len});
        const rows = try intList(text, "engram_num_embeddings");
        if (rows.len != ids.array.items.len) return refuse("{d} engram tables for {d} layers", .{ rows.len, ids.array.items.len });
        var e: Engram = .{ .n = @intCast(ids.array.items.len) };
        for (ids.array.items, rows, 0..) |l, r, i| {
            if (l != .integer or l.integer < 0 or l.integer >= c.layers or r != .integer or r.integer <= 0) return refuse("engram layer {d}", .{i});
            e.layers[i] = @intCast(l.integer);
            // DeepSeek's engram.py draws a module's multipliers from its layer index, with no seed.
            e.hash_ids[i] = @intCast(l.integer);
            e.rows[i] = @intCast(r.integer);
        }
        if (e.n > 0) {
            e.max_ngram = try uint(u32, text, "engram_max_ngram_size");
            e.vocab_size = try uint(u64, text, "engram_vocab_size");
            e.heads = try uint(u32, text, "engram_n_heads");
            e.head_dim = try uint(u32, text, "engram_head_dim");
            e.pad_id = try uint(u32, text, "engram_pad_token_id");
            e.compressed_vocab = try uint(u32, text, "engram_compressed_vocab_size");
            if (e.max_ngram < 2 or e.max_ngram > max_ngram or e.heads == 0 or e.heads > max_heads or
                e.head_dim == 0 or e.head_dim > max_c_int / 2 or e.head_dim % 32 != 0 or
                e.compressed_vocab == 0 or e.compressed_vocab > max_c_int or e.vocab_size == 0)
                return refuse("engram geometry ({d}-grams, {d} heads x {d})", .{ e.max_ngram, e.heads, e.head_dim });
            for (0..e.n) |i| {
                const stride = std.math.mul(u32, 10007, e.hash_ids[i]) catch return refuse("engram seed overflow", .{});
                _ = std.math.add(u32, e.seed, stride) catch return refuse("engram seed overflow", .{});
            }
        }
        c.engram = e;
    }

    if (field(text, "num_nextn_predict_layers")) |v| if (v == .integer and v.integer > 0) {
        const n_mtp = std.math.cast(u32, v.integer) orelse return refuse("num_nextn_predict_layers {d} is out of range", .{v.integer});
        if (n_mtp > max_targets) return refuse("num_nextn_predict_layers {d} exceeds max {d}", .{ n_mtp, max_targets });
        c.n_mtp = n_mtp;
        if (c.layers + c.n_mtp > max_layers)
            return refuse("layers ({d}) + num_nextn_predict_layers ({d}) exceeds max {d}", .{ c.layers, c.n_mtp, max_layers });
    };
    if (field(text, "dspark_block_size")) |v| {
        if (v == .integer and v.integer > 0) c.dspark = try parseDspark(text, c);
    }
    if (field(root, "image_token_id")) |v| if (v == .integer and v.integer > 0) {
        c.image_token_id = std.math.cast(u32, v.integer) orelse return refuse("image_token_id {d} is out of range", .{v.integer});
    };
    if (field(root, "vision_config")) |v| if (v == .object and c.image_token_id != 0) {
        c.vision = try parseVision(v.object);
    };
    if (field(root, "expert_quant") != null) {
        const spec = try sushi_trellis.parseExpertQuant(root);
        if (!spec.codebook.hasTable()) return refuse("a quant block names {s}, not an STQ codebook", .{@tagName(spec.codebook)});
        c.expert_dec = .{ .codebook = spec.codebook, .window = spec.window, .table = spec.table };
        c.expert_tile_order = spec.tile_order;
        // The trellis chain clamps at a whole limit.
        if (c.swiglu_limit != @round(c.swiglu_limit) or c.swiglu_limit < 1 or c.swiglu_limit > 128)
            return refuse("swiglu_limit {d} is not a whole number in 1..128, which STQ experts need", .{c.swiglu_limit});
    }
    if (field(root, "trunk_quant")) |b| c.trunk_dec = try stqDecode(b);
    return c;
}

fn stqDecode(block: std.json.Value) !sushi_trellis.format.Decode {
    const spec = try sushi_trellis.parseQuantBlock(block);
    if (!spec.codebook.hasTable()) return refuse("a quant block names {s}, not an STQ codebook", .{@tagName(spec.codebook)});
    return .{ .codebook = spec.codebook, .window = spec.window, .table = spec.table };
}

/// The config of the checkpoint in `dir_path`.
pub fn readFile(io: std.Io, gpa: std.mem.Allocator, dir_path: []const u8) !Config {
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
    defer dir.close(io);
    const raw = try dir.readFileAlloc(io, "config.json", gpa, .limited(1 << 20));
    defer gpa.free(raw);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return refuse("config.json is not an object", .{});
    const root = parsed.value.object;
    const text = if (root.get("text_config")) |t| (if (t == .object) t.object else return refuse("text_config is not an object", .{})) else root;
    return parse(text, root);
}

const testing = std.testing;

test "dsv41 bills: a token costs its compressed rows" {
    const c = try parseText(release_config);
    // KV sources and index owners 2, 8, 14 compress 2:1 and 20 keeps a row per token: main rows 288 B, index keys
    // 68 B, the release's 890 B per token.
    try testing.expectEqual(@as(u64, 890), c.stateBytesPerToken());
    // 40 bf16 window rings of 128 rows and the open pooling group of the three 2:1 sources.
    try testing.expectEqual(@as(u64, 40 * 128 * 512 * 2 + 3 * 512 * 4 * 2), c.stateFixedBytes(false));
    // Optional `--kv-quant 8` (`sym_i8_gs16`): 576 B/row (+288 B/row * 2.5 rows/tok = +720 B/tok -> 1610 B/tok).
    var c_i8 = c;
    c_i8.comp_i8 = true;
    c_i8.comp_i8_group = default_sym_i8_group;
    try testing.expectEqual(@as(u64, 288), c.compRowBytesFor());
    try testing.expectEqual(@as(u64, 576), c_i8.compRowBytesFor());
    try testing.expectEqual(@as(u64, 1610), c_i8.stateBytesPerToken());
    try testing.expect(c_i8.stateReservedBytes(true, 1024) > c.stateReservedBytes(true, 1024));
    try testing.expect(c_i8.keptStoreBytes(1024) > c.keptStoreBytes(1024));
}

test "dsv41 forward cap: a wide forward's row term is the shape sum of its widest layer's tensors, for the tiny fixture's geometry and the release's" {
    var tiny = try parseText(stq_tiny_config);
    tiny.rate_groups = 3;
    const rel_stq = try releaseStqForTest();
    const rel = try parseText(release_config);
    const trellis_kernels = @import("sushi_trellis").kernels;
    const was_i8 = trellis_kernels.int8PrefillForcePtr().*;
    defer trellis_kernels.int8PrefillForcePtr().* = was_i8;
    const was_moe = trellis_kernels.int8MoeForcePtr().*;
    defer trellis_kernels.int8MoeForcePtr().* = was_moe;
    const Case = struct { c: *const Config, rows: u64, shapes: u64, i8_shapes: u64 };
    // At `parseText`'s arms, the served kernels'. The tiny: layer 2 (Engram, KV source and index owner) at its routed chain over six pools; its trace at three
    // pools reads these less the three spill pools. The release: layer 14 (the same roles) over ten pools (the STQ
    // pack's combined chain) or the FP4 experts' sorted gather.
    const cases = [_]Case{
        .{ .c = &tiny, .rows = 512, .shapes = 18_890_752, .i8_shapes = 18_841_600 },
        .{ .c = &tiny, .rows = 2048, .shapes = 58_998_784, .i8_shapes = 53_444_608 },
        .{ .c = &tiny, .rows = 8192, .shapes = 234_749_952, .i8_shapes = 212_320_256 },
        .{ .c = &rel_stq, .rows = 363, .shapes = 410_353_664, .i8_shapes = 372_441_088 },
        .{ .c = &rel_stq, .rows = 2048, .shapes = 2_199_404_544, .i8_shapes = 2_027_307_008 },
        .{ .c = &rel_stq, .rows = 4096, .shapes = 4_397_432_832, .i8_shapes = 4_054_810_624 },
        .{ .c = &rel_stq, .rows = 8192, .shapes = 8_787_296_256, .i8_shapes = 8_109_916_160 },
        .{ .c = &rel, .rows = 2048, .shapes = 1_257_570_304, .i8_shapes = 1_207_369_728 },
    };
    const exl3_dev = @import("sushi_trellis").device;
    for (cases) |k| {
        {
            const nax = exl3_dev.forceMatrix(true);
            defer nax.end();
            trellis_kernels.int8PrefillForcePtr().* = true;
            trellis_kernels.int8MoeForcePtr().* = true;
            const got_i8 = k.c.forwardCap(k.rows, k.rows) - bills_policy.BILL_MARGIN_BYTES;
            errdefer std.debug.print("{d} rows i8: shape sum {d}\n", .{ k.rows, got_i8 });
            try testing.expectEqual(k.i8_shapes, got_i8);
        }
        {
            const no_nax = exl3_dev.forceMatrix(false);
            defer no_nax.end();
            trellis_kernels.int8PrefillForcePtr().* = true;
            trellis_kernels.int8MoeForcePtr().* = true;
            const got_nonax = k.c.forwardCap(k.rows, k.rows) - bills_policy.BILL_MARGIN_BYTES;
            errdefer std.debug.print("{d} rows non-nax: shape sum {d}\n", .{ k.rows, got_nonax });
            try testing.expectEqual(k.shapes, got_nonax);
        }
        {
            const no_nax = exl3_dev.forceMatrix(false);
            defer no_nax.end();
            trellis_kernels.int8PrefillForcePtr().* = false;
            trellis_kernels.int8MoeForcePtr().* = false;
            const got_f16 = k.c.forwardCap(k.rows, k.rows) - bills_policy.BILL_MARGIN_BYTES;
            errdefer std.debug.print("{d} rows f16: shape sum {d}\n", .{ k.rows, got_f16 });
            try testing.expectEqual(k.shapes, got_f16);
        }
    }
}

test "dsv41 forward cap: a resident plan's route makes no spill pool, so its wide forward bills the cache pools alone, never past the streamed worst case" {
    var tiny = try parseText(stq_tiny_config);
    tiny.rate_groups = 3;
    var rel_stq = try releaseStqForTest();
    const trellis_kernels = @import("sushi_trellis").kernels;
    const was_i8 = trellis_kernels.int8PrefillForcePtr().*;
    defer trellis_kernels.int8PrefillForcePtr().* = was_i8;
    const was_moe = trellis_kernels.int8MoeForcePtr().*;
    defer trellis_kernels.int8MoeForcePtr().* = was_moe;
    const Case = struct { c: *Config, rows: u64, shapes: u64, i8_shapes: u64, attn_wins_streamed: bool = false };
    const cases = [_]Case{
        .{ .c = &tiny, .rows = 512, .shapes = 18_890_752, .i8_shapes = 18_841_600, .attn_wins_streamed = true },
        .{ .c = &tiny, .rows = 2048, .shapes = 48_119_808, .i8_shapes = 47_923_200 },
        .{ .c = &tiny, .rows = 8192, .shapes = 184_713_216, .i8_shapes = 173_572_096 },
        .{ .c = &rel_stq, .rows = 363, .shapes = 249_626_624, .i8_shapes = 229_490_688 },
        .{ .c = &rel_stq, .rows = 2048, .shapes = 1_325_875_200, .i8_shapes = 1_256_816_640 },
        .{ .c = &rel_stq, .rows = 4096, .shapes = 2_650_472_448, .i8_shapes = 2_513_911_808 },
        .{ .c = &rel_stq, .rows = 8192, .shapes = 5_293_359_104, .i8_shapes = 5_028_085_760 },
    };
    const exl3_dev = @import("sushi_trellis").device;
    for ([_]bool{ true, false }) |i8_on| {
        const nax = exl3_dev.forceMatrix(i8_on);
        defer nax.end();
        trellis_kernels.int8PrefillForcePtr().* = i8_on;
        trellis_kernels.int8MoeForcePtr().* = i8_on;
        for (cases) |k| {
            k.c.spill_pools = true;
            const streamed = k.c.forwardCap(k.rows, k.rows) - bills_policy.BILL_MARGIN_BYTES;
            k.c.spill_pools = false;
            const got = k.c.forwardCap(k.rows, k.rows) - bills_policy.BILL_MARGIN_BYTES;
            const want = if (i8_on) k.i8_shapes else k.shapes;
            errdefer std.debug.print("{d} rows (i8={}): resident shape sum {d}, streamed {d}\n", .{ k.rows, i8_on, got, streamed });
            try testing.expectEqual(want, got);
            try testing.expectEqual(wide_bytes.bytesAt(k.c, k.rows, k.rows, k.c.rate_groups), got);
            if (k.attn_wins_streamed) try testing.expectEqual(streamed, got) else try testing.expect(got < streamed);
        }
    }
}

test "dsv41 forward cap: each config bills its own wide arms, whichever was priced or loaded before it" {
    const rows: u64 = 8192;
    var chain = try parseText(stq_tiny_config);
    chain.rate_groups = 3;
    chain.wide_arms = .of(false, true);
    var fused = chain;
    fused.wide_arms = .of(true, true);
    const chain_cap = chain.forwardCap(rows, rows);
    const fused_cap = fused.forwardCap(rows, rows);
    errdefer std.debug.print("chain arms {d}, kernel arms {d}\n", .{ chain_cap, fused_cap });
    // The chains' planes: four f32 `[L,hc,D]` and an f32 `[L,D]` per expand, eight f32 `[L,hc,D]` in the Engram write.
    try testing.expect(chain_cap > fused_cap);
    try testing.expectEqual(chain_cap, chain.forwardCap(rows, rows));
    try testing.expectEqual(fused_cap, fused.forwardCap(rows, rows));
}

test "dsv41 prefill width: a request starts at 8192 rows on every chip, the router's tile a whole number of times" {
    for ([_][]const u8{ "Apple M5 Ultra", "Apple M5 Max", "Apple M1 Max", "" }) |chip| {
        try testing.expectEqual(@as(u32, 8192), prefillWidthFor(chip));
        try testing.expectEqual(@as(u64, 0), prefillWidthFor(chip) % gate_tile_rows);
    }
}

test "dsv41 forward cap: a joined decode forward bills each request's one-row cap, the fixed bytes once" {
    const c = try parseText(release_config);
    for ([_]u64{ 1, 4096, 1 << 20 }) |seq| try testing.expectEqual(c.forwardCap(1, seq), c.joinedCap(&.{seq}));
    try testing.expectEqual(c.forwardCap(1, 4096) + c.forwardCap(1, 90_000) - cap_fixed_bytes, c.joinedCap(&.{ 4096, 90_000 }));
    try testing.expectEqual(3 * c.forwardCap(1, 9_000) - 2 * cap_fixed_bytes, c.joinedCap(&.{ 9_000, 9_000, 9_000 }));
    // Past narrow_rows (16), joinedGroupsCap triggers wide-MoE transient sizing starting at total_rows == 17.
    const rows17 = [_]u64{ 4, 4, 3, 3, 3 };
    const seqs17 = [_]u64{ 4096, 4096, 4096, 4096, 4096 };
    try testing.expect(c.joinedGroupsCap(&rows17, &seqs17) >= wide_bytes.bytes(&c, 17, 4096) +| bills_policy.BILL_MARGIN_BYTES);
    const rows32 = [_]u64{ 4, 4, 4, 4, 4, 4, 4, 4 };
    const seqs32 = [_]u64{ 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096 };
    try testing.expect(c.joinedGroupsCap(&rows32, &seqs32) >= wide_bytes.bytes(&c, 32, 4096) +| bills_policy.BILL_MARGIN_BYTES);
}

test "dsv41 forward cap: grows with the rows, a decode block's with the context, a chunk's tail merge is priced, and 1M fits" {
    const c = try releaseStqForTest();
    const m: u64 = 1 << 20;
    try testing.expect(c.forwardCap(2048, 9_000) > c.forwardCap(1024, 9_000));
    try testing.expect(c.forwardCap(verify_rows, m) > c.forwardCap(1, 9_000));
    try testing.expect(c.forwardCap(verify_rows, m) * 3 < c.forwardCap(2048, m));
    // A prompt's widest forward is a chunk with the longest tail it absorbs; one 300 rows past a chunk runs them whole.
    try testing.expectEqual(c.forwardCap(2048 + 511, m), c.chunkCap(2048, m));
    try testing.expectEqual(c.forwardCap(2348, 2349), c.chunkCap(2048, 2349));
    // A prompt shorter than the chunk cannot run more rows than it has.
    try testing.expectEqual(c.forwardCap(100, 100), c.chunkCap(2048, 100));
    // A request's row stores are made whole at its last row, so a cap's slope in the context is the decode block's scores
    // alone, and a prefill-width cap has none.
    const slope = (c.forwardCap(1, m) - c.forwardCap(1, 9_000)) / (m - 9_000);
    try testing.expectEqual(narrow_rows * 4 * score_copies, slope);
    try testing.expectEqual(c.forwardCap(2048, 9_000), c.forwardCap(2048, m));
    // The extrapolation to 1M context: a decode forward under 1.05 GB, a tail-merged 2048-row chunk under 7.2 GB.
    try testing.expect(c.forwardCap(verify_rows, m) < 1_050_000_000);
    try testing.expect(c.chunkCap(2048, m) < 7_200_000_000);
}

/// The V4.1-Flash release's `config.json` (owned in leaf `dsv41_fixtures.zig` so `chat_registry` stays pure-CPU).
pub const release_config = @import("dsv41_fixtures.zig").config;

/// The release as its STQ pack serves it (`DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw`): trellis experts and trunk, and
/// five rate groups at its widest layer.
pub fn releaseStqForTest() !Config {
    var c = try parseText(release_config);
    const quant =
        \\{"expert_quant": {"format": "stq", "k": 2.5, "codebook": "pair1", "window": 16, "codebook_table": "pair1-w16-v1", "codebook_digest": "c089b4eb"},
        \\ "trunk_quant": {"format": "stq", "k": 6, "codebook": "spec1", "window": 15, "codebook_table": "spec1-w15", "codebook_digest": "37f72431"}}
    ;
    const a = if (@import("builtin").is_test) testing.allocator else std.heap.c_allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, quant, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.TestUnexpectedResult;
    const blocks = parsed.value.object;
    c.expert_dec = try stqDecode(blocks.get("expert_quant").?);
    c.trunk_dec = try stqDecode(blocks.get("trunk_quant").?);
    c.rate_groups = 5;
    c.expert_tile_order = .pair_major;
    return c;
}

/// `DSV41_STQ_TINY`'s config: the release's layout of layers at a tiny width, three rate groups a layer.
pub const stq_tiny_config =
    \\{"model_type": "deepseek_v41", "image_token_id": 129264,
    \\ "text_config": {"vocab_size": 256, "hidden_size": 256, "moe_intermediate_size": 128, "num_hidden_layers": 8,
    \\  "num_attention_heads": 2, "num_key_value_heads": 1, "hidden_act": "silu", "head_dim": 128, "qk_rope_head_dim": 16,
    \\  "q_lora_rank": 128, "o_lora_rank": 128, "o_groups": 2, "swiglu_limit": 1.0, "rms_norm_eps": 1e-20,
    \\  "max_position_embeddings": 128, "rope_theta": 10000.0,
    \\  "rope_scaling": {"rope_type": "yarn", "factor": 4, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 64},
    \\  "n_routed_experts": 8, "n_shared_experts": 1, "num_experts_per_tok": 3, "scoring_func": "sqrtsoftplus",
    \\  "topk_method": "noaux_tc", "norm_topk_prob": true, "routed_scaling_factor": 1.5, "sliding_window": 8,
    \\  "compress_ratios": [0, 0, 2, 2, 2, 1, 1, 1, 0, 0, 0], "compress_rope_theta": 40000.0, "kv_source_layer_ids": [2, 5],
    \\  "index_source_layer_ids": [2, 5, 7], "index_n_heads": 8, "index_head_dim": 128, "index_topk": 4,
    \\  "candidate_source_layer_id": 5, "candidate_topk_blocks": 3, "candidate_block_size": 2, "hc_mult": 4,
    \\  "hc_sinkhorn_iters": 20, "hc_eps": 1e-06, "engram_layer_ids": [1, 2], "engram_max_ngram_size": 4,
    \\  "engram_vocab_size": 50, "engram_n_heads": 2, "engram_head_dim": 64, "engram_pad_token_id": 2,
    \\  "engram_compressed_vocab_size": 256, "engram_num_embeddings": [384, 552], "num_nextn_predict_layers": 3,
    \\  "dspark_block_size": 4, "dspark_noise_token_id": 255, "dspark_target_layer_ids": [5, 6, 7], "dspark_markov_rank": 32,
    \\  "dspark_n_routed_experts": 4, "dspark_num_experts_per_tok": 2},
    \\ "expert_quant": {"format": "stq", "k": 4.0, "codebook": "pair1", "window": 16, "codebook_table": "pair1-w16-v1", "codebook_digest": "c089b4eb"},
    \\ "trunk_quant": {"format": "stq", "k": 6.0, "codebook": "spec1", "window": 15, "codebook_table": "spec1-w15", "codebook_digest": "37f72431"}}
;

/// Test fixtures elsewhere (the server's bills) parse the release config through it.
pub fn parseText(json: []const u8) !Config {
    const a = if (@import("builtin").is_test) testing.allocator else std.heap.c_allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    var c = try parse(root.get("text_config").?.object, root);
    // A fixture prices the served kernels' arms on every box; a test of another arm sets its own.
    c.wide_arms = .kernels;
    return c;
}

test "dsv41 config: the V4.1-Flash release parses to its geometry" {
    const c = try parseText(release_config);
    try testing.expectEqual(@as(u32, 40), c.layers);
    try testing.expectEqual(@as(u32, 5120), c.dim);
    try testing.expectEqual(@as(u32, 512), c.head_dim);
    try testing.expectEqual(@as(u32, 64), c.rope_dim);
    try testing.expectEqual(@as(u32, 384), c.experts);
    try testing.expectEqual(@as(u32, 6), c.top_k);
    try testing.expectEqual(@as(u8, 2), c.ratios[2]);
    try testing.expectEqual(@as(u8, 1), c.ratios[39]);
    try testing.expectEqual(@as(u64, (1 << 2) | (1 << 8) | (1 << 14) | (1 << 20)), c.kv_sources);
    try testing.expectEqual(@as(u64, (1 << 2) | (1 << 8) | (1 << 14) | (1 << 20) | (1 << 24) | (1 << 28) | (1 << 32) | (1 << 36)), c.index_sources);
    try testing.expect(c.isOwner(20) and !c.isOwner(24) and c.isIndexSource(24));
    try testing.expectEqual(@as(usize, 20), c.latest(25, Config.isOwner));
    try testing.expectEqual(@as(i32, 20), c.cand_source);
    try testing.expectEqual(@as(u32, 2048), c.cand_blocks);
    try testing.expectEqual(@as(u32, 2), c.engram.n);
    try testing.expectEqual(@as(u32, 14), c.engram.layers[1]);
    try testing.expectEqual(@as(u64, 384016682), c.engram.rows[1]);
    try testing.expectEqual(@as(u32, 24), c.engram.cols());
    try testing.expectEqual(@as(?usize, 1), c.engram.layerAt(14));
    try testing.expectEqual(@as(u32, 3), c.n_mtp);
    try testing.expectEqual(@as(u32, 5), c.dspark.block);
    try testing.expectEqual(@as(u32, 128799), c.dspark.noise_id);
    try testing.expectEqualSlices(u32, &.{ 37, 38, 39 }, c.dspark.targets[0..c.dspark.n_targets]);
    try testing.expectEqual(@as(u32, 256), c.dspark.rank);
    try testing.expectEqual(@as(u32, 128), c.dspark.experts);
    try testing.expectEqual(@as(u32, 3), c.dspark.top_k);
    const v = c.vision.?;
    try testing.expectEqual(@as(u32, 32), v.layers);
    try testing.expectEqual(@as(u32, 64), v.headDim());
    try testing.expectEqual(@as(u32, 2816), v.inter);
    try testing.expectEqual(@as(u32, 14), v.patch);
    try testing.expectEqual(@as(u32, 3), v.downsample);
    try testing.expectEqual(@as(u32, 1024), v.max_tokens);
    try testing.expectEqual(@as(u32, 295936), v.min_pixels);
    try testing.expectEqual(@as(u32, 0), v.max_wh_ratio);
    try testing.expectEqual(@as(u64, 9 * 1022), v.maxPatches());
    try testing.expectEqual(@as(u32, 129264), c.image_token_id);
    try testing.expectEqual(@as(f64, 160000), c.compress_rope_theta);
    try testing.expectEqual(@as(f64, 16), c.yarn_factor);
}

test "dsv41 config: a tower needs its image token, and a geometry the rotary cannot split is refused by name" {
    const no_token = try std.mem.replaceOwned(u8, testing.allocator, release_config, "\"image_token_id\": 129264", "\"image_token_id\": 0");
    defer testing.allocator.free(no_token);
    try testing.expect((try parseText(no_token)).vision == null);
    const odd = try std.mem.replaceOwned(u8, testing.allocator, release_config, "\"num_attention_heads\": 16", "\"num_attention_heads\": 24");
    defer testing.allocator.free(odd);
    try expectError(error.UnsupportedDsv41Config, parseText(odd));
}

test "dsv41 config: the CED decoder starts at the last KV source when every layer after it reads its ratio-1 rows" {
    const c = try parseText(release_config);
    try testing.expectEqual(@as(?usize, 20), c.cedSplit());
    var t = c;
    t.ratios[30] = 2;
    try testing.expectEqual(@as(?usize, null), t.cedSplit());
    t = c;
    t.engram.layers[1] = 25;
    try testing.expectEqual(@as(?usize, null), t.cedSplit());
    t = c;
    t.dspark.targets[0] = 19;
    try testing.expectEqual(@as(?usize, null), t.cedSplit());
    t = c;
    t.cand_source = 14;
    try testing.expectEqual(@as(?usize, null), t.cedSplit());
    t = c;
    t.index_sources &= ~@as(u64, 1 << 20);
    try testing.expectEqual(@as(?usize, null), t.cedSplit());
    t = c;
    t.window = 0;
    try testing.expectEqual(@as(?usize, null), t.cedSplit());
}

test "dsv41 config: an STQ pack names its expert and trunk codebooks, and a fractional clamp is refused by name" {
    const stq = "\"expert_quant\": {\"format\": \"stq\", \"k\": 4, \"codebook\": \"pair1\", \"window\": 16, \"codebook_table\": \"pair1-w16-v1\", \"codebook_digest\": \"c089b4eb\"}, " ++
        "\"trunk_quant\": {\"format\": \"stq\", \"k\": 6, \"codebook\": \"spec1\", \"window\": 15, \"codebook_table\": \"spec1-w15\", \"codebook_digest\": \"37f72431\"}, ";
    const json = try std.mem.replaceOwned(u8, testing.allocator, release_config, "\"dtype\": \"bfloat16\",", stq ++ "\"dtype\": \"bfloat16\",");
    defer testing.allocator.free(json);
    const c = try parseText(json);
    try testing.expectEqual(sushi_trellis.format.Codebook.pair1, c.expert_dec.?.codebook);
    try testing.expectEqual(sushi_trellis.format.Window.w16, c.expert_dec.?.window);
    try testing.expectEqual(sushi_trellis.format.Codebook.spec1, c.trunk_dec.?.codebook);
    try testing.expectEqual(sushi_trellis.format.Window.w15, c.trunk_dec.?.window);
    try testing.expect(c.trunk_dec.?.table != null);
    try testing.expect((try parseText(release_config)).trunk_dec == null);
    const frac = try std.mem.replaceOwned(u8, testing.allocator, json, "\"swiglu_limit\": 10.0", "\"swiglu_limit\": 7.5");
    defer testing.allocator.free(frac);
    try expectError(error.UnsupportedDsv41Config, parseText(frac));
    const mcg = try std.mem.replaceOwned(u8, testing.allocator, json, "\"codebook\": \"spec1\", \"window\": 15, \"codebook_table\": \"spec1-w15\", \"codebook_digest\": \"37f72431\"", "\"codebook\": \"mcg\"");
    defer testing.allocator.free(mcg);
    try expectError(error.ExpertLayoutUnsupported, parseText(mcg));
}

test "dsv41 config: shapes the forward does not implement are refused by name" {
    const cases = [_]struct { from: []const u8, to: []const u8 }{
        .{ .from = "\"scoring_func\": \"sqrtsoftplus\"", .to = "\"scoring_func\": \"sigmoid\"" },
        .{ .from = "\"n_shared_experts\": 1", .to = "\"n_shared_experts\": 2" },
        .{ .from = "\"num_key_value_heads\": 1", .to = "\"num_key_value_heads\": 8" },
        .{ .from = "\"hc_mult\": 4", .to = "\"hc_mult\": 2" },
        .{ .from = "\"kv_source_layer_ids\": [2, 8, 14, 20]", .to = "\"kv_source_layer_ids\": [3]" },
        .{ .from = "\"candidate_source_layer_id\": 20", .to = "\"candidate_source_layer_id\": 21" },
        .{ .from = "\"engram_n_heads\": 8", .to = "\"engram_n_heads\": 0" },
        .{ .from = "\"rope_type\": \"yarn\"", .to = "\"rope_type\": \"linear\"" },
        // The STQ paths narrow the clamp to `c_int`: 1e30 and -1e30 trapped in `@intFromFloat`.
        .{ .from = "\"swiglu_limit\": 10.0", .to = "\"swiglu_limit\": 1e30" },
        .{ .from = "\"swiglu_limit\": 10.0", .to = "\"swiglu_limit\": -1e30" },
    };
    for (cases) |case| {
        const json = try std.mem.replaceOwned(u8, testing.allocator, release_config, case.from, case.to);
        defer testing.allocator.free(json);
        try testing.expect(!std.mem.eql(u8, json, release_config));
        try expectError(error.UnsupportedDsv41Config, parseText(json));
    }
}

test "dsv41 config: DSpark geometry the forward cannot run is refused by name" {
    const cases = [_]struct { from: []const u8, to: []const u8 }{
        .{ .from = "[37, 38, 39]", .to = "[37, 37, 39]" },
        .{ .from = "\"dspark_target_layer_ids\": [37, 38, 39]", .to = "\"dspark_target_layer_ids\": [37, 38, 40]" },
        .{ .from = "\"dspark_target_layer_ids\": [37, 38, 39]", .to = "\"dspark_target_layer_ids\": []" },
        .{ .from = "\"dspark_num_experts_per_tok\": 3", .to = "\"dspark_num_experts_per_tok\": 129" },
        .{ .from = "\"dspark_block_size\": 5", .to = "\"dspark_block_size\": 17" },
        .{ .from = "\"num_nextn_predict_layers\": 3", .to = "\"num_nextn_predict_layers\": 0" },
    };
    for (cases) |case| {
        const json = try std.mem.replaceOwned(u8, testing.allocator, release_config, case.from, case.to);
        defer testing.allocator.free(json);
        try testing.expect(!std.mem.eql(u8, json, release_config));
        try expectError(error.UnsupportedDsv41Config, parseText(json));
    }
}

test "dsv41 bills: DSpark's stage windows and the backbone's verify slack are billed only when it is on" {
    const c = try parseText(release_config);
    const rings: u64 = 3 * 128 * 512 * 2;
    const slack: u64 = 40 * ring_slack * 512 * 2;
    try testing.expectEqual(c.stateFixedBytes(false) + rings + slack, c.stateFixedBytes(true));
}

test "dsv41 config: lookupSpecOn defaults on only for width-exact --no-mtp loads and honors opt-out" {
    const ls = @import("../lookup_spec.zig");
    const prev = ls.sharedState().requested_override;
    defer ls.sharedState().requested_override = prev;

    const raw = try parseText(release_config);
    try testing.expect(!raw.widthExactLayout());
    const stq = try releaseStqForTest();
    try testing.expect(stq.widthExactLayout());

    ls.sharedState().requested_override = null;
    if (std.c.getenv(ls.env_on) == null) {
        try testing.expect(stq.lookupSpecOn(false));
        try testing.expect(!stq.lookupSpecOn(true));
        try testing.expect(!raw.lookupSpecOn(false));
    }
    ls.sharedState().requested_override = true;
    try testing.expect(stq.lookupSpecOn(false));
    try testing.expect(!stq.lookupSpecOn(true));
    try testing.expect(!raw.lookupSpecOn(false));
    ls.sharedState().requested_override = false;
    try testing.expect(!stq.lookupSpecOn(false));
}

test "dsv41 config: rejects zero/overflow/non-finite dimensions, excessive n_mtp, and unaligned ratio-1 index owners" {
    const cases = [_]struct { from: []const u8, to: []const u8 }{
        .{ .from = "\"index_topk\": 512", .to = "\"index_topk\": 2147483648" },
        .{ .from = "\"index_head_dim\": 128", .to = "\"index_head_dim\": 2147483648" },
        .{ .from = "\"sliding_window\": 128", .to = "\"sliding_window\": 1073741824" },
        .{ .from = "\"candidate_topk_blocks\": 2048, \"candidate_block_size\": 8", .to = "\"candidate_topk_blocks\": 2147483648, \"candidate_block_size\": 2" },
        .{ .from = "\"candidate_topk_blocks\": 2048", .to = "\"candidate_topk_blocks\": 2097153" },
        .{ .from = "\"kv_source_layer_ids\": [2, 8, 14, 20]", .to = "\"kv_source_layer_ids\": [2, 8, 14]" },
        .{ .from = "\"factor\": 16", .to = "\"factor\": 1e-60" },
        .{ .from = "\"factor\": 16", .to = "\"factor\": 1e-45" },
        .{ .from = "\"rope_theta\": 10000,", .to = "\"rope_theta\": 1e60," },
        .{ .from = "\"compress_rope_theta\": 160000", .to = "\"compress_rope_theta\": 1e-60" },
        .{ .from = "\"qk_rope_head_dim\": 64", .to = "\"qk_rope_head_dim\": 160" },
        .{ .from = "\"vocab_size\": 129280", .to = "\"vocab_size\": 0" },
        .{ .from = "\"q_lora_rank\": 1280", .to = "\"q_lora_rank\": 0" },
        .{ .from = "\"o_lora_rank\": 1024", .to = "\"o_lora_rank\": 0" },
        .{ .from = "\"moe_intermediate_size\": 2304", .to = "\"moe_intermediate_size\": 0" },
        .{ .from = "\"max_position_embeddings\": 1048576", .to = "\"max_position_embeddings\": 0" },
        .{ .from = "\"rope_theta\": 10000,", .to = "\"rope_theta\": 0," },
        .{ .from = "\"num_nextn_predict_layers\": 3", .to = "\"num_nextn_predict_layers\": 9" },
        .{ .from = "\"num_nextn_predict_layers\": 3", .to = "\"num_nextn_predict_layers\": 5000000000" },
        .{ .from = "\"image_token_id\": 129264", .to = "\"image_token_id\": 5000000000" },
        .{ .from = "\"hidden_size\": 1024", .to = "\"hidden_size\": 0" },
        .{ .from = "\"index_head_dim\": 128", .to = "\"index_head_dim\": 48" },
    };
    for (cases) |case| {
        const json = try std.mem.replaceOwned(u8, testing.allocator, release_config, case.from, case.to);
        defer testing.allocator.free(json);
        try testing.expect(!std.mem.eql(u8, json, release_config));
        try expectError(error.UnsupportedDsv41Config, parseText(json));
    }
    // Ratio-1-only owner must also reject non-32-aligned index_head_dim.
    const r1_owner = try std.mem.replaceOwned(
        u8,
        testing.allocator,
        release_config,
        "\"compress_ratios\": [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]",
        "\"compress_ratios\": [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]",
    );
    defer testing.allocator.free(r1_owner);
    try testing.expect(!std.mem.eql(u8, r1_owner, release_config));
    const bad_r1 = try std.mem.replaceOwned(u8, testing.allocator, r1_owner, "\"index_head_dim\": 128", "\"index_head_dim\": 48");
    defer testing.allocator.free(bad_r1);
    try expectError(error.UnsupportedDsv41Config, parseText(bad_r1));
}

test "dsv41 config: samplingDefaults fills null gen_top_p to 0.95 and preserves explicit values" {
    const MockConfig = struct {
        gen_temperature: ?f32 = null,
        gen_top_p: ?f32 = null,
        gen_top_k: ?u32 = null,
    };

    var defaults: MockConfig = .{};
    samplingDefaults(&defaults);
    try testing.expectEqual(@as(?f32, 0.95), defaults.gen_top_p);
    try testing.expectEqual(@as(?u32, null), defaults.gen_top_k);
    try testing.expectEqual(@as(?f32, null), defaults.gen_temperature);

    var explicit: MockConfig = .{ .gen_temperature = 0.7, .gen_top_p = 0.85, .gen_top_k = 40 };
    samplingDefaults(&explicit);
    try testing.expectEqual(@as(?f32, 0.85), explicit.gen_top_p);
    try testing.expectEqual(@as(?u32, 40), explicit.gen_top_k);
    try testing.expectEqual(@as(?f32, 0.7), explicit.gen_temperature);
}

test "dsv41_config: cedCheckpointStrideWith defaults to 32768, parses env override, and returns 0 without CED" {
    const c = try parseText(release_config);
    try testing.expect(c.cedSplit() != null);
    try testing.expectEqual(@as(usize, 32768), cedCheckpointStrideWith(&c, null));
    try testing.expectEqual(@as(usize, 65536), cedCheckpointStrideWith(&c, "65536"));
    try testing.expectEqual(@as(usize, 8192), cedCheckpointStrideWith(&c, " 8192\n"));
    try testing.expectEqual(@as(usize, 0), cedCheckpointStrideWith(&c, "0"));
    try testing.expectEqual(@as(usize, 32768), cedCheckpointStrideWith(&c, "invalid"));

    var no_ced = c;
    no_ced.ratios = @splat(0);
    try testing.expect(no_ced.cedSplit() == null);
    try testing.expectEqual(@as(usize, 0), cedCheckpointStrideWith(&no_ced, null));
    try testing.expectEqual(@as(usize, 0), cedCheckpointStrideWith(&no_ced, "65536"));
}

test "dsv41_config: NonBosMask builtin1214 invariants, explicit empty opt-out, and fingerprint guard" {
    const m = NonBosMask.builtin1214();
    try testing.expect(m.has_any);
    try testing.expect(!m.explicit);
    var layers_masked: usize = 0;
    var total_experts: usize = 0;
    for (0..40) |li| {
        const s = m.layerSlice(li);
        if (s.len != 0) {
            layers_masked += 1;
            total_experts += s.len;
            for (s) |id| try testing.expect(id < 384);
        }
    }
    try testing.expectEqual(@as(usize, 19), layers_masked);
    try testing.expectEqual(@as(usize, 22), total_experts);
    try testing.expectEqualSlices(u16, &.{355}, m.layerSlice(15));
    try testing.expectEqualSlices(u16, &.{ 18, 243 }, m.layerSlice(29));
    try testing.expectEqualSlices(u16, &.{ 282, 316, 364 }, m.layerSlice(35));
    try testing.expectEqual(@as(usize, 0), m.layerSlice(36).len);

    // Explicit `{}` in config.json sets `explicit = true, has_any = false` so the 1214 fingerprint
    // fallback does not override an intentional opt-out.
    const empty_json = try std.mem.replaceOwned(
        u8,
        testing.allocator,
        release_config,
        "\"bos_token_id\": 0,",
        "\"bos_token_id\": 0, \"non_bos_expert_mask\": {},",
    );
    defer testing.allocator.free(empty_json);
    const parsed_empty = try parseText(empty_json);
    try testing.expect(parsed_empty.non_bos_mask.explicit);
    try testing.expect(!parsed_empty.non_bos_mask.has_any);

    const parsed_default = try parseText(release_config);
    try testing.expect(!parsed_default.non_bos_mask.explicit);
    try testing.expect(!parsed_default.non_bos_mask.has_any);

    // Fingerprint helper refuses short buffers and non-1214 bytes.
    var zeros: [NonBosMask.dsv41_1214_hc_attn_fn_head_bytes]u8 = @splat(0);
    try testing.expect(!NonBosMask.matches1214Head(zeros[0..1024]));
    try testing.expect(!NonBosMask.matches1214Head(&zeros));
}

test "dsv41_config: NonBosMask resolve1214Layer permutation invariance, bounds, and hash table invariants" {
    // 1. Table invariants: 22 distinct row hashes across the exact same 19 layers as builtin1214().
    const ref = NonBosMask.builtin1214();
    try testing.expectEqual(@as(usize, 22), NonBosMask.dsv41_1214_gate_row_hashes.len);
    var per_layer: [max_layers]usize = @splat(0);
    for (NonBosMask.dsv41_1214_gate_row_hashes, 0..) |entry, i| {
        try testing.expect(entry.layer < 40);
        per_layer[entry.layer] += 1;
        for (NonBosMask.dsv41_1214_gate_row_hashes[0..i]) |prev| {
            try testing.expect(entry.hash64 != prev.hash64);
        }
    }
    for (0..40) |li| {
        try testing.expectEqual(ref.layerSlice(li).len, per_layer[li]);
        try testing.expectEqual(per_layer[li] != 0, NonBosMask.has1214Targets(li));
    }

    // 2. gateRowHash64 reads the low 64 bits of SHA-256 in little-endian order.
    var row_zeros: [NonBosMask.dsv41_1214_gate_row_head_bytes]u8 = @splat(0);
    var expected_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&row_zeros, &expected_digest, .{});
    try testing.expectEqual(
        std.mem.readInt(u64, expected_digest[0..8], .little),
        NonBosMask.gateRowHash64(&row_zeros),
    );

    // 3. Bounds, overflow, non-target layer, and non-matching rows in resolve1214Layer.
    var guard_bounds: NonBosMask = .{};
    var buf: [8 * 256]u8 = @splat(0);
    try testing.expectEqual(@as(usize, 0), guard_bounds.resolve1214Layer(max_layers, &buf, 8, 256));
    try testing.expectEqual(@as(usize, 0), guard_bounds.resolve1214Layer(15, &buf, 8, 64));
    try testing.expectEqual(@as(usize, 0), guard_bounds.resolve1214Layer(15, buf[0..1024], 8, 256));
    try testing.expectEqual(@as(usize, 0), guard_bounds.resolve1214Layer(15, &buf, std.math.maxInt(usize), 256));
    try testing.expectEqual(@as(usize, 0), guard_bounds.resolve1214Layer(15, &buf, std.math.maxInt(u16) + 2, 128));
    try testing.expectEqual(@as(usize, 0), guard_bounds.resolve1214Layer(0, &buf, 8, 256));
    try testing.expectEqual(@as(usize, 0), guard_bounds.resolve1214Layer(15, &buf, 8, 256));
    try testing.expect(!guard_bounds.has_any);
    try testing.expect(!guard_bounds.explicit);

    // 4. Permutation-invariant row matching (including row_bytes > 128 stride, duplicate rows, and idempotency).
    const row_bytes: usize = 256;
    const experts_n: usize = 8;
    var unpermuted: [experts_n * row_bytes]u8 = undefined;
    for (0..experts_n) |e| {
        const dst = unpermuted[e * row_bytes ..][0..row_bytes];
        for (dst, 0..) |*b, j| b.* = @truncate((e * 37 + j * 13 + 5) & 0xff);
    }
    const want_hashes = [_]u64{
        NonBosMask.gateRowHash64(unpermuted[1 * row_bytes ..][0..NonBosMask.dsv41_1214_gate_row_head_bytes]),
        NonBosMask.gateRowHash64(unpermuted[4 * row_bytes ..][0..NonBosMask.dsv41_1214_gate_row_head_bytes]),
        NonBosMask.gateRowHash64(unpermuted[6 * row_bytes ..][0..NonBosMask.dsv41_1214_gate_row_head_bytes]),
    };
    // Permute rows (e.g. mixed-rate STQ rate-group permutation): raw 1 -> 5, raw 4 -> 2, raw 6 -> 7;
    // also verify tail bytes >= 128 do not perturb the 128-byte head hash.
    const perm = [_]usize{ 3, 0, 4, 2, 5, 1, 7, 6 };
    var permuted: [experts_n * row_bytes]u8 = undefined;
    for (perm, 0..) |src_e, dst_e| {
        @memcpy(permuted[dst_e * row_bytes ..][0..row_bytes], unpermuted[src_e * row_bytes ..][0..row_bytes]);
        permuted[dst_e * row_bytes + row_bytes - 1] ^= 0xa5;
    }
    var resolved: NonBosMask = .{};
    try testing.expectEqual(@as(usize, 3), resolved.resolveLayerHashes(35, &want_hashes, &permuted, experts_n, row_bytes));
    try testing.expect(resolved.has_any);
    try testing.expect(!resolved.explicit);
    try testing.expectEqualSlices(u16, &.{ 2, 5, 7 }, resolved.layerSlice(35));
    // Re-running on the same layer deduplicates cleanly without double-recording.
    try testing.expectEqual(@as(usize, 0), resolved.resolveLayerHashes(35, &want_hashes, &permuted, experts_n, row_bytes));
    try testing.expectEqualSlices(u16, &.{ 2, 5, 7 }, resolved.layerSlice(35));

    // Duplicate matching rows before a second target do not prematurely short-circuit scanning.
    var dup_rows = permuted;
    @memcpy(dup_rows[0 * row_bytes ..][0..row_bytes], permuted[2 * row_bytes ..][0..row_bytes]);
    var dup_resolved: NonBosMask = .{};
    try testing.expectEqual(@as(usize, 4), dup_resolved.resolveLayerHashes(29, &want_hashes, &dup_rows, experts_n, row_bytes));
    try testing.expectEqualSlices(u16, &.{ 0, 2, 5, 7 }, dup_resolved.layerSlice(29));
}

test "dsv41 config: reject oversized attention heads" {
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, stq_tiny_config, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    const text = root.get("text_config").?.object;
    text.getPtr("head_dim").?.integer = 0xF000_0000;
    try expectError(error.UnsupportedDsv41Config, parse(text, root));
}

test "dsv41 config: reject RoPE beyond the frequency buffer" {
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, stq_tiny_config, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    const text = root.get("text_config").?.object;
    text.getPtr("head_dim").?.integer = 576;
    text.getPtr("index_head_dim").?.integer = 576;
    text.getPtr("qk_rope_head_dim").?.integer = 512;
    _ = try parse(text, root);
    text.getPtr("qk_rope_head_dim").?.integer = 576;
    try expectError(error.UnsupportedDsv41Config, parse(text, root));
}

test "dsv41 config: backbone and MTP stages share the layer limit" {
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, stq_tiny_config, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    const text = root.get("text_config").?.object;
    const ratios = &text.getPtr("compress_ratios").?.array;
    while (ratios.items.len < 64) try ratios.append(.{ .integer = 0 });
    text.getPtr("num_hidden_layers").?.integer = 61;
    _ = try parse(text, root);
    text.getPtr("num_hidden_layers").?.integer = 64;
    try expectError(error.UnsupportedDsv41Config, parse(text, root));
}

test "dsv41 bills: oversized programmatic windows saturate fixed state" {
    var c: Config = .{ .layers = 40, .window = std.math.maxInt(u32), .head_dim = std.math.maxInt(u32), .n_mtp = 3 };
    try testing.expectEqual(std.math.maxInt(u64), c.stateFixedBytes(false));
    try testing.expectEqual(std.math.maxInt(u64), c.stateFixedBytes(true));
}

test "dsv41 config: layer 20 cannot borrow ratio-2 picks for ratio-1 rows" {
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, release_config, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    const text = root.get("text_config").?.object;
    text.getPtr("candidate_source_layer_id").?.integer = 24;
    _ = try parse(text, root);
    text.get("index_source_layer_ids").?.array.items[3].integer = 21;
    try expectError(error.UnsupportedDsv41Config, parse(text, root));
}

test "dsv41 config: BurstEdit env parsing defaults off, clamps max_rows to [16..64], and respects test_seam_cells override" {
    // Off by default: ring_slack=16, exact_t0=true.
    const off = parseBurstEditConfig(null, "64", "0");
    try testing.expect(!off.enabled);
    try testing.expectEqual(ring_slack, off.max_rows);
    try testing.expect(off.exact_t0);

    // Enabled default: max_rows=64, exact_t0=true.
    const on = parseBurstEditConfig("1", null, null);
    try testing.expect(on.enabled);
    try testing.expectEqual(max_verify_slack, on.max_rows);
    try testing.expect(on.exact_t0);

    // Clamping and exact_t0=0.
    const lo = parseBurstEditConfig("true", "8", "false");
    try testing.expect(lo.enabled);
    try testing.expectEqual(ring_slack, lo.max_rows);
    try testing.expect(!lo.exact_t0);

    const hi = parseBurstEditConfig("on", "128", "1");
    try testing.expect(hi.enabled);
    try testing.expectEqual(max_verify_slack, hi.max_rows);
    try testing.expect(hi.exact_t0);

    const mid = parseBurstEditConfig("1", "32", null);
    try testing.expectEqual(@as(u32, 32), mid.max_rows);

    // Test seam override controls verifySlack() cleanly.
    const seam = &@import("../test_seam_cells.zig").state().burst_edit_override;
    const saved = seam.*;
    defer seam.* = saved;
    seam.* = .{ .enabled = true, .max_rows = 48, .exact_t0 = true };
    try testing.expectEqual(@as(u32, 48), verifySlack());
    seam.* = .{ .enabled = false, .max_rows = 64, .exact_t0 = true };
    try testing.expectEqual(ring_slack, verifySlack());
}

test "dsv41 config: parseCutoffTau and survCutoff/verifyMaskTau test overrides" {
    try testing.expectEqual(@as(f32, 0.0), parseCutoffTau(null));
    try testing.expectEqual(@as(f32, 0.0), parseCutoffTau(""));
    try testing.expectEqual(@as(f32, 0.0), parseCutoffTau("0"));
    try testing.expectEqual(@as(f32, 0.0), parseCutoffTau("off"));
    try testing.expectEqual(@as(f32, 0.0), parseCutoffTau("FALSE"));
    try testing.expectEqual(@as(f32, 0.0), parseCutoffTau("-0.12"));
    try testing.expectEqual(@as(f32, 0.0), parseCutoffTau("1.01"));
    try testing.expectEqual(@as(f32, 0.0), parseCutoffTau("nan"));
    try testing.expectEqual(@as(f32, 0.0), parseCutoffTau("inf"));
    try testing.expectEqual(@as(f32, 0.0), parseCutoffTau("bogus"));
    try testing.expectApproxEqAbs(@as(f32, 0.05), parseCutoffTau("0.05"), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.12), parseCutoffTau(" 0.12\n"), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.20), parseCutoffTau("0.20"), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0), parseCutoffTau("1.0"), 1e-6);

    const prev_s = survCutoffForTestPtr().*;
    const prev_m = verifyMaskTauForTestPtr().*;
    defer {
        survCutoffForTestPtr().* = prev_s;
        verifyMaskTauForTestPtr().* = prev_m;
    }
    survCutoffForTestPtr().* = 0.12;
    verifyMaskTauForTestPtr().* = 0.20;
    try testing.expectApproxEqAbs(@as(f32, 0.12), survCutoff(), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.20), verifyMaskTau(), 1e-6);
}

test "dsv41 config: rejects oversized c_int dimensions and u16 routed experts" {
    const cases = [_]struct { from: []const u8, to: []const u8 }{
        .{ .from = "\"vocab_size\": 129280", .to = "\"vocab_size\": 3000000000" },
        .{ .from = "\"n_routed_experts\": 384", .to = "\"n_routed_experts\": 70000" },
        .{ .from = "\"hidden_size\": 5120", .to = "\"hidden_size\": 2147483648" },
        .{ .from = "\"num_attention_heads\": 64", .to = "\"num_attention_heads\": 2147483648" },
        .{ .from = "\"q_lora_rank\": 1280", .to = "\"q_lora_rank\": 2147483648" },
        .{ .from = "\"o_lora_rank\": 1024", .to = "\"o_lora_rank\": 2147483648" },
        .{ .from = "\"moe_intermediate_size\": 2304", .to = "\"moe_intermediate_size\": 2147483648" },
        .{ .from = "\"max_position_embeddings\": 1048576", .to = "\"max_position_embeddings\": 3000000000" },
        .{ .from = "\"index_n_heads\": 32", .to = "\"index_n_heads\": 2147483648" },
        .{ .from = "\"engram_head_dim\": 256", .to = "\"engram_head_dim\": 2147483648" },
        .{ .from = "\"engram_compressed_vocab_size\": 99092", .to = "\"engram_compressed_vocab_size\": 3000000000" },
        .{ .from = "\"dspark_markov_rank\": 256", .to = "\"dspark_markov_rank\": 2147483648" },
    };
    for (cases) |case| {
        const json = try std.mem.replaceOwned(u8, testing.allocator, release_config, case.from, case.to);
        defer testing.allocator.free(json);
        try testing.expect(!std.mem.eql(u8, json, release_config));
        try expectError(error.UnsupportedDsv41Config, parseText(json));
    }
}
