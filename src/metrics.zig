//! Lock-free, zero-when-off instrumentation core for sushi.
//!
//! Design contract (the whole point — sushi's pitch is best-in-class
//! serving performance, so observability must never touch that):
//!
//!   * OFF  — a single `?*Metrics` null-check per REQUEST (never per token).
//!            No allocation, no atomics, no work. Unmeasurable.
//!   * ON   — a handful of RELAXED atomic adds per request, recorded at the
//!            `finishSlot` funnel which is already off the per-token decode
//!            path. The inference thread never locks, waits, or blocks on the
//!            metrics subsystem. Gauges are sampled on a separate thread;
//!            `/metrics` renders on the scrape connection thread.
//!
//! Thread-safety: every write is `std.atomic.Value(u64)` with `.monotonic`
//! (relaxed) ordering. Writers are N connection threads + the inference
//! thread; readers (render) tolerate a slightly inconsistent cross-counter
//! snapshot — fine for metrics. No mutex anywhere on the write path.

const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const sched_policy = @import("sched_policy.zig");
const write_stats = @import("disk_write_stats.zig");
const request_log = @import("request_log.zig");
const spec_stats = @import("spec_stats.zig");
const expert_stats = @import("expert_stats.zig");
const cache_stats = @import("cache_stats.zig");
const chip = @import("chip.zig");
const status = @import("status.zig");

// ---------------------------------------------------------------------------
// Effective memory bandwidth & Apple Silicon SoC peak bandwidth table
// ---------------------------------------------------------------------------

/// Physical model geometry needed to estimate active weight bytes read per decode forward step.
/// Pure MLX-free value type so host-tier tests can verify dense, MoE, MTP, batched, and streamed math.
pub const ModelBwSpec = struct {
    vocab_size: u32 = 0,
    hidden_size: u32 = 0,
    intermediate_size: u32 = 0,
    num_hidden_layers: u32 = 0,
    attn_layers: u32 = 0,
    num_attention_heads: u32 = 0,
    num_key_value_heads: u32 = 0,
    head_dim: u32 = 0,
    v_head_dim: u32 = 0,
    mla_q_lora_rank: u32 = 0,
    mla_kv_lora_rank: u32 = 0,
    mla_qk_nope_head_dim: u32 = 0,
    mla_qk_rope_head_dim: u32 = 0,
    mla_v_head_dim: u32 = 0,
    linear_num_key_heads: u32 = 0,
    linear_num_value_heads: u32 = 0,
    linear_key_head_dim: u32 = 0,
    linear_value_head_dim: u32 = 0,
    num_experts: u32 = 0,
    num_experts_per_tok: u32 = 0,
    moe_layers: u32 = 0,
    moe_intermediate_size: u32 = 0,
    shared_expert_intermediate_size: u32 = 0,
    expert_hidden: u32 = 0,
    tie_word_embeddings: bool = false,
    quant_bits: u32 = 0,
    quant_group_size: u32 = 64,
    quant_has_biases: bool = true,
    /// Optional explicit routed-expert bits per weight scaled by 16 (e.g. EXL3 trellis rate); 0 inherits trunk bits.
    expert_bits_x16: u32 = 0,
    /// Optional explicit trunk bits per weight scaled by 16 (e.g. EXL3 trunk); 0 derives from quant_bits.
    trunk_bits_x16: u32 = 0,
    /// Resident model weight bytes in RAM (used for calibration on resident models).
    bytes_resident: u64 = 0,
    /// Total pack size on disk (used for calibration when expert_streaming is true).
    bytes_on_disk: u64 = 0,
    expert_streaming: bool = false,
    /// Active looped-decoder pass count (1 when inactive); core layers run `loop_depth` times per step.
    loop_depth: u32 = 1,
    loop_core_layers: u32 = 0,
};

/// Official Apple Silicon SoC peak unified-memory bandwidth in SI GB/s (`10^9` B/s), or `0` when unknown.
/// Disambiguates binned vs full M3/M4/M5 Max SKUs using `gpu_cores` (`0` = unknown, defaults to full Max SKU).
pub fn socPeakMemBandwidthGbps(chip_brand: []const u8, gpu_cores: u32) u32 {
    var it = std.mem.tokenizeAny(u8, chip_brand, " \t\r\n");
    var saw_apple = false;
    var gen: u32 = 0;
    while (it.next()) |tok| {
        if (!saw_apple) {
            if (std.ascii.eqlIgnoreCase(tok, "Apple")) saw_apple = true;
            continue;
        }
        if (tok.len >= 2 and (tok[0] == 'M' or tok[0] == 'm')) {
            gen = std.fmt.parseInt(u32, tok[1..], 10) catch return 0;
            break;
        }
        return 0;
    }
    if (!saw_apple or gen == 0) return 0;
    const tier = it.next();
    if (it.next() != null) return 0; // unexpected trailing tokens

    const is_base = tier == null;
    const is_pro = if (tier) |t| std.ascii.eqlIgnoreCase(t, "Pro") else false;
    const is_max = if (tier) |t| std.ascii.eqlIgnoreCase(t, "Max") else false;
    const is_ultra = if (tier) |t| std.ascii.eqlIgnoreCase(t, "Ultra") else false;
    if (!is_base and !is_pro and !is_max and !is_ultra) return 0;

    return switch (gen) {
        1 => if (is_base) 68 else if (is_pro) 200 else if (is_max) 400 else 800,
        2 => if (is_base) 100 else if (is_pro) 200 else if (is_max) 400 else 800,
        3 => if (is_base) 100 else if (is_pro) 150 else if (is_max) (if (gpu_cores > 0 and gpu_cores <= 32) @as(u32, 300) else 400) else 819,
        4 => if (is_base) 120 else if (is_pro) 273 else if (is_max) (if (gpu_cores > 0 and gpu_cores <= 34) @as(u32, 410) else 546) else 0,
        5 => if (is_base) 153 else if (is_pro) 307 else if (is_max) (if (gpu_cores > 0 and gpu_cores <= 34) @as(u32, 460) else 614) else 0,
        else => 0,
    };
}

/// Detect this host's SoC peak memory bandwidth in GB/s (0 when unrecognized or non-Apple Silicon).
pub fn detectSocPeakMemBandwidthGbps() u32 {
    return socPeakMemBandwidthGbps(chip.chipBrand(), status.getGpuCoreCount());
}

/// Expected number of distinct routed experts activated in one MoE layer across `rows` tokens in a single
/// decode step (coupon-collector union). Exact `min(top_k, E)` at `rows == 1`, sub-linearly approaching `E`
/// under batched decode or speculative verify rounds.
pub fn expectedDistinctExperts(num_experts: u32, top_k: u32, rows: u32) f64 {
    if (num_experts == 0 or top_k == 0 or rows == 0) return 0.0;
    const e: f64 = @floatFromInt(num_experts);
    const k: f64 = @floatFromInt(@min(top_k, num_experts));
    if (top_k >= num_experts) return e;
    if (rows == 1) return k;
    const miss = 1.0 - (k / e);
    const distinct = e * (1.0 - std.math.pow(f64, miss, @floatFromInt(rows)));
    return std.math.clamp(distinct, k, e);
}

fn effectiveBitsPerWeight(bits: u32, group_size: u32, has_biases: bool) f64 {
    if (bits == 0) return 16.0;
    const gs: f64 = @floatFromInt(if (group_size > 0) group_size else 64);
    const meta: f64 = if (has_biases) 32.0 / gs else 8.0 / gs;
    return @as(f64, @floatFromInt(bits)) + meta;
}

/// Estimated active weight bytes read from unified memory during ONE decode forward step of `rows` tokens.
/// Dense weights are read ONCE per forward step regardless of `rows` (so batched or MTP verify steps never
/// multiply dense weights by `rows`). MoE routed experts scale by `expectedDistinctExperts(E, k, rows)`.
pub fn estimateStepWeightBytes(spec: ModelBwSpec, rows: u32) u64 {
    const eff_rows: u32 = @max(rows, 1);
    const h: f64 = @floatFromInt(spec.hidden_size);
    const l: u32 = spec.num_hidden_layers;
    if (h == 0 or l == 0) {
        return if (!spec.expert_streaming and spec.num_experts == 0) spec.bytes_resident else 0;
    }

    const trunk_bpw = if (spec.trunk_bits_x16 > 0)
        @as(f64, @floatFromInt(spec.trunk_bits_x16)) / 16.0
    else
        effectiveBitsPerWeight(spec.quant_bits, spec.quant_group_size, spec.quant_has_biases);
    const expert_bpw = if (spec.expert_bits_x16 > 0)
        @as(f64, @floatFromInt(spec.expert_bits_x16)) / 16.0
    else
        effectiveBitsPerWeight(spec.quant_bits, spec.quant_group_size, spec.quant_has_biases);

    const n_attn: u32 = @min(spec.attn_layers, l);
    const n_lin: u32 = l - n_attn;
    const n_heads: f64 = @floatFromInt(spec.num_attention_heads);
    const n_kv: f64 = @floatFromInt(spec.num_key_value_heads);

    const attn_layer_params: f64 = if (spec.mla_kv_lora_rank > 0) blk: {
        const q_lora: f64 = @floatFromInt(spec.mla_q_lora_rank);
        const kv_lora: f64 = @floatFromInt(spec.mla_kv_lora_rank);
        const nope_hd: f64 = @floatFromInt(spec.mla_qk_nope_head_dim);
        const rope_hd: f64 = @floatFromInt(spec.mla_qk_rope_head_dim);
        const qk_hd: f64 = nope_hd + rope_hd;
        const v_hd: f64 = @floatFromInt(if (spec.mla_v_head_dim > 0) spec.mla_v_head_dim else spec.mla_qk_nope_head_dim);
        const q_p = if (spec.mla_q_lora_rank > 0) h * q_lora + q_lora * n_heads * qk_hd else h * n_heads * qk_hd;
        const kv_p = h * (kv_lora + rope_hd) + kv_lora * n_heads * (nope_hd + v_hd);
        const o_p = n_heads * v_hd * h;
        break :blk q_p + kv_p + o_p;
    } else blk: {
        const hd: f64 = @floatFromInt(spec.head_dim);
        const v_hd: f64 = @floatFromInt(if (spec.v_head_dim > 0) spec.v_head_dim else spec.head_dim);
        break :blk h * n_heads * hd + h * n_kv * hd + h * n_kv * v_hd + n_heads * v_hd * h;
    };

    const lin_layer_params: f64 = if (spec.linear_num_value_heads > 0) blk: {
        const k_dim: f64 = @as(f64, @floatFromInt(spec.linear_num_key_heads)) * @as(f64, @floatFromInt(spec.linear_key_head_dim));
        const v_dim: f64 = @as(f64, @floatFromInt(spec.linear_num_value_heads)) * @as(f64, @floatFromInt(spec.linear_value_head_dim));
        break :blk h * (2.0 * k_dim + 2.0 * v_dim) + v_dim * h;
    } else 0.0;

    const n_moe: u32 = if (spec.num_experts > 0) @min(spec.moe_layers, l) else 0;
    const n_dense: u32 = l - n_moe;
    const dense_mlp_params: f64 = @as(f64, @floatFromInt(n_dense)) * 3.0 * h * @as(f64, @floatFromInt(spec.intermediate_size));
    const shared_mlp_params: f64 = @as(f64, @floatFromInt(n_moe)) * 3.0 * h * @as(f64, @floatFromInt(spec.shared_expert_intermediate_size));
    const router_params: f64 = @as(f64, @floatFromInt(n_moe)) * h * @as(f64, @floatFromInt(spec.num_experts));

    const layer_trunk_params =
        @as(f64, @floatFromInt(n_attn)) * attn_layer_params +
        @as(f64, @floatFromInt(n_lin)) * lin_layer_params +
        dense_mlp_params +
        shared_mlp_params +
        router_params;
    const lm_head_params: f64 = @as(f64, @floatFromInt(spec.vocab_size)) * h;
    const embed_params: f64 = if (spec.tie_word_embeddings) 0.0 else lm_head_params;

    const exp_in: f64 = @floatFromInt(if (spec.expert_hidden > 0) spec.expert_hidden else spec.hidden_size);
    const one_expert_params: f64 = 3.0 * exp_in * @as(f64, @floatFromInt(spec.moe_intermediate_size));
    const routed_total_params: f64 = @as(f64, @floatFromInt(n_moe)) * @as(f64, @floatFromInt(spec.num_experts)) * one_expert_params;
    const distinct_experts = expectedDistinctExperts(spec.num_experts, spec.num_experts_per_tok, eff_rows);
    const routed_active_params: f64 = @as(f64, @floatFromInt(n_moe)) * distinct_experts * one_expert_params;

    const trunk_bytes_per_param = trunk_bpw / 8.0;
    const expert_bytes_per_param = expert_bpw / 8.0;

    const est_layer_trunk_bytes = layer_trunk_params * trunk_bytes_per_param;
    const est_lm_head_bytes = lm_head_params * trunk_bytes_per_param;
    const est_embed_bytes = embed_params * trunk_bytes_per_param;
    const est_routed_total_bytes = routed_total_params * expert_bytes_per_param;
    const est_routed_active_bytes = routed_active_params * expert_bytes_per_param;

    const loop_mult: f64 = if (spec.loop_depth > 1 and spec.loop_core_layers > 0) blk: {
        const core_frac = @min(1.0, @as(f64, @floatFromInt(spec.loop_core_layers)) / @as(f64, @floatFromInt(l)));
        break :blk 1.0 + @as(f64, @floatFromInt(spec.loop_depth - 1)) * core_frac;
    } else 1.0;

    const raw_active = (est_layer_trunk_bytes + est_routed_active_bytes) * loop_mult + est_lm_head_bytes;
    const raw_total = est_layer_trunk_bytes + est_lm_head_bytes + est_embed_bytes + est_routed_total_bytes;

    const ref_bytes: u64 = if (spec.expert_streaming) spec.bytes_on_disk else spec.bytes_resident;
    var result: f64 = raw_active;
    if (ref_bytes > 0 and raw_total > 0.0) {
        const ref_f: f64 = @floatFromInt(ref_bytes);
        const scale = std.math.clamp(ref_f / raw_total, 0.4, 2.5);
        result = raw_active * scale;
        if (!spec.expert_streaming and spec.loop_depth <= 1 and result > ref_f) {
            result = ref_f;
        }
    }
    if (!std.math.isFinite(result) or result <= 0.0) return 0;
    if (result >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) return std.math.maxInt(u64);
    return @intFromFloat(@round(result));
}

/// Effective bandwidth in SI MB/s (`10^6` B/s, i.e. `GB/s * 1000`) from `bytes` read over `ns` nanoseconds.
/// Identity: `bytes / ns == GB/s`, so `bytes * 1000 / ns == MB/s`. Zero on zero inputs; saturates on overflow.
pub fn effectiveBwMbps(bytes: u64, ns: u64) u64 {
    if (bytes == 0 or ns == 0) return 0;
    const v: u128 = (@as(u128, bytes) * 1000) / @as(u128, ns);
    return @intCast(@min(v, std.math.maxInt(u64)));
}

/// Rolling SSD read-rate differentiator over `expert_stream` counters.
/// Seeds on the first sample and re-seeds cleanly on engine load/unload, counter reset/underflow,
/// sampler clock-baseline reset, or idle load-time reads (where `forwards` did not advance and no
/// request is running) so ~93 GB load-time resident expert reads never fake a runtime SSD spike.
pub const SsdRateTracker = struct {
    prev_ssd_bytes: u64 = 0,
    prev_engines: u64 = 0,
    prev_forwards: u64 = 0,
    prev_mono_ms: ?i64 = null,

    pub fn sample(
        self: *SsdRateTracker,
        cur_ssd_bytes: u64,
        cur_engines: u64,
        cur_forwards: u64,
        requests_running: u64,
        mono_ms: i64,
        reset_baseline: bool,
    ) u64 {
        defer {
            self.prev_ssd_bytes = cur_ssd_bytes;
            self.prev_engines = cur_engines;
            self.prev_forwards = cur_forwards;
            self.prev_mono_ms = mono_ms;
        }
        const prev_ms = self.prev_mono_ms orelse return 0;
        if (reset_baseline) return 0;
        const dt_ms = mono_ms - prev_ms;
        if (dt_ms <= 0) return 0;
        // Re-seed across engine load/unload/reload or counter underflow.
        if (cur_engines == 0 or cur_engines != self.prev_engines) return 0;
        if (cur_ssd_bytes < self.prev_ssd_bytes or cur_forwards < self.prev_forwards) return 0;
        // Guard against load-time resident expert reads while no forward ran and no request is active.
        if (cur_forwards == self.prev_forwards and requests_running == 0) return 0;
        return effectiveBwMbps(cur_ssd_bytes - self.prev_ssd_bytes, @as(u64, @intCast(dt_ms)) * std.time.ns_per_ms);
    }
};

// ---------------------------------------------------------------------------
// Histogram bounds (comptime constants shared by Metrics.init)
// ---------------------------------------------------------------------------

/// 14 latency buckets spanning 10 ms → 300 s, stored in nanoseconds: a long-context prefill or a queued request
/// takes minutes. The Prometheus renderer divides by 1e9 before emitting `le="X.XXX"`.
const LATENCY_BOUNDS_NS: [14]u64 = .{
    10_000_000, // 10 ms
    25_000_000, // 25 ms
    50_000_000, // 50 ms
    100_000_000, // 100 ms
    250_000_000, // 250 ms
    500_000_000, // 500 ms
    1_000_000_000, // 1 s
    2_500_000_000, // 2.5 s
    5_000_000_000, // 5 s
    10_000_000_000, // 10 s
    30_000_000_000, // 30 s
    60_000_000_000, // 60 s
    120_000_000_000, // 120 s
    300_000_000_000, // 300 s
};

/// 12 token-count buckets: 32 → 1 048 576, the widest context served (raw integers, no scaling).
const TOKEN_BOUNDS: [12]u64 = .{ 32, 128, 256, 512, 1024, 2048, 4096, 8192, 32_768, 131_072, 524_288, 1_048_576 };

/// How a request that owned a slot ended.
pub const Outcome = enum { success, cancelled, failed };

/// The requests a scheduler holds, by where each one is: queued, in its prefill pass, or decoding.
/// Packed into one atomic u64 (21 bits per field) so concurrent scrapes never observe torn `running != prefilling + decoding`.
pub const Phases = struct {
    pending: u64 = 0,
    prefilling: u64 = 0,
    decoding: u64 = 0,

    const field_bits = 21;
    const field_mask: u64 = (@as(u64, 1) << field_bits) - 1;

    pub fn running(self: Phases) u64 {
        return self.prefilling + self.decoding;
    }

    fn pack(self: Phases) u64 {
        const w: u64 = @min(self.pending, field_mask);
        const p: u64 = @min(self.prefilling, field_mask);
        const d: u64 = @min(self.decoding, field_mask);
        return w | (p << field_bits) | (d << (2 * field_bits));
    }

    fn unpack(raw: u64) Phases {
        return .{
            .pending = raw & field_mask,
            .prefilling = (raw >> field_bits) & field_mask,
            .decoding = (raw >> (2 * field_bits)) & field_mask,
        };
    }
};

// ---------------------------------------------------------------------------
// Metrics — the single global struct allocated when --metrics is on
// ---------------------------------------------------------------------------

/// All instrumented metrics for one sushi instance.
/// Zero-allocation after init; every field is a lock-free primitive.
pub const Metrics = struct {
    // Hot per-tick inference gauges and packed phase snapshot isolated at `2 * cache_line` ahead
    // of the `cache_line`-aligned `finished` sentinel so Zig's unstable alignment sort can never
    // pack request completion counters, histograms, or 4Hz sampler gauges onto these lines.
    // Real-time throughput source: every token generated so far, by ended and in-flight requests alike. The
    // inference thread adds each slot's new tokens once per decode tick (`publishLiveTokens`), so it never counts a
    // token twice and never goes backwards; at rest it equals the two totals.
    generation_tokens_live: Gauge align(2 * std.atomic.cache_line),
    // Slots in the last batched decode group (0 = the last tick batched nothing).
    batched_group_size: Gauge align(2 * std.atomic.cache_line),
    // The scheduler's admission cap (`max_concurrent`): how wide a decode batch may reach, so a
    // dashboard can slice its batch-size colour scale 1..max_concurrent instead of guessing the top.
    max_concurrent: Gauge align(2 * std.atomic.cache_line),
    // Packed (pending, prefilling, decoding) snapshot; `requests_running` is derived as `prefilling + decoding` on read.
    phases: std.atomic.Value(u64) align(2 * std.atomic.cache_line),

    /// The last `request_log.capacity` finished requests, for `/metrics.json?since=`.
    /// Trailing aligned sentinel: histograms, request counters, and background sampler gauges pack after this.
    finished: request_log.Ring(request_log.capacity) align(std.atomic.cache_line) = .{},

    // Latency histograms (observe in nanoseconds; rendered as seconds)
    ttft_ns: Histogram(LATENCY_BOUNDS_NS.len), // time to first token
    e2e_latency_ns: Histogram(LATENCY_BOUNDS_NS.len), // end-to-end request latency
    prefill_time_ns: Histogram(LATENCY_BOUNDS_NS.len), // prefill phase
    decode_time_ns: Histogram(LATENCY_BOUNDS_NS.len), // decode phase

    // Per-request token histograms (raw counts)
    prompt_tokens_hist: Histogram(TOKEN_BOUNDS.len),
    output_tokens_hist: Histogram(TOKEN_BOUNDS.len),

    // Counters
    prompt_tokens_total: Counter,
    /// Prompt tokens actually FORWARDED through the model during prefill, i.e.
    /// `prompt_tokens - cached_tokens`. Divide the prefill-time histogram by
    /// THIS, never by `prompt_tokens_total`: with the hot prefix cache warm, most
    /// billed prompt tokens are restored, not computed, and the ratio inflates
    /// prefill tok/s by `prompt/(prompt-cached)` (measured 10.6x on a warm
    /// multi-turn 35B MoE session). `vllm:prompt_tokens_total` keeps the vLLM
    /// meaning (all billed prompt tokens) for dashboard compatibility.
    prefill_tokens_total: Counter,
    /// Prompt tokens served straight from the hot prefix cache. Token-level
    /// companion to `prefix_cache_hits_total`, which counts REQUESTS that hit.
    /// Invariant: prefill_tokens_total + prefix_cache_tokens_total == prompt_tokens_total.
    prefix_cache_tokens_total: Counter,
    generation_tokens_total: Counter,
    /// Tokens generated by requests that were cancelled or failed, which `generation_tokens_total` leaves out; the
    /// live gauge keeps them, so it never falls.
    generation_tokens_unfinished_total: Counter,
    requests_success_total: Counter,
    requests_cancelled_total: Counter,
    requests_failed_total: Counter,
    requests_rejected_total: Counter,
    prefix_cache_queries_total: Counter,
    prefix_cache_hits_total: Counter,
    /// Per-decode-step bandwidth accounting (1 step = 1 forward pass, NOT 1 token under MTP/batched decode).
    decode_steps_total: Counter,
    decode_step_bytes_total: Counter,
    decode_step_ns_total: Counter,

    // Gauges (sampled by the background sampler thread; single writer)
    gpu_utilization_pct: Gauge, // 0–100
    gpu_clock_mhz: Gauge, // active-weighted since the last sample; 0 when idle or unreadable
    gpu_clock_max_mhz: Gauge, // top P-state, 0 when the clock is unreadable
    memory_mb: Gauge, // megabytes (phys_footprint)
    /// Estimated active weights + KV read per decode step in SI MB/s (`GB/s * 1000`) over the latest active decode window.
    decode_eff_bw_mbps: Gauge,
    /// Apple Silicon SoC peak unified-memory bandwidth in SI GB/s (`0` when unknown).
    soc_peak_mem_bw_gbps: Gauge,
    /// Live measured SSD expert-streaming read rate in SI MB/s (`GB/s * 1000`); 0 when idle or not streaming.
    ssd_read_mbps: Gauge,
    // Tokens forwarded so far by the prefill currently running, 0 when none is.
    // The OTHER half of the live picture: `generation_tokens_live` only moves
    // during decode, and the prompt-token counter / prefill-time histogram only
    // move when a request completes — so a long prefill was invisible. Set by
    // the sampler from `Scheduler.inflight_prefill_tokens` (published once per
    // prefill CHUNK, never per token).
    prefill_tokens_live: Gauge,
    /// Post-cache tail the in-flight prefill will forward, same scale as
    /// `prefill_tokens_live`; 0 when idle.
    prefill_tokens_expected: Gauge,
    // GPU allocator split (`gpu_mem`). `memory_mb` above is the whole process footprint;
    // these two say where it went. `gpu_active_bytes` is memory in USE,
    // `gpu_cache_bytes` is the reclaimable buffer pool — memory the process
    // HOLDS but is not using.
    // `memory_mb - active` staying flat while `cache` climbs is the #110
    // signature; without these two the gap has no name on any surface.
    gpu_active_bytes: Gauge,
    gpu_cache_bytes: Gauge,
    // qwen4 background page-cache warm of `ngram_table.bin`: bytes read so far; zero when nothing is warming.
    ngram_warm_bytes: Gauge,
    // Slot-ticks that decoded serial beside live company, per `BatchVerdict` reason.
    decode_serial_total: [SERIAL_REASONS.len]Counter,

    pub fn init() Metrics {
        return .{
            .ttft_ns = Histogram(LATENCY_BOUNDS_NS.len).init(LATENCY_BOUNDS_NS),
            .e2e_latency_ns = Histogram(LATENCY_BOUNDS_NS.len).init(LATENCY_BOUNDS_NS),
            .prefill_time_ns = Histogram(LATENCY_BOUNDS_NS.len).init(LATENCY_BOUNDS_NS),
            .decode_time_ns = Histogram(LATENCY_BOUNDS_NS.len).init(LATENCY_BOUNDS_NS),
            .prompt_tokens_hist = Histogram(TOKEN_BOUNDS.len).init(TOKEN_BOUNDS),
            .output_tokens_hist = Histogram(TOKEN_BOUNDS.len).init(TOKEN_BOUNDS),
            .prompt_tokens_total = Counter.init(),
            .prefill_tokens_total = Counter.init(),
            .prefix_cache_tokens_total = Counter.init(),
            .generation_tokens_total = Counter.init(),
            .generation_tokens_unfinished_total = Counter.init(),
            .requests_success_total = Counter.init(),
            .requests_cancelled_total = Counter.init(),
            .requests_failed_total = Counter.init(),
            .requests_rejected_total = Counter.init(),
            .prefix_cache_queries_total = Counter.init(),
            .prefix_cache_hits_total = Counter.init(),
            .decode_steps_total = Counter.init(),
            .decode_step_bytes_total = Counter.init(),
            .decode_step_ns_total = Counter.init(),
            .phases = std.atomic.Value(u64).init(0),
            .gpu_utilization_pct = Gauge.init(),
            .gpu_clock_mhz = Gauge.init(),
            .gpu_clock_max_mhz = Gauge.init(),
            .memory_mb = Gauge.init(),
            .decode_eff_bw_mbps = Gauge.init(),
            .soc_peak_mem_bw_gbps = Gauge.init(),
            .ssd_read_mbps = Gauge.init(),
            .generation_tokens_live = Gauge.init(),
            .prefill_tokens_live = Gauge.init(),
            .prefill_tokens_expected = Gauge.init(),
            .gpu_active_bytes = Gauge.init(),
            .gpu_cache_bytes = Gauge.init(),
            .ngram_warm_bytes = Gauge.init(),
            .batched_group_size = Gauge.init(),
            .max_concurrent = Gauge.init(),
            .decode_serial_total = @splat(Counter.init()),
        };
    }

    /// The queue gauges, from the scheduler's own three counts (`Scheduler.phaseCounts`): stored atomically in one
    /// word so concurrent scrapes never observe torn `running != prefilling + decoding`.
    pub fn setPhases(self: *Metrics, p: Phases) void {
        self.phases.store(p.pack(), .monotonic);
    }

    pub fn loadPhases(self: *const Metrics) Phases {
        return Phases.unpack(self.phases.load(.monotonic));
    }

    /// A request refused before it owned a slot (context overflow, memory preflight).
    pub fn recordRejected(self: *Metrics) void {
        self.requests_rejected_total.inc();
    }

    /// Record one decode forward step's estimated active bytes (`active_weight_bytes + active_kv_bytes`) and
    /// wall duration (`step_ns`). Called once per decode tick (never per token), lock-free relaxed atomics only.
    pub fn recordDecodeStep(self: *Metrics, active_weight_bytes: u64, active_kv_bytes: u64, step_ns: u64) void {
        const total_bytes = active_weight_bytes +| active_kv_bytes;
        if (total_bytes == 0 or step_ns == 0) return;
        self.decode_steps_total.inc();
        self.decode_step_bytes_total.add(total_bytes);
        self.decode_step_ns_total.add(step_ns);
    }

    /// Record per-request metrics once per request that owned a slot.
    ///
    /// `.success`: updates all latency histograms, token histograms, and counters.
    ///
    /// `.cancelled`: only increments `requests_cancelled_total`. Latency histograms are NOT
    /// touched: a cancelled slot's decode_ns is zero or garbage and would poison the distribution.
    ///
    /// `.failed`: only increments `requests_failed_total`, histograms untouched.
    ///
    /// Parameters:
    ///   - `real_ttft_ns`: time from request arrival (Slot.init, pre-queue-wait)
    ///     to first token = queue_wait + prefill. Captured directly at prefill
    ///     completion (`Slot.first_token_ns`) — exact, never derived by
    ///     subtraction. For single-user servers queue wait ≈ 0, so this equals
    ///     `prefill_ns`; for concurrent servers it correctly includes queuing.
    ///   - `prefill_ns`: model prefill phase only (no queue wait).
    ///   - `decode_ns`: decode phase duration.
    ///   - e2e latency = real_ttft_ns + decode_ns (= queue_wait + prefill + decode).
    pub fn recordRequest(
        self: *Metrics,
        outcome: Outcome,
        real_ttft_ns: u64,
        prefill_ns: u64,
        decode_ns: u64,
        prompt_tokens: u32,
        completion_tokens: u32,
        cached_tokens: u32,
    ) void {
        // Wire prefix-cache stats unconditionally: every request queries the cache.
        self.prefix_cache_queries_total.inc();
        if (cached_tokens > 0) self.prefix_cache_hits_total.inc();

        switch (outcome) {
            .success => {},
            .cancelled => {
                self.requests_cancelled_total.inc();
                self.generation_tokens_unfinished_total.add(completion_tokens);
                return;
            },
            .failed => {
                self.requests_failed_total.inc();
                self.generation_tokens_unfinished_total.add(completion_tokens);
                return;
            },
        }

        // Success path — record all instrumented metrics.
        self.requests_success_total.inc();
        self.prompt_tokens_total.add(prompt_tokens);
        // Saturating: a restored prefix can never exceed the prompt, but never
        // let a bad accounting wrap the counter.
        const restored = @min(cached_tokens, prompt_tokens);
        self.prefill_tokens_total.add(prompt_tokens - restored);
        self.prefix_cache_tokens_total.add(restored);
        self.generation_tokens_total.add(completion_tokens);

        self.ttft_ns.observe(real_ttft_ns);
        self.prefill_time_ns.observe(prefill_ns);
        self.decode_time_ns.observe(decode_ns);
        // e2e = queue_wait + prefill + decode  (real_ttft_ns already includes queue)
        self.e2e_latency_ns.observe(real_ttft_ns + decode_ns);

        self.prompt_tokens_hist.observe(@as(u64, prompt_tokens));
        self.output_tokens_hist.observe(@as(u64, completion_tokens));
    }
};

// ---------------------------------------------------------------------------
// renderPrometheus — Prometheus text exposition format (OpenMetrics-compat)
// ---------------------------------------------------------------------------

/// Write all metrics in Prometheus text format to `w`.
/// Called only on the scrape connection thread — never on the inference path.
pub fn renderPrometheus(m: *const Metrics, w: *std.Io.Writer) !void {
    const ns_per_s = 1_000_000_000.0;

    // --- Counters ---
    try writeCounter(w, "vllm:prompt_tokens_total", "Total prompt tokens processed", m.prompt_tokens_total.load());
    try writeCounter(w, "sushi:prefill_tokens_total", "Prompt tokens actually forwarded through prefill (excludes prefix-cache restores) — the correct numerator for prefill tok/s", m.prefill_tokens_total.load());
    try writeCounter(w, "sushi:prefix_cache_tokens_total", "Prompt tokens restored from the hot prefix cache instead of being computed", m.prefix_cache_tokens_total.load());
    try writeCounter(w, "vllm:generation_tokens_total", "Total generated tokens", m.generation_tokens_total.load());
    try writeCounter(w, "sushi:generation_tokens_unfinished_total", "Tokens generated by requests that were cancelled or failed (not in vllm:generation_tokens_total)", m.generation_tokens_unfinished_total.load());
    try writeCounter(w, "vllm:request_success_total", "Completed requests", m.requests_success_total.load());
    try writeCounter(w, "vllm:request_cancelled_total", "Requests cancelled by client disconnect", m.requests_cancelled_total.load());
    try writeCounter(w, "sushi:request_failed_total", "Requests that ended in a generation error", m.requests_failed_total.load());
    try writeCounter(w, "sushi:request_rejected_total", "Requests refused before a slot existed (context overflow, memory preflight)", m.requests_rejected_total.load());
    try writeCounter(w, "vllm:prefix_cache_queries_total", "Prefix cache lookup count", m.prefix_cache_queries_total.load());
    try writeCounter(w, "vllm:prefix_cache_hits_total", "Prefix cache hit count", m.prefix_cache_hits_total.load());
    try writeCounter(w, "sushi:decode_steps_total", "Decode forward steps recorded for effective memory bandwidth estimation", m.decode_steps_total.load());
    try writeCounter(w, "sushi:decode_step_bytes_total", "Estimated active weights + KV bytes read across decode steps (not hardware DRAM counters)", m.decode_step_bytes_total.load());
    try writeCounter(w, "sushi:decode_step_ns_total", "Total wall nanoseconds spent in decode forward steps", m.decode_step_ns_total.load());

    // --- Gauges ---
    const phases = m.loadPhases();
    try writeGauge(w, "vllm:num_requests_running", "Number of requests currently being processed", phases.running());
    try writeGauge(w, "vllm:num_requests_waiting", "Number of requests waiting in the queue", phases.pending);
    try writeGauge(w, "sushi:gpu_utilization_pct", "GPU utilization percentage (IOKit AGXAccelerator)", m.gpu_utilization_pct.load());
    try writeGauge(w, "sushi:gpu_clock_mhz", "GPU clock in MHz, active-weighted over the last sample (IOReport; 0 when idle or unreadable)", m.gpu_clock_mhz.load());
    try writeGauge(w, "sushi:gpu_clock_max_mhz", "Highest GPU P-state frequency in MHz (0 when unreadable)", m.gpu_clock_max_mhz.load());
    try writeGauge(w, "sushi:memory_mb", "Server physical memory footprint in megabytes (phys_footprint)", m.memory_mb.load());
    try writeGauge(w, "sushi:generation_tokens_live", "Generation tokens generated so far by every request, ended or in flight (real-time tok/s source)", m.generation_tokens_live.load());
    try writeGauge(w, "sushi:prefill_tokens_live", "Prompt tokens forwarded so far by the in-flight prefill (0 when idle; real-time prefill tok/s source)", m.prefill_tokens_live.load());
    try writeGauge(w, "sushi:prefill_tokens_expected", "Total tokens the in-flight prefill will forward, post-cache tail on the same scale as prefill_tokens_live (0 when idle; the bar's real target)", m.prefill_tokens_expected.load());
    try writeGauge(w, "sushi:requests_prefilling", "Requests currently in the prefill phase", phases.prefilling);
    try writeGauge(w, "sushi:requests_decoding", "Requests currently in the decode phase", phases.decoding);
    try writeGauge(w, "sushi:gpu_active_bytes", "Bytes the GPU engine allocator currently has in use", m.gpu_active_bytes.load());
    try writeGauge(w, "sushi:gpu_cache_bytes", "Bytes parked in the GPU engine's reclaimable free buffer pool (held by the process, not in use)", m.gpu_cache_bytes.load());
    try writeGauge(w, "sushi:ngram_warm_bytes", "Bytes of the qwen4 n-gram table read so far by the background page-cache warm (0 when off or done with no table resident)", m.ngram_warm_bytes.load());
    try writeGauge(w, "sushi:batched_group_size", "Slots in the last batched decode group (0 when the last tick batched nothing)", m.batched_group_size.load());
    try writeGauge(w, "sushi:max_concurrent", "Requests the scheduler admits at once (the widest a decode batch may reach)", m.max_concurrent.load());
    try writeGauge(w, "sushi:decode_eff_bw_mbps", "Estimated effective memory bandwidth per decode step in SI MB/s (GB/s * 1000; active weights + KV, not hardware DRAM counters)", m.decode_eff_bw_mbps.load());
    try writeGauge(w, "sushi:soc_peak_mem_bw_gbps", "Apple Silicon SoC peak unified-memory bandwidth in SI GB/s (0 when unknown)", m.soc_peak_mem_bw_gbps.load());
    try writeGauge(w, "sushi:ssd_read_mbps", "Live measured SSD expert-streaming read bandwidth in SI MB/s (GB/s * 1000; 0 when idle or not streaming)", m.ssd_read_mbps.load());
    try w.print("# HELP sushi:decode_serial_total Slot-ticks that decoded serial beside other live slots, by reason\n# TYPE sushi:decode_serial_total counter\n", .{});
    for (SERIAL_REASONS, 0..) |name, i| {
        if (name.len == 0) continue;
        try w.print("sushi:decode_serial_total{{reason=\"{s}\"}} {d}\n", .{ name, m.decode_serial_total[i].load() });
    }
    try w.print("\n", .{});
    try write_stats.writePrometheus(write_stats.shared().process.snapshot(), w);
    try cache_stats.writePrometheus(cache_stats.shared().process.snapshot(), w);
    try spec_stats.writePrometheus(spec_stats.shared().process.snapshot(), w);
    try expert_stats.writePrometheus(expert_stats.shared().process.snapshot(), w);

    // --- Latency histograms (nanoseconds → seconds) ---
    try writeHistogram(w, "vllm:time_to_first_token_seconds", "Time to first token in seconds", &m.ttft_ns, ns_per_s);
    try writeHistogram(w, "vllm:e2e_request_latency_seconds", "End-to-end request latency in seconds", &m.e2e_latency_ns, ns_per_s);
    try writeHistogram(w, "vllm:request_prefill_time_seconds", "Prefill phase latency in seconds", &m.prefill_time_ns, ns_per_s);
    try writeHistogram(w, "vllm:request_decode_time_seconds", "Decode phase latency in seconds", &m.decode_time_ns, ns_per_s);

    // --- Token-count histograms (raw counts) ---
    try writeHistogram(w, "vllm:request_prompt_tokens", "Per-request prompt token count distribution", &m.prompt_tokens_hist, 1.0);
    try writeHistogram(w, "vllm:request_generation_tokens", "Per-request output token count distribution", &m.output_tokens_hist, 1.0);
}

/// The process's metrics core, off until `enable`. `get` is one acquire load, null while off, so a reader that
/// sees off keeps the no-op path and one that sees on sees an initialised core. Nothing here calls MLX.
pub const Switch = struct {
    const off = 0;
    const building = 1;
    const on = 2;

    state: std.atomic.Value(u8) = .init(off),
    core: Metrics = undefined,

    pub fn get(self: *Switch) ?*Metrics {
        return if (self.state.load(.acquire) == on) &self.core else null;
    }

    /// Turns metrics on once, whichever thread calls first; true only for the call that did it. A losing
    /// caller returns after the core is ready, so `get` is never null once `enable` has returned.
    pub fn enable(self: *Switch) bool {
        if (self.state.cmpxchgStrong(off, building, .acquire, .monotonic) == null) {
            self.core = Metrics.init();
            self.state.store(on, .release);
            return true;
        }
        while (self.state.load(.acquire) != on) std.atomic.spinLoopHint();
        return false;
    }
};

pub const SharedState = struct {
    process: Switch = .{},
};
pub const state_cell = shared_cell.SharedOwned(.host, SharedState, "metrics_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub fn current() ?*Metrics {
    return shared().process.get();
}

/// The inference thread's view of the sink: a sink it already holds stays, otherwise it adopts the published one.
pub fn adoptPublished(held: ?*Metrics, published: ?*Metrics) ?*Metrics {
    return held orelse published;
}

// ---------------------------------------------------------------------------
// renderJson — open JSON feed (drives the index-page live metrics panel)
// ---------------------------------------------------------------------------

pub const MAX_SESSIONS = 32;

/// One live request's context occupancy, or one idle hot-cache entry (`cached`), published by
/// the inference thread. `context_length` is the model's effective limit, filled at render time
/// by the server. `request_id`, `max_tokens` and `elapsed_seconds` are sushi extensions over the
/// upstream row: the stable submit sequence, the request's own output cap, and the age of the
/// snapshot at publish time; a cached row has no request and carries 0 in all three.
pub const Session = struct {
    pub const Phase = enum { prefill, decode, cached };

    model_buf: [256]u8 = undefined,
    model_len: u16 = 0,
    phase: Phase,
    context_tokens: u32,
    cached_tokens: u32,
    generated_tokens: u32,
    state_bytes: u64,
    context_length: u32 = 0,
    /// Monotonic sequence stamped by `Scheduler.submit` under `queue_mu`;
    /// stable across polls of one request, never reused.
    request_id: u64 = 0,
    /// The request's own `max_tokens` cap, immutable from submission.
    max_tokens: u32 = 0,
    /// Seconds from request arrival to the publish of this snapshot.
    elapsed_seconds: f64 = 0,
    /// Hot-cache entry id: the entry a live row restored from, or a cached row's own; 0 = none.
    /// Not rendered: it only lets `appendUnclaimedCached` list a conversation once.
    entry_id: u64 = 0,
    /// The prompt-processing numbers a `prefill` row carries, in `prompt_progress`'s own terms; null on every other
    /// phase's row, so no other row renders the member.
    prefill: ?Prefill = null,

    pub const Prefill = struct { total: u32, cache: u64, processed: u64, time_ms: u64 };

    pub fn init(model_id: []const u8, phase: Phase, context_tokens: u32, cached_tokens: u32, generated_tokens: u32, state_bytes: u64) Session {
        var s: Session = .{
            .phase = phase,
            .context_tokens = context_tokens,
            .cached_tokens = cached_tokens,
            .generated_tokens = generated_tokens,
            .state_bytes = state_bytes,
        };
        const n = @min(model_id.len, s.model_buf.len);
        @memcpy(s.model_buf[0..n], model_id[0..n]);
        s.model_len = @intCast(n);
        return s;
    }

    pub fn model(self: *const Session) []const u8 {
        return self.model_buf[0..self.model_len];
    }
};

/// Appends to `buf[live_n..]` each cached row no live row in `buf[0..live_n]` restored from,
/// so one conversation is listed once; returns the new row count.
pub fn appendUnclaimedCached(buf: []Session, live_n: usize, cached: []const Session) usize {
    var n = live_n;
    for (cached) |c| {
        if (n == buf.len) break;
        const claimed = for (buf[0..live_n]) |l| {
            if (c.entry_id != 0 and l.entry_id == c.entry_id and std.mem.eql(u8, l.model(), c.model())) break true;
        } else false;
        if (claimed) continue;
        buf[n] = c;
        n += 1;
    }
    return n;
}

/// Write all metrics as a JSON object to `w`.
/// Called only on the scrape connection thread.
pub fn renderJson(m: *const Metrics, sessions: []const Session, w: *std.Io.Writer) !void {
    return renderJsonWith(m, sessions, null, w);
}

/// `history` is a ready `"history":{...}` member (`metrics_history.Ring.writeSince`), appended as the last key.
pub fn renderJsonWith(m: *const Metrics, sessions: []const Session, history: ?[]const u8, w: *std.Io.Writer) !void {
    const ns_per_s = 1_000_000_000.0;

    const phases = m.loadPhases();
    try w.print(
        "{{\"counters\":{{" ++
            "\"prompt_tokens_total\":{d}," ++
            "\"prefill_tokens_total\":{d}," ++
            "\"prefix_cache_tokens_total\":{d}," ++
            "\"generation_tokens_total\":{d}," ++
            "\"generation_tokens_unfinished_total\":{d}," ++
            "\"requests_success_total\":{d}," ++
            "\"requests_cancelled_total\":{d}," ++
            "\"requests_failed_total\":{d}," ++
            "\"requests_rejected_total\":{d}," ++
            "\"prefix_cache_queries_total\":{d}," ++
            "\"prefix_cache_hits_total\":{d}," ++
            "\"decode_steps_total\":{d}," ++
            "\"decode_step_bytes_total\":{d}," ++
            "\"decode_step_ns_total\":{d}" ++
            "}},\"gauges\":{{",
        .{
            m.prompt_tokens_total.load(),
            m.prefill_tokens_total.load(),
            m.prefix_cache_tokens_total.load(),
            m.generation_tokens_total.load(),
            m.generation_tokens_unfinished_total.load(),
            m.requests_success_total.load(),
            m.requests_cancelled_total.load(),
            m.requests_failed_total.load(),
            m.requests_rejected_total.load(),
            m.prefix_cache_queries_total.load(),
            m.prefix_cache_hits_total.load(),
            m.decode_steps_total.load(),
            m.decode_step_bytes_total.load(),
            m.decode_step_ns_total.load(),
        },
    );
    try w.print(
        "\"requests_running\":{d}," ++
            "\"requests_waiting\":{d}," ++
            "\"gpu_utilization_pct\":{d}," ++
            "\"gpu_clock_mhz\":{d}," ++
            "\"gpu_clock_max_mhz\":{d}," ++
            "\"memory_mb\":{d}," ++
            "\"generation_tokens_live\":{d}," ++
            "\"prefill_tokens_live\":{d}," ++
            "\"prefill_tokens_expected\":{d}," ++
            "\"requests_prefilling\":{d}," ++
            "\"requests_decoding\":{d}," ++
            "\"gpu_active_bytes\":{d}," ++
            "\"gpu_cache_bytes\":{d}," ++
            "\"ngram_warm_bytes\":{d}," ++
            "\"batched_group_size\":{d}," ++
            "\"max_concurrent\":{d}," ++
            "\"decode_eff_bw_mbps\":{d}," ++
            "\"soc_peak_mem_bw_gbps\":{d}," ++
            "\"ssd_read_mbps\":{d}" ++
            "}},\"decode_serial\":{{",
        .{
            phases.running(),
            phases.pending,
            m.gpu_utilization_pct.load(),
            m.gpu_clock_mhz.load(),
            m.gpu_clock_max_mhz.load(),
            m.memory_mb.load(),
            m.generation_tokens_live.load(),
            m.prefill_tokens_live.load(),
            m.prefill_tokens_expected.load(),
            phases.prefilling,
            phases.decoding,
            m.gpu_active_bytes.load(),
            m.gpu_cache_bytes.load(),
            m.ngram_warm_bytes.load(),
            m.batched_group_size.load(),
            m.max_concurrent.load(),
            m.decode_eff_bw_mbps.load(),
            m.soc_peak_mem_bw_gbps.load(),
            m.ssd_read_mbps.load(),
        },
    );
    var first = true;
    for (SERIAL_REASONS, 0..) |name, i| {
        if (name.len == 0) continue;
        try w.print("{s}\"{s}\":{d}", .{ if (first) "" else ",", name, m.decode_serial_total[i].load() });
        first = false;
    }
    try w.print("}},", .{});
    try write_stats.writeJson(write_stats.shared().process.snapshot(), w);
    try w.writeAll(",");
    try cache_stats.writeJson(cache_stats.shared().process.snapshot(), w);
    try w.writeAll(",");
    try spec_stats.writeJson(spec_stats.shared().process.snapshot(), w);
    try w.writeAll(",");
    try expert_stats.writeJson(expert_stats.shared().process.snapshot(), w);
    try w.print(",\"histograms\":{{", .{});

    try writeHistogramJson(w, "time_to_first_token_seconds", &m.ttft_ns, ns_per_s);
    try w.print(",", .{});
    try writeHistogramJson(w, "e2e_request_latency_seconds", &m.e2e_latency_ns, ns_per_s);
    try w.print(",", .{});
    try writeHistogramJson(w, "prefill_time_seconds", &m.prefill_time_ns, ns_per_s);
    try w.print(",", .{});
    try writeHistogramJson(w, "decode_time_seconds", &m.decode_time_ns, ns_per_s);
    try w.print(",", .{});
    try writeHistogramJson(w, "prompt_tokens", &m.prompt_tokens_hist, 1.0);
    try w.print(",", .{});
    try writeHistogramJson(w, "output_tokens", &m.output_tokens_hist, 1.0);

    try w.print("}},\"sessions\":[", .{});
    for (sessions, 0..) |*s, i| {
        if (i > 0) try w.print(",", .{});
        try w.print("{{\"model\":", .{});
        try std.json.Stringify.encodeJsonString(s.model(), .{}, w);
        try w.print(",\"request_id\":{d},\"phase\":\"{s}\",\"context_tokens\":{d},\"context_length\":{d},\"cached_tokens\":{d},\"generated_tokens\":{d},\"max_tokens\":{d},\"elapsed_seconds\":{d},\"state_bytes\":{d}", .{
            s.request_id, @tagName(s.phase), s.context_tokens, s.context_length, s.cached_tokens, s.generated_tokens, s.max_tokens, s.elapsed_seconds, s.state_bytes,
        });
        if (s.prefill) |p| try w.print(",\"prefill\":{{\"total\":{d},\"cache\":{d},\"processed\":{d},\"time_ms\":{d}}}", .{ p.total, p.cache, p.processed, p.time_ms });
        try w.print("}}", .{});
    }
    try w.writeAll("]");
    if (history) |h| try w.print(",{s}", .{h});
    try w.writeAll("}");
}

// ---------------------------------------------------------------------------
// Internal render helpers
// ---------------------------------------------------------------------------

fn writeCounter(w: *std.Io.Writer, name: []const u8, help: []const u8, value: u64) !void {
    try w.print("# HELP {s} {s}\n", .{ name, help });
    try w.print("# TYPE {s} counter\n", .{name});
    try w.print("{s} {d}\n\n", .{ name, value });
}

fn writeGauge(w: *std.Io.Writer, name: []const u8, help: []const u8, value: u64) !void {
    try w.print("# HELP {s} {s}\n", .{ name, help });
    try w.print("# TYPE {s} gauge\n", .{name});
    try w.print("{s} {d}\n\n", .{ name, value });
}

/// Render a Histogram(N) in Prometheus text format.
/// `hist` is `*const Histogram(N)` for any comptime N (accepted via anytype).
/// `per_unit` is the raw units in one display unit (1e9 for ns→s, 1.0 for counts): a bound is divided, so `le` is the
/// decimal the bound names.
fn writeHistogram(w: *std.Io.Writer, name: []const u8, help: []const u8, hist: anytype, per_unit: f64) !void {
    try w.print("# HELP {s} {s}\n", .{ name, help });
    try w.print("# TYPE {s} histogram\n", .{name});

    var cumulative: u64 = 0;
    for (hist.bounds, 0..) |bound, i| {
        cumulative += hist.buckets[i].load(.monotonic);
        const bound_f = @as(f64, @floatFromInt(bound)) / per_unit;
        try w.print("{s}_bucket{{le=\"{d}\"}} {d}\n", .{ name, bound_f, cumulative });
    }
    // +Inf bucket (index == bounds.len)
    cumulative += hist.buckets[hist.bounds.len].load(.monotonic);
    try w.print("{s}_bucket{{le=\"+Inf\"}} {d}\n", .{ name, cumulative });

    const sum_f = @as(f64, @floatFromInt(hist.sum.load(.monotonic))) / per_unit;
    try w.print("{s}_sum {d}\n", .{ name, sum_f });
    try w.print("{s}_count {d}\n\n", .{ name, hist.count.load(.monotonic) });
}

/// Render a Histogram(N) as a JSON object with cumulative bucket counts.
/// `per_unit` as in `writeHistogram`.
fn writeHistogramJson(w: *std.Io.Writer, name: []const u8, hist: anytype, per_unit: f64) !void {
    try w.print("\"{s}\":{{\"count\":{d},\"sum\":{d},\"bounds\":[", .{
        name,
        hist.count.load(.monotonic),
        @as(f64, @floatFromInt(hist.sum.load(.monotonic))) / per_unit,
    });

    for (hist.bounds, 0..) |bound, i| {
        if (i > 0) try w.print(",", .{});
        try w.print("{d}", .{@as(f64, @floatFromInt(bound)) / per_unit});
    }

    try w.print("],\"bucket_counts\":[", .{});
    var cumulative: u64 = 0;
    for (hist.bounds, 0..) |_, i| {
        if (i > 0) try w.print(",", .{});
        cumulative += hist.buckets[i].load(.monotonic);
        try w.print("{d}", .{cumulative});
    }
    // +Inf bucket (index == bounds.len)
    cumulative += hist.buckets[hist.bounds.len].load(.monotonic);
    try w.print(",{d}]}}", .{cumulative});
}

/// Monotonically increasing lock-free counter.
/// Safe to add from any thread; use load() to snapshot.
/// Label per `sched_policy.BatchVerdict` tag; `.ok` is not a serial reason and renders nothing.
pub const SERIAL_REASONS = blk: {
    const V = sched_policy.BatchVerdict;
    const fields = @typeInfo(V).@"enum".field_names;
    var names: [fields.len][]const u8 = undefined;
    for (fields, 0..) |f, i| names[i] = if (std.mem.eql(u8, f, "ok")) "" else f;
    break :blk names;
};

pub const Counter = struct {
    value: std.atomic.Value(u64),

    pub fn init() Counter {
        return .{ .value = std.atomic.Value(u64).init(0) };
    }

    /// Increment by n. Lock-free; safe from any thread.
    pub fn add(self: *Counter, n: u64) void {
        _ = self.value.fetchAdd(n, .monotonic);
    }

    /// Increment by 1. Convenience wrapper over add(1).
    pub fn inc(self: *Counter) void {
        self.add(1);
    }

    pub fn load(self: *const Counter) u64 {
        return self.value.load(.monotonic);
    }
};

/// Instantaneous gauge — can be set to any u64. Intended for a single
/// owner (sampler thread); multiple concurrent writers are unsound because
/// there is no CAS retry and the last store wins non-deterministically.
pub const Gauge = struct {
    value: std.atomic.Value(u64),

    pub fn init() Gauge {
        return .{ .value = std.atomic.Value(u64).init(0) };
    }

    /// Set to v. Single-owner assumption — see struct doc.
    pub fn set(self: *Gauge, v: u64) void {
        self.value.store(v, .monotonic);
    }

    pub fn load(self: *const Gauge) u64 {
        return self.value.load(.monotonic);
    }
};

/// Fixed-capacity, lock-free cumulative histogram. `N` is the number of finite
/// upper bounds; there is an implicit `+Inf` bucket, so `buckets.len == N + 1`.
/// Values are unsigned native units (nanoseconds for latencies, raw counts for
/// token tallies); the Prometheus renderer applies a scale factor for display.
pub fn Histogram(comptime N: usize) type {
    return struct {
        const Self = @This();

        /// Ascending finite upper bounds, in native units.
        bounds: [N]u64,
        /// Per-bucket observation counts. `buckets[i]` counts values in
        /// `(bounds[i-1], bounds[i]]`; `buckets[N]` is the `+Inf` overflow.
        buckets: [N + 1]std.atomic.Value(u64),
        /// Sum of all observed values, native units.
        sum: std.atomic.Value(u64),
        /// Total observation count (== sum of all buckets).
        count: std.atomic.Value(u64),

        pub fn init(bounds: [N]u64) Self {
            return .{
                .bounds = bounds,
                .buckets = @splat(std.atomic.Value(u64).init(0)),
                .sum = std.atomic.Value(u64).init(0),
                .count = std.atomic.Value(u64).init(0),
            };
        }

        /// Record one observation. Lock-free; safe from any thread.
        pub fn observe(self: *Self, v: u64) void {
            var i: usize = 0;
            while (i < N and v > self.bounds[i]) : (i += 1) {}
            _ = self.buckets[i].fetchAdd(1, .monotonic);
            _ = self.sum.fetchAdd(v, .monotonic);
            _ = self.count.fetchAdd(1, .monotonic);
        }
    };
}

test "Counter.add accumulates monotonically" {
    const testing = std.testing;
    var c = Counter.init();
    c.add(10);
    c.add(5);
    c.inc();
    try testing.expectEqual(@as(u64, 16), c.load());
}

test "Gauge.set and load" {
    const testing = std.testing;
    var g = Gauge.init();
    try testing.expectEqual(@as(u64, 0), g.load());
    g.set(75);
    try testing.expectEqual(@as(u64, 75), g.load());
    g.set(0);
    try testing.expectEqual(@as(u64, 0), g.load());
}

test "prefill throughput must exclude cache-restored tokens" {
    const testing = std.testing;
    // `prompt_tokens_total` counts the FULL prompt, including tokens the hot
    // prefix cache restored without forwarding them. Dividing that by
    // `prefill_time_seconds` (which only ticks for work actually done) inflates
    // prefill tok/s by prompt/(prompt-cached). Live 2026-07-09: a 35B MoE with
    // a 91% token-level cache hit rate reported 9.8K tok/s where the server's
    // own log line said ~220-1100. The panel needs the FORWARDED token count.
    var m = Metrics.init();
    m.recordRequest(.success, 1_000_000, 100_000_000, 500_000_000, 1000, 50, 900);

    // vLLM semantics preserved: every prompt token is billed.
    try testing.expectEqual(@as(u64, 1000), m.prompt_tokens_total.load());
    // ...but only 100 tokens were actually pushed through the model.
    try testing.expectEqual(@as(u64, 100), m.prefill_tokens_total.load());
    try testing.expectEqual(@as(u64, 900), m.prefix_cache_tokens_total.load());

    // Universal invariant: forwarded + restored == billed.
    try testing.expectEqual(
        m.prompt_tokens_total.load(),
        m.prefill_tokens_total.load() + m.prefix_cache_tokens_total.load(),
    );

    // A cold request (no cache hit) forwards everything.
    m.recordRequest(.success, 1_000_000, 100_000_000, 500_000_000, 400, 10, 0);
    try testing.expectEqual(@as(u64, 500), m.prefill_tokens_total.load());
    try testing.expectEqual(@as(u64, 900), m.prefix_cache_tokens_total.load());

    // Degenerate: cached >= prompt must saturate (restore 10, not 99) and never wrap.
    m.recordRequest(.success, 1_000_000, 100_000_000, 500_000_000, 10, 1, 99);
    try testing.expectEqual(@as(u64, 500), m.prefill_tokens_total.load());
    try testing.expectEqual(@as(u64, 910), m.prefix_cache_tokens_total.load());
    // Invariant survives the saturation.
    try testing.expectEqual(
        m.prompt_tokens_total.load(),
        m.prefill_tokens_total.load() + m.prefix_cache_tokens_total.load(),
    );

    var buf: [32 * 1024]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try renderPrometheus(&m, &w);
    try testing.expect(std.mem.indexOf(u8, w.buffered(), "sushi:prefill_tokens_total 500") != null);
    try testing.expect(std.mem.indexOf(u8, w.buffered(), "sushi:prefix_cache_tokens_total 910") != null);

    // The index panel polls /metrics.json and divides by `prefill_tokens_total`.
    var jbuf: [8192]u8 = undefined;
    var jw = std.Io.Writer.fixed(&jbuf);
    try renderJson(&m, &.{}, &jw);
    const j = jw.buffered();
    try testing.expect(std.mem.indexOf(u8, j, "\"prefill_tokens_total\":500") != null);
    try testing.expect(std.mem.indexOf(u8, j, "\"prefix_cache_tokens_total\":910") != null);
}

test "prefill progress is exposed live, not only at request completion" {
    const testing = std.testing;
    // `prompt_tokens_total` and the prefill_time histogram only advance when a
    // request FINISHES, and generated tokens only accrue during decode. So a
    // multi-minute prefill pinned the GPU while the panel showed 0 / "—".
    // `prefill_tokens_live` is the missing signal: tokens forwarded so far by
    // the in-flight prefill, 0 when none is running.
    var m = Metrics.init();
    m.prefill_tokens_live.set(16384);
    m.prefill_tokens_expected.set(48000);

    var buf: [32 * 1024]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try renderPrometheus(&m, &w);
    const out = w.buffered();
    try testing.expect(std.mem.indexOf(u8, out, "# TYPE sushi:prefill_tokens_live gauge") != null);
    try testing.expect(std.mem.indexOf(u8, out, "sushi:prefill_tokens_live 16384") != null);
    try testing.expect(std.mem.indexOf(u8, out, "sushi:prefill_tokens_expected 48000") != null);

    var jbuf: [8192]u8 = undefined;
    var jw = std.Io.Writer.fixed(&jbuf);
    try renderJson(&m, &.{}, &jw);
    try testing.expect(std.mem.indexOf(u8, jw.buffered(), "\"prefill_tokens_live\":16384") != null);
    try testing.expect(std.mem.indexOf(u8, jw.buffered(), "\"prefill_tokens_expected\":48000") != null);

    // At rest both gauges are zero.
    m.prefill_tokens_live.set(0);
    m.prefill_tokens_expected.set(0);
    try testing.expectEqual(@as(u64, 0), m.prefill_tokens_live.load());
    try testing.expectEqual(@as(u64, 0), m.prefill_tokens_expected.load());

    // The phase flag is separate from the token count: it flips at prefill
    // START, so the panel isn't blind for the ~40 s a 27B takes to finish its
    // first 8192-token chunk.
    m.setPhases(.{ .prefilling = 1 });
    var b2: [32 * 1024]u8 = undefined;
    var w2 = std.Io.Writer.fixed(&b2);
    try renderPrometheus(&m, &w2);
    try testing.expect(std.mem.indexOf(u8, w2.buffered(), "sushi:requests_prefilling 1") != null);

    var j2: [8192]u8 = undefined;
    var jw2 = std.Io.Writer.fixed(&j2);
    try renderJson(&m, &.{}, &jw2);
    try testing.expect(std.mem.indexOf(u8, jw2.buffered(), "\"requests_prefilling\":1") != null);
}

test "the queue gauges are the scheduler's three counts: waiting is its pending, running its prefilling and decoding, never one that counts a queued request" {
    const testing = std.testing;
    var m = Metrics.init();
    // Seven requests on a four-row load: three queued, one in its prefill, three decoding.
    m.setPhases(.{ .pending = 3, .prefilling = 1, .decoding = 3 });
    try testing.expectEqual(Phases{ .pending = 3, .prefilling = 1, .decoding = 3 }, m.loadPhases());
    try testing.expectEqual(@as(u64, 4), m.loadPhases().running());
    var buf: [32 * 1024]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try renderPrometheus(&m, &w);
    for ([_][]const u8{ "vllm:num_requests_waiting 3\n", "vllm:num_requests_running 4\n", "sushi:requests_prefilling 1\n", "sushi:requests_decoding 3\n" }) |line| {
        try testing.expect(std.mem.indexOf(u8, w.buffered(), line) != null);
    }
    var jbuf: [16 * 1024]u8 = undefined;
    var jw = std.Io.Writer.fixed(&jbuf);
    try renderJson(&m, &.{}, &jw);
    for ([_][]const u8{ "\"requests_waiting\":3,", "\"requests_running\":4,", "\"requests_prefilling\":1,", "\"requests_decoding\":3," }) |field| {
        try testing.expect(std.mem.indexOf(u8, jw.buffered(), field) != null);
    }
}

test "renderPrometheus emits well-formed Prometheus text" {
    const testing = std.testing;
    var m = Metrics.init();
    m.prompt_tokens_total.add(42);
    m.generation_tokens_total.add(100);
    m.setPhases(.{ .decoding = 3 });
    m.generation_tokens_live.set(137); // 100 completed + 37 in-flight
    m.gpu_active_bytes.set(4096);
    m.gpu_cache_bytes.set(2048);
    // Observe one 50ms TTFT (50_000_000 ns) — lands in bucket for 50ms le bound
    m.ttft_ns.observe(50_000_000);

    var buf: [32 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderPrometheus(&m, &w);
    const out = buf[0..w.end];

    // Counter TYPE + value line present
    try testing.expect(std.mem.indexOf(u8, out, "# TYPE vllm:prompt_tokens_total counter") != null);
    try testing.expect(std.mem.indexOf(u8, out, "vllm:prompt_tokens_total 42") != null);
    // Gauge TYPE + value line present
    try testing.expect(std.mem.indexOf(u8, out, "# TYPE vllm:num_requests_running gauge") != null);
    try testing.expect(std.mem.indexOf(u8, out, "vllm:num_requests_running 3") != null);
    // Real-time live-token gauge present (drives the panel's low-latency tok/s)
    try testing.expect(std.mem.indexOf(u8, out, "# TYPE sushi:generation_tokens_live gauge") != null);
    try testing.expect(std.mem.indexOf(u8, out, "sushi:generation_tokens_live 137") != null);
    // GPU memory split gauges (clean 2.0 cutover, no legacy sushi:mlx_* names)
    try testing.expect(std.mem.indexOf(u8, out, "sushi:gpu_active_bytes 4096\n") != null);
    try testing.expect(std.mem.indexOf(u8, out, "sushi:gpu_cache_bytes 2048\n") != null);
    try testing.expect(std.mem.indexOf(u8, out, "sushi:mlx_") == null);
    // Histogram has _bucket{le="+Inf"}, _sum, _count lines
    try testing.expect(std.mem.indexOf(u8, out, "vllm:time_to_first_token_seconds_bucket{le=\"+Inf\"}") != null);
    try testing.expect(std.mem.indexOf(u8, out, "vllm:time_to_first_token_seconds_sum ") != null);
    try testing.expect(std.mem.indexOf(u8, out, "vllm:time_to_first_token_seconds_count 1") != null);
}

test "Counter concurrent writes are not lost" {
    const testing = std.testing;
    const N_THREADS = 4;
    const N_ITERS = 10_000;
    var c = Counter.init();

    const Ctx = struct {
        counter: *Counter,
        fn run(ctx: *@This()) void {
            for (0..N_ITERS) |_| ctx.counter.inc();
        }
    };

    var ctxs: [N_THREADS]Ctx = undefined;
    var threads: [N_THREADS]std.Thread = undefined;
    for (&ctxs, &threads) |*ctx, *t| {
        ctx.* = .{ .counter = &c };
        t.* = try std.Thread.spawn(.{}, Ctx.run, .{ctx});
    }
    for (&threads) |*t| t.join();
    try testing.expectEqual(@as(u64, N_THREADS * N_ITERS), c.load());
}

test "Metrics.recordRequest increments correct fields on success" {
    const testing = std.testing;
    var m = Metrics.init();
    // real_ttft=60ms (includes 10ms queue wait + 50ms prefill), prefill=50ms, decode=200ms
    m.recordRequest(.success, 60_000_000, 50_000_000, 200_000_000, 128, 64, 20);

    try testing.expectEqual(@as(u64, 1), m.requests_success_total.load());
    try testing.expectEqual(@as(u64, 0), m.requests_cancelled_total.load());
    try testing.expectEqual(@as(u64, 128), m.prompt_tokens_total.load());
    try testing.expectEqual(@as(u64, 64), m.generation_tokens_total.load());
    // TTFT histogram got one observation (60ms)
    try testing.expectEqual(@as(u64, 1), m.ttft_ns.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 60_000_000), m.ttft_ns.sum.load(.monotonic));
    // Prefill histogram separately (50ms)
    try testing.expectEqual(@as(u64, 1), m.prefill_time_ns.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 50_000_000), m.prefill_time_ns.sum.load(.monotonic));
    // Decode histogram (200ms)
    try testing.expectEqual(@as(u64, 1), m.decode_time_ns.count.load(.monotonic));
    // e2e = real_ttft + decode = 60ms + 200ms = 260ms
    try testing.expectEqual(@as(u64, 260_000_000), m.e2e_latency_ns.sum.load(.monotonic));
    // Token histograms
    try testing.expectEqual(@as(u64, 1), m.prompt_tokens_hist.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 1), m.output_tokens_hist.count.load(.monotonic));
    // Cache counters — called with cached_tokens=20, so query+hit both increment
    try testing.expectEqual(@as(u64, 1), m.prefix_cache_queries_total.load());
    try testing.expectEqual(@as(u64, 1), m.prefix_cache_hits_total.load());
}

test "Metrics.recordRequest skips histograms on cancelled request" {
    const testing = std.testing;
    var m = Metrics.init();
    m.recordRequest(.cancelled, 50_000_000, 50_000_000, 0, 128, 0, 0);

    try testing.expectEqual(@as(u64, 0), m.requests_success_total.load());
    try testing.expectEqual(@as(u64, 1), m.requests_cancelled_total.load());
    // Latency histograms must NOT be touched
    try testing.expectEqual(@as(u64, 0), m.ttft_ns.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), m.decode_time_ns.count.load(.monotonic));
    // Token counters also NOT touched on cancel
    try testing.expectEqual(@as(u64, 0), m.prompt_tokens_total.load());
    try testing.expectEqual(@as(u64, 0), m.generation_tokens_total.load());
    // Cache counters ARE touched even on cancel (the cache was still queried)
    try testing.expectEqual(@as(u64, 1), m.prefix_cache_queries_total.load());
    // cached_tokens=0 → no hit
    try testing.expectEqual(@as(u64, 0), m.prefix_cache_hits_total.load());
}

test "a long-context request lands in a bounded bucket: its prompt up to the 1M context, its seconds up to 300" {
    const testing = std.testing;
    var m = Metrics.init();
    // A 400k-token prompt whose first token took 100 s and whose reply took another 150 s.
    m.recordRequest(.success, 100 * std.time.ns_per_s, 90 * std.time.ns_per_s, 150 * std.time.ns_per_s, 400_000, 20_000, 0);
    var buf: [32 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderPrometheus(&m, &w);
    const out = w.buffered();
    for ([_][]const u8{
        "vllm:request_prompt_tokens_bucket{le=\"131072\"} 0\n",
        "vllm:request_prompt_tokens_bucket{le=\"524288\"} 1\n",
        "vllm:request_prompt_tokens_bucket{le=\"1048576\"} 1\n",
        "vllm:request_generation_tokens_bucket{le=\"8192\"} 0\n",
        "vllm:request_generation_tokens_bucket{le=\"32768\"} 1\n",
        "vllm:time_to_first_token_seconds_bucket{le=\"60\"} 0\n",
        "vllm:time_to_first_token_seconds_bucket{le=\"120\"} 1\n",
        "vllm:request_decode_time_seconds_bucket{le=\"120\"} 0\n",
        "vllm:request_decode_time_seconds_bucket{le=\"300\"} 1\n",
        "vllm:e2e_request_latency_seconds_bucket{le=\"300\"} 1\n",
    }) |line| {
        errdefer std.debug.print("missing: {s}", .{line});
        try testing.expect(std.mem.indexOf(u8, out, line) != null);
    }
}

test "Histogram.observe places values in the correct bucket" {
    const testing = std.testing;
    var h = Histogram(3).init(.{ 10, 100, 1000 });

    h.observe(5); // → bucket 0   (<= 10)
    h.observe(50); // → bucket 1  (<= 100)
    h.observe(500); // → bucket 2 (<= 1000)
    h.observe(5000); // → bucket 3 (+Inf overflow)
    h.observe(10); // → bucket 0  (boundary is inclusive upper)

    try testing.expectEqual(@as(u64, 2), h.buckets[0].load(.monotonic));
    try testing.expectEqual(@as(u64, 1), h.buckets[1].load(.monotonic));
    try testing.expectEqual(@as(u64, 1), h.buckets[2].load(.monotonic));
    try testing.expectEqual(@as(u64, 1), h.buckets[3].load(.monotonic));
    try testing.expectEqual(@as(u64, 5), h.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 5565), h.sum.load(.monotonic));
}

test "renderJson emits valid JSON with correct structure" {
    const testing = std.testing;
    var m = Metrics.init();
    m.requests_success_total.inc();
    m.prompt_tokens_total.add(100);
    m.generation_tokens_live.set(55);
    m.gpu_active_bytes.set(8192);
    m.gpu_cache_bytes.set(1024);
    m.ttft_ns.observe(50_000_000); // 50ms

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderJson(&m, &.{}, &w);
    const out = buf[0..w.end];

    // Must be valid-ish JSON (starts { ends })
    try testing.expect(out[0] == '{');
    try testing.expect(out[out.len - 1] == '}');
    // Must contain key structure fields
    try testing.expect(std.mem.indexOf(u8, out, "\"counters\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"gauges\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"histograms\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"requests_success_total\":1") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"prompt_tokens_total\":100") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"generation_tokens_live\":55") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"gpu_active_bytes\":8192") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"gpu_cache_bytes\":1024") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"mlx_active_bytes\"") == null);
    try testing.expect(std.mem.indexOf(u8, out, "\"mlx_cache_bytes\"") == null);
    try testing.expect(std.mem.indexOf(u8, out, "\"time_to_first_token_seconds\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"bucket_counts\"") != null);
}

test "renderJson output parses as valid JSON via stdlib parser" {
    const testing = std.testing;
    // Zero-state (first load): verify sum=0 doesn't produce invalid tokens like 0e0
    var m0 = Metrics.init();
    var buf0: [64 * 1024]u8 = undefined;
    var w0: std.Io.Writer = .fixed(&buf0);
    try renderJson(&m0, &.{}, &w0);
    const out0 = buf0[0..w0.end];

    const parsed0 = try std.json.parseFromSlice(std.json.Value, testing.allocator, out0, .{});
    defer parsed0.deinit();
    const obj0 = parsed0.value.object;
    try testing.expect(obj0.get("counters") != null);
    try testing.expect(obj0.get("gauges") != null);
    try testing.expect(obj0.get("histograms") != null);

    // Non-zero state: observe values and re-verify parseability
    var m1 = Metrics.init();
    m1.requests_success_total.inc();
    m1.prompt_tokens_total.add(512);
    m1.ttft_ns.observe(50_000_000); // 50ms
    m1.gpu_utilization_pct.set(42);

    var buf1: [64 * 1024]u8 = undefined;
    var w1: std.Io.Writer = .fixed(&buf1);
    try renderJson(&m1, &.{}, &w1);
    const out1 = buf1[0..w1.end];

    const parsed1 = try std.json.parseFromSlice(std.json.Value, testing.allocator, out1, .{});
    defer parsed1.deinit();
    const obj1 = parsed1.value.object;
    try testing.expect(obj1.get("counters") != null);
    // Verify counters sub-object has expected key
    const counters = obj1.get("counters").?.object;
    try testing.expectEqual(@as(i64, 1), counters.get("requests_success_total").?.integer);
}

test "speculative and prefix cache tier counters are on both surfaces" {
    const testing = std.testing;
    spec_stats.shared().process.record(.mtp, .{ .rounds = 3, .drafted = 9, .accepted = 6 }, &.{});
    cache_stats.shared().process.recordHit(.ssd);
    cache_stats.shared().process.recordEviction(.hot, 64);
    cache_stats.shared().process.setHotBytes(4096);
    var m = Metrics.init();

    var jbuf: [64 * 1024]u8 = undefined;
    var jw: std.Io.Writer = .fixed(&jbuf);
    try renderJson(&m, &.{}, &jw);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, jbuf[0..jw.end], .{});
    defer parsed.deinit();
    const mtp = parsed.value.object.get("speculative").?.object.get("mtp").?.object;
    try testing.expect(mtp.get("rounds").?.integer >= 3);
    try testing.expect(mtp.get("accepted").?.integer >= 6);
    const tiers = parsed.value.object.get("prefix_cache_tiers").?.object;
    try testing.expect(tiers.get("hits").?.object.get("ssd").?.integer >= 1);
    try testing.expect(tiers.get("evictions").?.object.get("hot").?.integer >= 1);

    var pbuf: [64 * 1024]u8 = undefined;
    var pw: std.Io.Writer = .fixed(&pbuf);
    try renderPrometheus(&m, &pw);
    const prom = pbuf[0..pw.end];
    try testing.expect(std.mem.indexOf(u8, prom, "sushi:spec_rounds_total{mode=\"mtp\"}") != null);
    try testing.expect(std.mem.indexOf(u8, prom, "sushi:prefix_cache_tier_hits_total{tier=\"ssd\"}") != null);
    try testing.expect(std.mem.indexOf(u8, prom, "sushi:prefix_cache_hot_bytes ") != null);
}

test "the streamed-expert counters are on both surfaces" {
    const testing = std.testing;
    expert_stats.shared().process.recordForward(.{ .wall_ns = 1, .routes = 8, .hits = 6, .fill_bytes = 2, .fill_ns = 1, .ssd_read_bytes = 3 });
    var m = Metrics.init();

    var jbuf: [64 * 1024]u8 = undefined;
    var jw: std.Io.Writer = .fixed(&jbuf);
    try renderJson(&m, &.{}, &jw);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, jbuf[0..jw.end], .{});
    defer parsed.deinit();
    const ex = parsed.value.object.get("expert_stream").?.object;
    try testing.expect(ex.get("routes").?.integer >= 8);
    try testing.expect(ex.get("hits").?.integer >= 6);

    var pbuf: [64 * 1024]u8 = undefined;
    var pw: std.Io.Writer = .fixed(&pbuf);
    try renderPrometheus(&m, &pw);
    try testing.expect(std.mem.indexOf(u8, pbuf[0..pw.end], "sushi:expert_stream_hits_total ") != null);
}

test "gpu clock gauges are on both surfaces" {
    const testing = std.testing;
    var m = Metrics.init();
    m.gpu_clock_mhz.set(1193);
    m.gpu_clock_max_mhz.set(1620);
    var jbuf: [64 * 1024]u8 = undefined;
    var jw: std.Io.Writer = .fixed(&jbuf);
    try renderJson(&m, &.{}, &jw);
    try testing.expect(std.mem.indexOf(u8, jbuf[0..jw.end], "\"gpu_clock_mhz\":1193,\"gpu_clock_max_mhz\":1620,") != null);
    var pbuf: [64 * 1024]u8 = undefined;
    var pw: std.Io.Writer = .fixed(&pbuf);
    try renderPrometheus(&m, &pw);
    try testing.expect(std.mem.indexOf(u8, pbuf[0..pw.end], "sushi:gpu_clock_mhz 1193") != null);
    try testing.expect(std.mem.indexOf(u8, pbuf[0..pw.end], "sushi:gpu_clock_max_mhz 1620") != null);
}

test "ngram_warm_bytes is a zero-when-off gauge on both surfaces" {
    const testing = std.testing;
    var m = Metrics.init();
    var jbuf: [64 * 1024]u8 = undefined;
    var jw: std.Io.Writer = .fixed(&jbuf);
    try renderJson(&m, &.{}, &jw);
    try testing.expect(std.mem.indexOf(u8, jbuf[0..jw.end], "\"ngram_warm_bytes\":0") != null);

    m.ngram_warm_bytes.set(17_179_869_184);
    var pbuf: [64 * 1024]u8 = undefined;
    var pw: std.Io.Writer = .fixed(&pbuf);
    try renderPrometheus(&m, &pw);
    try testing.expect(std.mem.indexOf(u8, pbuf[0..pw.end], "sushi:ngram_warm_bytes 17179869184") != null);
}

test "decode_serial_total carries one labelled series per serial reason, never ok" {
    const testing = std.testing;
    var m = Metrics.init();
    m.decode_serial_total[@backingInt(sched_policy.BatchVerdict.spec_active)].add(3);
    m.batched_group_size.set(2);

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderPrometheus(&m, &w);
    const out = buf[0..w.end];
    try testing.expect(std.mem.indexOf(u8, out, "sushi:decode_serial_total{reason=\"spec_active\"} 3\n") != null);
    try testing.expect(std.mem.indexOf(u8, out, "reason=\"ok\"") == null);
    try testing.expect(std.mem.indexOf(u8, out, "sushi:batched_group_size 2\n") != null);

    // The batch dashboard's colour scale needs the admission cap on both surfaces.
    m.max_concurrent.set(4);
    try renderPrometheus(&m, &w);
    try testing.expect(std.mem.indexOf(u8, w.buffered(), "sushi:max_concurrent 4\n") != null);

    var jbuf: [64 * 1024]u8 = undefined;
    var jw: std.Io.Writer = .fixed(&jbuf);
    try renderJson(&m, &.{}, &jw);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, jbuf[0..jw.end], .{});
    defer parsed.deinit();
    const serial = parsed.value.object.get("decode_serial").?.object;
    try testing.expectEqual(@as(i64, 3), serial.get("spec_active").?.integer);
    try testing.expect(serial.get("ok") == null);
    const gauges = parsed.value.object.get("gauges").?.object;
    try testing.expectEqual(@as(i64, 4), gauges.get("max_concurrent").?.integer);
}

test "renderJson lists each live session's context against its model's limit" {
    const testing = std.testing;
    var m = Metrics.init();
    var s1 = Session.init("org/pack \"q\"", .decode, 1700, 1200, 200, 4096);
    s1.context_length = 8192;
    s1.request_id = 42;
    s1.max_tokens = 32000;
    s1.elapsed_seconds = 12.5;
    const s2 = Session.init("org/plain", .prefill, 512, 0, 0, 1024);

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderJson(&m, &.{ s1, s2 }, &w);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, buf[0..w.end], .{});
    defer parsed.deinit();
    const rows = parsed.value.object.get("sessions").?.array.items;
    try testing.expectEqual(@as(usize, 2), rows.len);
    const row = rows[0].object;
    try testing.expectEqualStrings("org/pack \"q\"", row.get("model").?.string);
    try testing.expectEqual(@as(i64, 42), row.get("request_id").?.integer);
    try testing.expectEqualStrings("decode", row.get("phase").?.string);
    try testing.expectEqual(@as(i64, 1700), row.get("context_tokens").?.integer);
    try testing.expectEqual(@as(i64, 8192), row.get("context_length").?.integer);
    try testing.expectEqual(@as(i64, 1200), row.get("cached_tokens").?.integer);
    try testing.expectEqual(@as(i64, 200), row.get("generated_tokens").?.integer);
    try testing.expectEqual(@as(i64, 32000), row.get("max_tokens").?.integer);
    try testing.expectApproxEqAbs(@as(f64, 12.5), row.get("elapsed_seconds").?.float, 0.0001);
    try testing.expectEqual(@as(i64, 4096), row.get("state_bytes").?.integer);
    // The second row's phase tag renders from `@tagName`.
    try testing.expectEqualStrings("prefill", rows[1].object.get("phase").?.string);

    // Zero sessions (idle server, or an old reader of the same feed) still
    // emit the key as an empty array — the contract's absence case.
    var w0: std.Io.Writer = .fixed(&buf);
    try renderJson(&m, &.{}, &w0);
    const parsed0 = try std.json.parseFromSlice(std.json.Value, testing.allocator, buf[0..w0.end], .{});
    defer parsed0.deinit();
    try testing.expectEqual(@as(usize, 0), parsed0.value.object.get("sessions").?.array.items.len);
}

test "a cached row renders the per-request fields as zero and keeps entry_id off the wire" {
    const testing = std.testing;
    var m = Metrics.init();
    var row = Session.init("qwen", .cached, 800, 800, 0, 32);
    row.entry_id = 7;
    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderJson(&m, &.{row}, &w);
    try testing.expect(std.mem.endsWith(u8, buf[0..w.end],
        \\"sessions":[{"model":"qwen","request_id":0,"phase":"cached","context_tokens":800,"context_length":0,"cached_tokens":800,"generated_tokens":0,"max_tokens":0,"elapsed_seconds":0,"state_bytes":32}]}
    ));
}

test "renderJson appends sessions after every existing field" {
    const testing = std.testing;
    var m = Metrics.init();
    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderJson(&m, &.{}, &w);
    try testing.expect(std.mem.endsWith(u8, buf[0..w.end], "}},\"sessions\":[]}"));
}

test "a cached row is listed once, as the live row that restored from it" {
    const testing = std.testing;
    var buf: [2 * MAX_SESSIONS]Session = undefined;
    var live = Session.init("qwen", .decode, 900, 800, 100, 64);
    live.entry_id = 7;
    buf[0] = live;
    var restored = Session.init("qwen", .cached, 800, 800, 0, 32);
    restored.entry_id = 7;
    var other_model = Session.init("mimo", .cached, 500, 500, 0, 16);
    other_model.entry_id = 7;
    var idle = Session.init("qwen", .cached, 300, 300, 0, 8);
    idle.entry_id = 9;
    const n = appendUnclaimedCached(&buf, 1, &.{ restored, other_model, idle });
    try testing.expectEqual(@as(usize, 3), n);
    try testing.expectEqual(Session.Phase.decode, buf[0].phase);
    try testing.expectEqualStrings("mimo", buf[1].model());
    try testing.expectEqual(@as(u64, 9), buf[2].entry_id);
}

test "Metrics.recordRequest counts a failed request and leaves histograms and token counters alone" {
    const testing = std.testing;
    var m = Metrics.init();
    m.recordRequest(.failed, 50_000_000, 50_000_000, 100_000_000, 128, 5, 0);

    try testing.expectEqual(@as(u64, 1), m.requests_failed_total.load());
    try testing.expectEqual(@as(u64, 0), m.requests_success_total.load());
    try testing.expectEqual(@as(u64, 0), m.requests_cancelled_total.load());
    try testing.expectEqual(@as(u64, 0), m.ttft_ns.count.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), m.generation_tokens_total.load());
}

test "Metrics.recordRejected moves only the rejected counter" {
    const testing = std.testing;
    var m = Metrics.init();
    m.recordRejected();
    m.recordRejected();
    try testing.expectEqual(@as(u64, 2), m.requests_rejected_total.load());
    try testing.expectEqual(@as(u64, 0), m.requests_failed_total.load());
    try testing.expectEqual(@as(u64, 0), m.prefix_cache_queries_total.load());
}

test "failed and rejected counters render under their Prometheus and JSON names" {
    const testing = std.testing;
    var m = Metrics.init();
    m.recordRequest(.failed, 0, 0, 0, 1, 0, 0);
    m.recordRejected();
    m.recordRejected();

    var buf: [64 * 1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try renderPrometheus(&m, &w);
    const out = buf[0..w.end];
    try testing.expect(std.mem.indexOf(u8, out, "sushi:request_failed_total 1\n") != null);
    try testing.expect(std.mem.indexOf(u8, out, "sushi:request_rejected_total 2\n") != null);

    var jbuf: [64 * 1024]u8 = undefined;
    var jw: std.Io.Writer = .fixed(&jbuf);
    try renderJson(&m, &.{}, &jw);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, jbuf[0..jw.end], .{});
    defer parsed.deinit();
    const counters = parsed.value.object.get("counters").?.object;
    try testing.expectEqual(@as(i64, 1), counters.get("requests_failed_total").?.integer);
    try testing.expectEqual(@as(i64, 2), counters.get("requests_rejected_total").?.integer);
}

test "a Switch is off until enabled, then publishes one initialised core" {
    const testing = std.testing;
    var sw: Switch = .{};
    try testing.expect(sw.get() == null);
    try testing.expect(sw.enable());
    const core = sw.get().?;
    try testing.expectEqual(@as(u64, 0), core.requests_rejected_total.load());
    core.recordRejected();
    try testing.expect(!sw.enable());
    try testing.expect(sw.get().? == core);
    try testing.expectEqual(@as(u64, 1), sw.get().?.requests_rejected_total.load());
}

test "racing enables initialise the core once and every reader sees it ready" {
    const testing = std.testing;
    const N = 8;
    var sw: Switch = .{};
    var go = std.atomic.Value(bool).init(false);
    var changed = std.atomic.Value(u32).init(0);
    var bad = std.atomic.Value(u32).init(0);
    const Ctx = struct {
        sw: *Switch,
        go: *std.atomic.Value(bool),
        changed: *std.atomic.Value(u32),
        bad: *std.atomic.Value(u32),
        fn run(c: *@This()) void {
            while (!c.go.load(.acquire)) {}
            if (c.sw.enable()) _ = c.changed.fetchAdd(1, .monotonic);
            const m = c.sw.get() orelse {
                _ = c.bad.fetchAdd(1, .monotonic);
                return;
            };
            if (m.requests_rejected_total.load() != 0) _ = c.bad.fetchAdd(1, .monotonic);
        }
    };
    var ctxs: [N]Ctx = undefined;
    var threads: [N]std.Thread = undefined;
    for (&ctxs, &threads) |*c, *t| {
        c.* = .{ .sw = &sw, .go = &go, .changed = &changed, .bad = &bad };
        t.* = try std.Thread.spawn(.{}, Ctx.run, .{c});
    }
    go.store(true, .release);
    for (&threads) |*t| t.join();
    try testing.expectEqual(@as(u32, 1), changed.load(.monotonic));
    try testing.expectEqual(@as(u32, 0), bad.load(.monotonic));
}

test "the inference thread adopts a published sink once and never drops the one it holds" {
    const testing = std.testing;
    var a = Metrics.init();
    var b = Metrics.init();
    try testing.expect(adoptPublished(null, null) == null);
    try testing.expect(adoptPublished(null, &a) == &a);
    try testing.expect(adoptPublished(&a, &b) == &a);
    try testing.expect(adoptPublished(&a, null) == &a);
}

test "both feeds carry the SSD prefix cache write counters, for every kind" {
    const testing = std.testing;
    write_stats.shared().process.recordWritten(.ring, 1);
    write_stats.shared().process.recordFailed(1);
    var m = Metrics.init();
    var buf: [32 * 1024]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try renderPrometheus(&m, &w);
    var jbuf: [16 * 1024]u8 = undefined;
    var jw = std.Io.Writer.fixed(&jbuf);
    try renderJson(&m, &.{}, &jw);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, jw.buffered(), .{});
    defer parsed.deinit();
    const written = parsed.value.object.get("prefix_cache_writes").?.object.get("written_bytes").?.object;
    inline for (@typeInfo(write_stats.Kind).@"enum".field_names) |name| {
        try testing.expect(std.mem.indexOf(u8, w.buffered(), "sushi:prefix_cache_write_bytes_total{kind=\"" ++ name ++ "\"} ") != null);
        try testing.expect(written.get(name) != null);
    }
    try testing.expect(std.mem.indexOf(u8, w.buffered(), "sushi:prefix_cache_write_failed_bytes_total ") != null);
}

test "Metrics isolates request counters, inference-tick live gauges, and sampler gauges on distinct cache lines" {
    const testing = std.testing;
    const cl = std.atomic.cache_line;

    try testing.expect(@alignOf(Metrics) >= cl);
    const isolated = [_]usize{
        @offsetOf(Metrics, "generation_tokens_live") / cl,
        @offsetOf(Metrics, "batched_group_size") / cl,
        @offsetOf(Metrics, "max_concurrent") / cl,
        @offsetOf(Metrics, "phases") / cl,
    };
    for (isolated, 0..) |line_a, i| {
        for (isolated[i + 1 ..]) |line_b| try testing.expect(line_a != line_b);
        inline for (.{ "prompt_tokens_total", "requests_success_total", "prefix_cache_hits_total", "gpu_utilization_pct", "memory_mb", "decode_steps_total", "decode_eff_bw_mbps", "soc_peak_mem_bw_gbps", "ssd_read_mbps" }) |tail_field| {
            try testing.expect(line_a != @offsetOf(Metrics, tail_field) / cl);
        }
    }
}

test "socPeakMemBandwidthGbps maps M1..M5 Base/Pro/Max/Ultra and returns 0 for unknown chips" {
    const testing = std.testing;
    try testing.expectEqual(@as(u32, 68), socPeakMemBandwidthGbps("Apple M1", 8));
    try testing.expectEqual(@as(u32, 200), socPeakMemBandwidthGbps("Apple M1 Pro", 16));
    try testing.expectEqual(@as(u32, 400), socPeakMemBandwidthGbps("Apple M1 Max", 32));
    try testing.expectEqual(@as(u32, 800), socPeakMemBandwidthGbps("Apple M1 Ultra", 64));

    try testing.expectEqual(@as(u32, 100), socPeakMemBandwidthGbps("Apple M2", 10));
    try testing.expectEqual(@as(u32, 200), socPeakMemBandwidthGbps("Apple M2 Pro", 19));
    try testing.expectEqual(@as(u32, 400), socPeakMemBandwidthGbps("Apple M2 Max", 38));
    try testing.expectEqual(@as(u32, 800), socPeakMemBandwidthGbps("Apple M2 Ultra", 76));

    try testing.expectEqual(@as(u32, 100), socPeakMemBandwidthGbps("Apple M3", 10));
    try testing.expectEqual(@as(u32, 150), socPeakMemBandwidthGbps("Apple M3 Pro", 18));
    try testing.expectEqual(@as(u32, 300), socPeakMemBandwidthGbps("Apple M3 Max", 30));
    try testing.expectEqual(@as(u32, 400), socPeakMemBandwidthGbps("Apple M3 Max", 40));
    try testing.expectEqual(@as(u32, 400), socPeakMemBandwidthGbps("Apple M3 Max", 0));
    try testing.expectEqual(@as(u32, 819), socPeakMemBandwidthGbps("Apple M3 Ultra", 80));

    try testing.expectEqual(@as(u32, 120), socPeakMemBandwidthGbps("Apple M4", 10));
    try testing.expectEqual(@as(u32, 273), socPeakMemBandwidthGbps("Apple M4 Pro", 20));
    try testing.expectEqual(@as(u32, 410), socPeakMemBandwidthGbps("Apple M4 Max", 32));
    try testing.expectEqual(@as(u32, 546), socPeakMemBandwidthGbps("Apple M4 Max", 40));

    try testing.expectEqual(@as(u32, 153), socPeakMemBandwidthGbps("Apple M5", 10));
    try testing.expectEqual(@as(u32, 307), socPeakMemBandwidthGbps("Apple M5 Pro", 20));
    try testing.expectEqual(@as(u32, 460), socPeakMemBandwidthGbps("Apple M5 Max", 32));
    try testing.expectEqual(@as(u32, 614), socPeakMemBandwidthGbps("Apple M5 Max", 40));

    // Unrecognized / non-Apple / unshipped SKUs must return 0 so UI omits "% of SoC peak".
    try testing.expectEqual(@as(u32, 0), socPeakMemBandwidthGbps("", 0));
    try testing.expectEqual(@as(u32, 0), socPeakMemBandwidthGbps("Intel(R) Xeon(R) CPU", 0));
    try testing.expectEqual(@as(u32, 0), socPeakMemBandwidthGbps("Intel Core M5", 0));
    try testing.expectEqual(@as(u32, 0), socPeakMemBandwidthGbps("Apple M5 Ultra", 80));
    try testing.expectEqual(@as(u32, 0), socPeakMemBandwidthGbps("Apple M9 Max", 40));
    try testing.expectEqual(@as(u32, 0), socPeakMemBandwidthGbps("Apple M4 Max Extra", 40));
}

test "estimateStepWeightBytes never multiplies dense weights under MTP or batching and scales MoE sub-linearly" {
    const testing = std.testing;
    // Dense 32B-like Q4 model (~18.5 GB resident): reading 4 verify/batch rows still reads weights ONCE.
    const dense = ModelBwSpec{
        .vocab_size = 151_936,
        .hidden_size = 5120,
        .intermediate_size = 25_600,
        .num_hidden_layers = 64,
        .attn_layers = 64,
        .num_attention_heads = 40,
        .num_key_value_heads = 8,
        .head_dim = 128,
        .quant_bits = 4,
        .quant_group_size = 64,
        .bytes_resident = 18_500_000_000,
    };
    const dense_r1 = estimateStepWeightBytes(dense, 1);
    const dense_r4 = estimateStepWeightBytes(dense, 4);
    try testing.expectEqual(dense_r1, dense_r4);
    try testing.expect(dense_r1 > 17_000_000_000 and dense_r1 <= dense.bytes_resident);
    // A 40 ms MTP draft=4 step emitting 4 tokens (= 100 tok/s) must read ~450 GB/s (< 614 GB/s M5 Max), NEVER 4x (~1800 GB/s).
    const mtp_step_mbps = effectiveBwMbps(dense_r4, 40_000_000);
    try testing.expect(mtp_step_mbps > 400_000 and mtp_step_mbps < 500_000);

    // MoE 35B-A3B-like Q4 model (256 experts, top-8): 1-row step reads far less than resident total;
    // 4-row step reads strictly more than 1-row (distinct expert union) and strictly less than 4x routed.
    const moe = ModelBwSpec{
        .vocab_size = 151_936,
        .hidden_size = 2048,
        .intermediate_size = 6144,
        .num_hidden_layers = 40,
        .attn_layers = 10,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_layers = 40,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .quant_bits = 4,
        .quant_group_size = 64,
        .bytes_resident = 20_000_000_000,
    };
    const moe_r1 = estimateStepWeightBytes(moe, 1);
    const moe_r4 = estimateStepWeightBytes(moe, 4);
    try testing.expect(moe_r1 > 1_000_000_000 and moe_r1 < 4_000_000_000);
    try testing.expect(moe_r4 > moe_r1 and moe_r4 < 4 * moe_r1);
    try testing.expect(moe_r4 <= moe.bytes_resident);

    // Coupon-collector distinct expert count checks.
    try testing.expectApproxEqAbs(@as(f64, 8.0), expectedDistinctExperts(256, 8, 1), 1e-9);
    const d4 = expectedDistinctExperts(256, 8, 4);
    try testing.expect(d4 > 30.0 and d4 < 31.5);
    try testing.expectEqual(@as(f64, 0.0), expectedDistinctExperts(0, 8, 1));

    // Streamed MoE uses bytes_on_disk rather than clamping to partial RAM cache.
    var streamed = moe;
    streamed.expert_streaming = true;
    streamed.bytes_resident = 3_000_000_000;
    streamed.bytes_on_disk = 20_000_000_000;
    try testing.expectEqual(moe_r1, estimateStepWeightBytes(streamed, 1));
    try testing.expectEqual(moe_r4, estimateStepWeightBytes(streamed, 4));

    // Mixed-rate EXL3/STQ streamed MoE (e.g. 6 bpw trunk + 2.25 bpw STQ routed experts, calibrated to bytes_on_disk).
    var stq_moe = streamed;
    stq_moe.quant_bits = 0;
    stq_moe.trunk_bits_x16 = 6 * 16;
    stq_moe.expert_bits_x16 = 36; // 2.25 bpw
    stq_moe.bytes_on_disk = 11_000_000_000;
    const stq_r1 = estimateStepWeightBytes(stq_moe, 1);
    const stq_r4 = estimateStepWeightBytes(stq_moe, 4);
    try testing.expect(stq_r1 > 1_000_000_000 and stq_r1 < 3_500_000_000);
    try testing.expect(stq_r4 > stq_r1 and stq_r4 < 4 * stq_r1);
}

test "effectiveBwMbps and recordDecodeStep export cleanly to Prometheus and JSON" {
    const testing = std.testing;
    try testing.expectEqual(@as(u64, 0), effectiveBwMbps(0, 1000));
    try testing.expectEqual(@as(u64, 0), effectiveBwMbps(1000, 0));
    try testing.expectEqual(@as(u64, 452_500), effectiveBwMbps(18_100_000_000, 40_000_000));
    try testing.expectEqual(@as(u64, 4_800), effectiveBwMbps(9_600_000_000, 2_000_000_000));

    var m = Metrics.init();
    m.recordDecodeStep(0, 0, 1_000_000); // no-op on zero bytes
    m.recordDecodeStep(1_000, 0, 0); // no-op on zero duration
    try testing.expectEqual(@as(u64, 0), m.decode_steps_total.load());

    m.recordDecodeStep(18_000_000_000, 100_000_000, 40_000_000);
    m.decode_eff_bw_mbps.set(452_500);
    m.soc_peak_mem_bw_gbps.set(614);
    m.ssd_read_mbps.set(4_800);

    try testing.expectEqual(@as(u64, 1), m.decode_steps_total.load());
    try testing.expectEqual(@as(u64, 18_100_000_000), m.decode_step_bytes_total.load());
    try testing.expectEqual(@as(u64, 40_000_000), m.decode_step_ns_total.load());

    var pbuf: [64 * 1024]u8 = undefined;
    var pw: std.Io.Writer = .fixed(&pbuf);
    try renderPrometheus(&m, &pw);
    const prom = pw.buffered();
    for ([_][]const u8{
        "sushi:decode_steps_total 1\n",
        "sushi:decode_step_bytes_total 18100000000\n",
        "sushi:decode_step_ns_total 40000000\n",
        "sushi:decode_eff_bw_mbps 452500\n",
        "sushi:soc_peak_mem_bw_gbps 614\n",
        "sushi:ssd_read_mbps 4800\n",
    }) |want| {
        try testing.expect(std.mem.indexOf(u8, prom, want) != null);
    }

    var jbuf: [64 * 1024]u8 = undefined;
    var jw: std.Io.Writer = .fixed(&jbuf);
    try renderJson(&m, &.{}, &jw);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, jw.buffered(), .{});
    defer parsed.deinit();
    const counters = parsed.value.object.get("counters").?.object;
    try testing.expectEqual(@as(i64, 1), counters.get("decode_steps_total").?.integer);
    try testing.expectEqual(@as(i64, 18_100_000_000), counters.get("decode_step_bytes_total").?.integer);
    try testing.expectEqual(@as(i64, 40_000_000), counters.get("decode_step_ns_total").?.integer);
    const gauges = parsed.value.object.get("gauges").?.object;
    try testing.expectEqual(@as(i64, 452_500), gauges.get("decode_eff_bw_mbps").?.integer);
    try testing.expectEqual(@as(i64, 614), gauges.get("soc_peak_mem_bw_gbps").?.integer);
    try testing.expectEqual(@as(i64, 4_800), gauges.get("ssd_read_mbps").?.integer);
}

test "SsdRateTracker seeds first sample and suppresses 93 GB load-time and reload spikes" {
    const testing = std.testing;
    var tr: SsdRateTracker = .{};

    // First sample already carries 93 GB of load-time resident expert reads: seeds baseline, emits 0.
    try testing.expectEqual(@as(u64, 0), tr.sample(93_000_000_000, 1, 0, 0, 1_000, false));
    // Runtime forward reads +9.6 GB over 2 s -> exact 4,800 MB/s (4.8 GB/s SSD).
    try testing.expectEqual(@as(u64, 4_800), tr.sample(102_600_000_000, 1, 12, 1, 3_000, false));
    // Idle tick with no new reads -> 0 MB/s.
    try testing.expectEqual(@as(u64, 0), tr.sample(102_600_000_000, 1, 12, 0, 5_000, false));
    // Model unload (engines 1 -> 0) and hot-reload (engines 0 -> 1 with +93 GB load reads): never spikes.
    try testing.expectEqual(@as(u64, 0), tr.sample(102_600_000_000, 0, 12, 0, 7_000, false));
    try testing.expectEqual(@as(u64, 0), tr.sample(195_600_000_000, 1, 12, 0, 9_000, false));
    // Subsequent runtime forward after reload measures cleanly again (+4.0 GB over 2 s -> 2,000 MB/s).
    try testing.expectEqual(@as(u64, 2_000), tr.sample(199_600_000_000, 1, 20, 1, 11_000, false));
    // Counter underflow / process restart re-seeds cleanly with 0.
    try testing.expectEqual(@as(u64, 0), tr.sample(500_000_000, 1, 1, 1, 13_000, false));
    // Idle load-time reads with unchanged forwards and 0 running requests do not spike.
    try testing.expectEqual(@as(u64, 0), tr.sample(93_500_000_000, 1, 1, 0, 15_000, false));
    // Sampler clock-baseline reset suppresses stale multi-minute average.
    try testing.expectEqual(@as(u64, 0), tr.sample(97_500_000_000, 1, 5, 1, 60_000, true));
}
