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
const sched_policy = @import("sched_policy.zig");
const write_stats = @import("disk_write_stats.zig");
const request_log = @import("request_log.zig");
const spec_stats = @import("spec_stats.zig");
const expert_stats = @import("expert_stats.zig");
const cache_stats = @import("cache_stats.zig");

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

    // Gauges (sampled by the background sampler thread; single writer)
    gpu_utilization_pct: Gauge, // 0–100
    gpu_clock_mhz: Gauge, // active-weighted since the last sample; 0 when idle or unreadable
    gpu_clock_max_mhz: Gauge, // top P-state, 0 when the clock is unreadable
    memory_mb: Gauge, // megabytes (phys_footprint)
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
    // GPU allocator split (`gpu_mem`: MLX's plus the engine's). `memory_mb` above is the whole process footprint;
    // these two say where it went. `mlx_active_bytes` is memory in USE,
    // `mlx_cache_bytes` is the reclaimable buffer pool — memory the process
    // HOLDS but is not using, which MLX only returns to the OS on a
    // `mlx_clear_cache()` or when its own (enormous) GC limit trips.
    // `memory_mb - active` staying flat while `cache` climbs is the #110
    // signature; without these two the gap has no name on any surface.
    mlx_active_bytes: Gauge,
    mlx_cache_bytes: Gauge,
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
            .phases = std.atomic.Value(u64).init(0),
            .gpu_utilization_pct = Gauge.init(),
            .gpu_clock_mhz = Gauge.init(),
            .gpu_clock_max_mhz = Gauge.init(),
            .memory_mb = Gauge.init(),
            .generation_tokens_live = Gauge.init(),
            .prefill_tokens_live = Gauge.init(),
            .prefill_tokens_expected = Gauge.init(),
            .mlx_active_bytes = Gauge.init(),
            .mlx_cache_bytes = Gauge.init(),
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
    try writeGauge(w, "sushi:mlx_active_bytes", "Bytes MLX's allocator and the engine's pool currently have in use", m.mlx_active_bytes.load());
    try writeGauge(w, "sushi:mlx_cache_bytes", "Bytes parked in MLX's reclaimable buffer pool and the engine's free pool buffers (held by the process, not in use)", m.mlx_cache_bytes.load());
    try writeGauge(w, "sushi:ngram_warm_bytes", "Bytes of the qwen4 n-gram table read so far by the background page-cache warm (0 when off or done with no table resident)", m.ngram_warm_bytes.load());
    try writeGauge(w, "sushi:batched_group_size", "Slots in the last batched decode group (0 when the last tick batched nothing)", m.batched_group_size.load());
    try writeGauge(w, "sushi:max_concurrent", "Requests the scheduler admits at once (the widest a decode batch may reach)", m.max_concurrent.load());
    try w.print("# HELP sushi:decode_serial_total Slot-ticks that decoded serial beside other live slots, by reason\n# TYPE sushi:decode_serial_total counter\n", .{});
    for (SERIAL_REASONS, 0..) |name, i| {
        if (name.len == 0) continue;
        try w.print("sushi:decode_serial_total{{reason=\"{s}\"}} {d}\n", .{ name, m.decode_serial_total[i].load() });
    }
    try w.print("\n", .{});
    try write_stats.writePrometheus(write_stats.process.snapshot(), w);
    try cache_stats.writePrometheus(cache_stats.process.snapshot(), w);
    try spec_stats.writePrometheus(spec_stats.process.snapshot(), w);
    try expert_stats.writePrometheus(expert_stats.process.snapshot(), w);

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

pub var process: Switch = .{};

pub fn current() ?*Metrics {
    return process.get();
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
            "\"prefix_cache_hits_total\":{d}" ++
            "}},\"gauges\":{{" ++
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
            "\"mlx_active_bytes\":{d}," ++
            "\"mlx_cache_bytes\":{d}," ++
            "\"ngram_warm_bytes\":{d}," ++
            "\"batched_group_size\":{d}," ++
            "\"max_concurrent\":{d}" ++
            "}},\"decode_serial\":{{",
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
            m.mlx_active_bytes.load(),
            m.mlx_cache_bytes.load(),
            m.ngram_warm_bytes.load(),
            m.batched_group_size.load(),
            m.max_concurrent.load(),
        },
    );
    var first = true;
    for (SERIAL_REASONS, 0..) |name, i| {
        if (name.len == 0) continue;
        try w.print("{s}\"{s}\":{d}", .{ if (first) "" else ",", name, m.decode_serial_total[i].load() });
        first = false;
    }
    try w.print("}},", .{});
    try write_stats.writeJson(write_stats.process.snapshot(), w);
    try w.writeAll(",");
    try cache_stats.writeJson(cache_stats.process.snapshot(), w);
    try w.writeAll(",");
    try spec_stats.writeJson(spec_stats.process.snapshot(), w);
    try w.writeAll(",");
    try expert_stats.writeJson(expert_stats.process.snapshot(), w);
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
    spec_stats.process.record(.mtp, .{ .rounds = 3, .drafted = 9, .accepted = 6 }, &.{});
    cache_stats.process.recordHit(.ssd);
    cache_stats.process.recordEviction(.hot, 64);
    cache_stats.process.setHotBytes(4096);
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
    expert_stats.process.recordForward(.{ .wall_ns = 1, .routes = 8, .hits = 6, .fill_bytes = 2, .fill_ns = 1, .ssd_read_bytes = 3 });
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
    m.decode_serial_total[@intFromEnum(sched_policy.BatchVerdict.spec_active)].add(3);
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
    write_stats.process.recordWritten(.ring, 1);
    write_stats.process.recordFailed(1);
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
        inline for (.{ "prompt_tokens_total", "requests_success_total", "prefix_cache_hits_total", "gpu_utilization_pct", "memory_mb" }) |tail_field| {
            try testing.expect(line_a != @offsetOf(Metrics, tail_field) / cl);
        }
    }
}
