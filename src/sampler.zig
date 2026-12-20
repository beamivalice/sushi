const std = @import("std");
const sched_policy = @import("sched_policy.zig");
const mlx = @import("mlx.zig");
const trunk = @import("trunk.zig");
const tokenizer_mod = @import("text/tokenizer.zig");
const script_ban = @import("text/script_ban.zig");
const log = @import("log.zig");
const mtp_mod = @import("mtp.zig");
const seen_penalty = @import("seen_penalty.zig");
const random = @import("tensor/random.zig");
const sampler_draw = @import("sampler_draw.zig");
const Trunk = trunk.Trunk;
const Tokenizer = tokenizer_mod.Tokenizer;
const dflash_mod = @import("dflash.zig");
const decode_constraints = @import("text/decode_constraints.zig");
const spec_types = @import("spec_types.zig");
pub const CallForce = decode_constraints.CallForce;
pub const Constraint = decode_constraints.Constraint;
const ThinkBound = decode_constraints.ThinkBound;
pub const verifyArgmax = spec_types.verifyArgmax;

pub const effectiveMinP = sampler_draw.effectiveMinP;

pub fn isGreedyTemperature(temperature: f32) bool {
    return !std.math.isFinite(temperature) or !(temperature >= 0.01);
}

/// Sampling parameters for token generation.
pub const SamplingParams = struct {
    temperature: f32 = 1.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0, // 0 = disabled
    /// Keeps an id whose probability after temperature, top-k and top-p is at least this share of the top one's; 0 = off.
    min_p: f32 = 0,
    repeat_penalty: f32 = 1.0,
    presence_penalty: f32 = 0.0, // 0.0 = disabled
    /// OpenAI's: subtracted once per earlier occurrence of a token (0.0 = disabled).
    frequency_penalty: f32 = 0.0,
    seed: ?u64 = null,
    /// Draw index under `seed`: every sample takes a fresh key. It is the generated position the draw predicts.
    draw: u64 = 0,
    /// The root of the engine's draw keys (`random.drawKey(root, draw)`): the seed, else one number from the OS taken
    /// once per request. Set by the generator on a load whose decode runs on the engine; MLX's draws never read it.
    draw_root: ?u64 = null,
    /// When non-null, generation is constrained to outputs that satisfy the
    /// grammar at byte level. Forces a synchronous sampling path (no lazy
    /// pipeline) since grammar advancement requires the realized token id.
    constraint: ?*Constraint = null,
    /// In-stream thinking budget (`ThinkBound`), owned by the request handler
    /// like `constraint`; null = no bound.
    think_bound: ?*ThinkBound = null,
    /// Forced tool call (`CallForce`), owned by the request handler like
    /// `think_bound`; null = the model chooses whether to call.
    call_force: ?*CallForce = null,
    /// Reserved-token suppression mask: `[vocab]` bool, true = the sampler
    /// must never draw this id (reserved specials like `<|fim_hole|>`, which
    /// a degenerate distribution can rank top-5 at a collapsed position — a
    /// reserved marker in chat output is always a bug). Model-lifetime,
    /// OWNED by the Trunk (`suppress_mask`), non-owning here; wired by
    /// `Generator.initWithOptions` so every sampling path inherits it.
    /// Applied by both samplers and both stochastic-verify filters, fully
    /// lazy (`mlx_where` + -inf, no host sync). Null = no suppression (kill switch, no-template
    /// models, every non-suppressing arch).
    suppress_mask: ?mlx.mlx_array = null,
};

/// Whether a request consumes only each position's argmax: greedy (or top-1), no logit-moving
/// penalty, no grammar or forced call choosing among ids. Only then may a
/// forward serve pruned or shortlisted logits.
pub fn argmaxOnlyRequest(sampling: SamplingParams) bool {
    return (isGreedyTemperature(sampling.temperature) or sampling.top_k == 1) and
        !penaltyActive(sampling) and
        sampling.constraint == null and
        sampling.call_force == null;
}

/// Build the `[vocab]` bool suppression mask (true = never sample) on the
/// host, once per model load. Caller owns the returned array.
///
/// Two disjoint sources of "never sample this row":
///   - `ids`: the reserved specials (`tokenizer.reservedOutputIds`).
///   - `[defined_vocab, vocab)`: the checkpoint's PADDING rows. A config's
///     `vocab_size` is a padded matrix dimension, not a vocabulary — the
///     tokenizer's highest defined id + 1 is. The rows in between decode to
///     nothing, so a sample from one emits nothing while consuming a step and
///     poisoning the KV; they were the one class of unsampleable row this
///     mask never covered.
/// `defined_vocab == 0` or `>= vocab` means "no padding known" and adds
/// nothing — a mask that suppressed the whole vocab is `-inf` everywhere,
/// which argmaxes to id 0 (the all-false-mask class, from the other side).
pub fn buildSuppressMask(ids: []const u32, defined_vocab: usize, vocab: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    return (try buildSuppressMaskWith(ids, &.{}, defined_vocab, vocab, s)).mask;
}

pub const FillSuppressResult = struct {
    extra_applied: usize = 0,
    rolled_back: bool = false,
};

pub fn buildSuppressMaskWith(
    ids: []const u32,
    extra_ids: []const u32,
    defined_vocab: usize,
    vocab: usize,
    s: mlx.mlx_stream,
) !struct { mask: mlx.mlx_array, extra_applied: usize, rolled_back: bool } {
    const host = mlx.engine.enter(s);
    defer host.end();
    const alloc = std.heap.page_allocator;
    const buf = try alloc.alloc(bool, vocab);
    defer alloc.free(buf);
    const fill = fillSuppressMaskWith(buf, ids, extra_ids, defined_vocab);
    const shape = [_]c_int{@intCast(vocab)};
    return .{
        .mask = try mlx.newData(buf.ptr, &shape, .bool_),
        .extra_applied = fill.extra_applied,
        .rolled_back = fill.rolled_back,
    };
}

/// The host half of `buildSuppressMask`, pure so the row set is testable
/// without a GPU. `buf.len` is the mask's vocab.
pub fn fillSuppressMask(buf: []bool, ids: []const u32, defined_vocab: usize) void {
    @memset(buf, false);
    for (ids) |id| {
        if (id < buf.len) buf[id] = true;
    }
    if (defined_vocab > 0 and defined_vocab < buf.len) {
        @memset(buf[defined_vocab..], true);
    }
}

/// Like `fillSuppressMask`, also masking `extra_ids` (e.g. `--ban-script`). Returns how many
/// newly masked rows were added and whether `extra_ids` was rolled back to avoid masking every row.
pub fn fillSuppressMaskWith(buf: []bool, ids: []const u32, extra_ids: []const u32, defined_vocab: usize) FillSuppressResult {
    fillSuppressMask(buf, ids, defined_vocab);
    if (extra_ids.len == 0 or buf.len == 0) return .{};
    var added: usize = 0;
    for (extra_ids) |id| {
        if (id < buf.len and !buf[id]) {
            buf[id] = true;
            added += 1;
        }
    }
    if (added == 0) return .{};
    for (buf) |b| if (!b) return .{ .extra_applied = added };
    fillSuppressMask(buf, ids, defined_vocab);
    return .{ .extra_applied = 0, .rolled_back = true };
}

/// Install the reserved-token suppression mask on a freshly-built Trunk (both
/// the serve load path and the CLI run path call this), after
/// `Tokenizer.bindTemplate` derived the id set: `special: true` added tokens
/// minus EOS/stop ids minus the markers the template may print. Never fails a
/// load — a mask build error logs and leaves the mask null (suppression off),
/// and engagement is one-shot-logged so a silent no-op is visible.
pub fn installSuppressMask(xfm: *Trunk, tok: *const Tokenizer) void {
    installSuppressMaskWith(xfm, tok, &.{}, .off, "default");
}

/// Like `installSuppressMask`, optionally merging output script-banned IDs (`ban_script`,
/// exempting added/special tokens and `exempt_ids` such as EOS).
pub fn installSuppressMaskWith(
    xfm: *Trunk,
    tok: *const Tokenizer,
    exempt_ids: []const u32,
    ban_script: script_ban.Script,
    ban_source: []const u8,
) void {
    if (xfm.suppress_mask) |old| {
        _ = mlx.mlx_array_free(old);
        xfm.suppress_mask = null;
    }
    const ids = tok.reserved_ids;
    const logits_dim: usize = xfm.config.vocab_size;
    // Padding rows past the tokenizer's last defined id.
    const defined_vocab: usize = tok.definedVocabSize();
    const pad_rows: usize = if (defined_vocab > 0 and defined_vocab < logits_dim)
        logits_dim - defined_vocab
    else
        0;
    var script_ids: []u32 = &.{};
    defer if (script_ids.len > 0) std.heap.page_allocator.free(script_ids);
    if (ban_script.active()) {
        script_ids = script_ban.collectIds(std.heap.page_allocator, tok, ban_script, exempt_ids) catch |err| blk: {
            log.warn("[suppress] ban-script={s} scan failed ({s}); script suppression off\n", .{ ban_script.wireName(), @errorName(err) });
            break :blk &.{};
        };
    }
    if (ids.len == 0 and pad_rows == 0 and script_ids.len == 0) {
        if (ban_script.active()) {
            log.info("[suppress] ban-script={s} ({s}): 0 of {d} vocab ids masked\n", .{ ban_script.wireName(), ban_source, defined_vocab });
        }
        return;
    }
    const built = buildSuppressMaskWith(ids, script_ids, defined_vocab, logits_dim, xfm.outStream()) catch |err| {
        log.warn("[suppress] mask build failed ({s}); reserved-token suppression off\n", .{@errorName(err)});
        return;
    };
    if (ids.len == 0 and pad_rows == 0 and built.extra_applied == 0) {
        _ = mlx.mlx_array_free(built.mask);
        if (built.rolled_back) {
            log.warn("[suppress] ban-script={s} ({s}) skipped: would mask entire vocab\n", .{ ban_script.wireName(), ban_source });
        } else if (ban_script.active()) {
            log.info("[suppress] ban-script={s} ({s}): 0 of {d} vocab ids masked\n", .{ ban_script.wireName(), ban_source, defined_vocab });
        }
        return;
    }
    xfm.suppress_mask = built.mask;
    if (ids.len > 0 or pad_rows > 0) {
        var line_buf: [320]u8 = undefined;
        log.info("{s}\n", .{suppressLine(&line_buf, ids, tok.flagged_specials, pad_rows, defined_vocab, logits_dim)});
    }
    if (ban_script.active()) {
        if (built.rolled_back) {
            log.warn("[suppress] ban-script={s} ({s}) skipped: would mask entire vocab\n", .{ ban_script.wireName(), ban_source });
        } else {
            log.info("[suppress] ban-script={s} ({s}): {d} of {d} vocab ids masked\n", .{ ban_script.wireName(), ban_source, built.extra_applied, defined_vocab });
        }
    }
}

/// The load's `[suppress]` line. The masked ids are the reserved flagged specials and the ids only the template or a
/// media path writes, which no flag marks: each is counted as what it is.
pub fn suppressLine(buf: []u8, masked: []const u32, flagged: []const tokenizer_mod.FlaggedSpecial, pad_rows: usize, defined_vocab: usize, logits_dim: usize) []const u8 {
    var of_flagged: usize = 0;
    for (masked) |id| {
        for (flagged) |f| if (f.id == id) {
            of_flagged += 1;
            break;
        };
    }
    return std.fmt.bufPrint(buf, "[suppress] {d} ids masked from sampling: {d} of {d} flagged specials (template + eos exempt), {d} the template frames with or a media path places; {d} padding rows past id {d} of {d}", .{
        masked.len, of_flagged, flagged.len, masked.len - of_flagged, pad_rows, defined_vocab, logits_dim,
    }) catch buf[0..0];
}

/// Scalar `v` in `like`'s dtype, so masking or sanitizing bf16/f16 logits never silently widens them to f32.
fn scalarLike(v: f32, like: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const raw = try mlx.newFloat(v);
    const dt = mlx.mlx_array_dtype(like);
    if (dt == .float32) return raw;
    defer _ = mlx.mlx_array_free(raw);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, raw, dt, s));
    return out;
}

/// Largest finite value representable in `dt`, so clamping `+inf` never overflows back to `+inf`
/// when cast to `.float16` or `.bfloat16`.
fn dtypeMaxFinite(dt: mlx.mlx_dtype) f32 {
    return switch (dt) {
        .float16 => @as(f32, std.math.floatMax(f16)),
        .bfloat16 => @bitCast(@as(u32, 0x7F7F_0000)),
        else => std.math.floatMax(f32),
    };
}

/// Replace `NaN` logits with `-inf` in their own dtype so argmax/ranking never lets `NaN`
/// win over finite logits.
pub fn sanitizeNaN(res: *mlx.mlx_array, logits: mlx.mlx_array, s: mlx.mlx_stream) !void {
    const neg_inf = try scalarLike(-std.math.inf(f32), logits, s);
    defer _ = mlx.mlx_array_free(neg_inf);
    var not_nan = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(not_nan);
    try mlx.check(mlx.mlx_equal(&not_nan, logits, logits, s));
    try mlx.check(mlx.mlx_where(res, not_nan, logits, neg_inf, s));
}

/// Sanitize logits in their own dtype: `NaN -> -inf` and `+inf -> max_finite(dtype)`
/// (matching `sampler_draw`'s `sushi_draw_val` / `spec/commit`), so softmax, nucleus, min-p,
/// and MLX categorical never emit `NaN` or draw corrupt ids.
pub fn sanitizeLogits(res: *mlx.mlx_array, logits: mlx.mlx_array, s: mlx.mlx_stream) !void {
    var clean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(clean);
    try sanitizeNaN(&clean, logits, s);
    const max_val = try scalarLike(dtypeMaxFinite(mlx.mlx_array_dtype(logits)), logits, s);
    defer _ = mlx.mlx_array_free(max_val);
    try mlx.check(mlx.mlx_minimum(res, clean, max_val, s));
}

fn argmaxAxis(res: *mlx.mlx_array, logits: mlx.mlx_array, axis: c_int, s: mlx.mlx_stream) !void {
    var clean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(clean);
    try sanitizeNaN(&clean, logits, s);
    try mlx.check(mlx.mlx_argmax_axis(res, clean, axis, false, s));
}

/// `out = where(mask, -inf, logits)` — the masked lanes get EXACTLY -inf in `logits`'s own dtype
/// (never an additive -inf, whose 0×-inf/NaN edge the parity rules exist for, and never widening
/// bf16/f16 logits to f32). `[V]` broadcasts over both `[1, V]` and `[1, 1, V]` logits.
pub fn applySuppressMask(out: *mlx.mlx_array, logits: mlx.mlx_array, mask: mlx.mlx_array, s: mlx.mlx_stream) !void {
    const neg_inf = try scalarLike(-std.math.inf(f32), logits, s);
    defer _ = mlx.mlx_array_free(neg_inf);
    try mlx.check(mlx.mlx_where(out, mask, neg_inf, logits, s));
}

/// Only the synchronous serial sampler (`sampleToken`) applies these penalties. A repeat
/// penalty of 0 or below is off: it would divide by zero or flip signs.
pub fn penaltyActive(sampling: SamplingParams) bool {
    return penaltiesOf(sampling).active();
}

pub fn penaltiesOf(sampling: SamplingParams) seen_penalty.Penalties {
    return .{ .repeat = sampling.repeat_penalty, .presence = sampling.presence_penalty, .frequency = sampling.frequency_penalty };
}

/// Sample a token lazily from logits — returns a lazy MLX array (no eval).
/// Handles temperature scaling, top-k, and top-p, but defers materialization.
/// The returned array has shape [1] with the sampled token ID.
/// Caller must free the returned array.
/// Compute the probability distribution over the vocabulary at the LAST
/// position of `logits_3d` (shape `[B, S, V]`), with the SAME temperature +
/// top-k + top-p masking the sampler would apply. Both `target_p` and `draft_q`
/// in the stochastic-verify accept test must be computed via this function so
/// the ratio `p[draft] / q[draft]` is well-defined over the kept support.
/// Caller owns the returned array; shape `[B, V]`.
/// Batched sibling of `probsAtLastPos`: temperature → top-k → top-p →
/// softmax over EVERY position of `[1, L, V]` logits in one set of
/// row-parallel kernels. A per-position loop pays L separate ~vocab-sized
/// sort/topk kernel launches per spec-decode round; batched it's one each.
/// All filter helpers operate on the last axis, so leading dims pass through.
pub fn probsAllPositions(logits_3d: mlx.mlx_array, sampling: SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    var current = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(current);
    try mlx.check(mlx.mlx_array_set(&current, logits_3d));

    // Reserved-token suppression (batched MTP stochastic verify) — same
    // rationale as `probsAtLastPos`.
    if (sampling.suppress_mask) |m| {
        var masked = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(masked);
        try applySuppressMask(&masked, current, m, s);
        _ = mlx.mlx_array_free(current);
        current = masked;
    }

    const owned = current;
    current = .{ .ctx = null };
    return filteredProbsRows(owned, sampling, s);
}

/// The target densities of a whole GROUP of verify rows in one filtered block:
/// the rows' `[1, Σ(1+m_i), V]` logits filtered as one. The filter is row-wise
/// on the last axis, so a row's slice of this block is byte-for-byte the
/// `probsAllPositions` of that row alone.
pub fn groupProbsBlock(block_logits: mlx.mlx_array, sampling: SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    return probsAllPositions(block_logits, sampling, s);
}

/// One row's `[1, 1+m, V]` densities as a VIEW into the group's block.
pub fn groupProbsRow(block_probs: mlx.mlx_array, offset: c_int, len: u32, s: mlx.mlx_stream) !mlx.mlx_array {
    const shape = mlx.getShape(block_probs);
    const start = [_]c_int{ 0, offset, 0 };
    const stop = [_]c_int{ shape[0], offset + @as(c_int, @intCast(len)), shape[2] };
    const strides = [_]c_int{ 1, 1, 1 };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, block_probs, &start, 3, &stop, 3, &strides, 3, s));
    return out;
}

pub fn probsAtLastPos(logits_3d: mlx.mlx_array, sampling: SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    const shape = mlx.getShape(logits_3d);
    const seq_len = shape[1];
    var current = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(current);
    if (seq_len == 1) {
        const sq_shape = [_]c_int{ shape[0], shape[2] };
        try mlx.check(mlx.mlx_reshape(&current, logits_3d, &sq_shape, 2, s));
    } else {
        const start = [_]c_int{ 0, seq_len - 1, 0 };
        const stop = [_]c_int{ shape[0], seq_len, shape[2] };
        const strides = [_]c_int{ 1, 1, 1 };
        var sliced = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sliced);
        try mlx.check(mlx.mlx_slice(&sliced, logits_3d, &start, 3, &stop, 3, &strides, 3, s));
        const sq_shape = [_]c_int{ shape[0], shape[2] };
        try mlx.check(mlx.mlx_reshape(&current, sliced, &sq_shape, 2, s));
    }

    // Reserved-token suppression: the filtered probs feed spec-verify
    // acceptance AND the residual corrections, so a suppressed draft's
    // acceptance probability is exactly 0 and the residual can't re-draw it.
    if (sampling.suppress_mask) |m| {
        var masked = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(masked);
        try applySuppressMask(&masked, current, m, s);
        _ = mlx.mlx_array_free(current);
        current = masked;
    }

    const owned = current;
    current = .{ .ctx = null };
    return filteredProbsRows(owned, sampling, s);
}

/// Temperature → top-k → top-p → min-p → softmax over the LAST axis of an owned
/// `[.., V]` array (consumed). The ONE place a proposal or target density is
/// built: a draft sampled from a distribution that is not byte-for-byte the
/// `q` handed to `specAcceptProb` breaks exactness silently, so both sides
/// come through here. Row-independent, so it serves a single `[1, V]` row and
/// a whole `[m, V]` block identically.
fn filteredProbsRows(owned_rows: mlx.mlx_array, sampling: SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    var current = owned_rows;
    errdefer _ = mlx.mlx_array_free(current);
    // Greedy / non-positive / non-finite (`NaN`, `±inf`) temperature (`proof/sampler-stop/SamplerFilters.lean:zero_draw`):
    // bypass division so direct calls never request `0/0`, `1/0`, or `-inf / +inf = NaN`, and
    // emit the exact rank-0 greedy one-hot distribution.
    if (isGreedyTemperature(sampling.temperature)) {
        {
            var clean = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(clean);
            try sanitizeLogits(&clean, current, s);
            _ = mlx.mlx_array_free(current);
            current = clean;
        }
        var top1 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(top1);
        try applyTopK(&top1, current, 1, s);
        _ = mlx.mlx_array_free(current);
        current = top1;
    } else {
        // Apply temperature → sanitize → top-k → top-p → min-p (same order as `sampleTokenLazy`).
        if (sampling.temperature != 1.0) {
            const t = try mlx.newFloat(sampling.temperature);
            defer _ = mlx.mlx_array_free(t);
            var scaled = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(scaled);
            try mlx.check(mlx.mlx_divide(&scaled, current, t, s));
            _ = mlx.mlx_array_free(current);
            current = scaled;
        }
        {
            var clean = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(clean);
            try sanitizeLogits(&clean, current, s);
            _ = mlx.mlx_array_free(current);
            current = clean;
        }
        if (filters(sampling)) {
            var masked = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(masked);
            try filterRows(&masked, current, sampling, s);
            _ = mlx.mlx_array_free(current);
            current = masked;
        }
    }

    // Softmax: tokens at -inf become 0, kept tokens renormalize to sum=1.
    var probs = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(probs);
    try mlx.check(mlx.mlx_softmax_axis(&probs, current, -1, true, s));
    _ = mlx.mlx_array_free(current);
    current = .{ .ctx = null };
    return probs;
}

/// Read `probs[0, token_id]` as f32. Forces realization with a single eval.
pub fn probAt(probs: mlx.mlx_array, token_id: u32, s: mlx.mlx_stream) !f32 {
    const idx_val: i32 = @intCast(token_id);
    const idx_shape = [_]c_int{1};
    const idx_arr = try mlx.newData(&idx_val, &idx_shape, .int32);
    defer _ = mlx.mlx_array_free(idx_arr);

    var taken = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(taken);
    try mlx.check(mlx.mlx_take_axis(&taken, probs, idx_arr, -1, s));

    // Cast to f32 so item_float32 is exact regardless of source dtype (bf16 etc.).
    var as_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(as_f32);
    try mlx.check(mlx.mlx_astype(&as_f32, taken, .float32, s));
    try mlx.check(mlx.mlx_array_eval(as_f32));
    var v: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&v, as_f32));
    return v;
}

/// Sample one token from probability distribution `probs` (shape `[1, V]`) under the draw `sampling` names
/// (`drawRowsLogProbs`: the request's key on the engine). Returns a u32 token id (caller can append directly).
pub fn sampleFromProbs(probs: mlx.mlx_array, sampling: SamplingParams, s: mlx.mlx_stream) !u32 {
    const sampled = try sampleFromProbsLazy(probs, sampling, s);
    defer _ = mlx.mlx_array_free(sampled);
    try mlx.check(mlx.mlx_array_eval(sampled));
    var v: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&v, sampled));
    return @intCast(v);
}

/// Build a one-hot float32 row vector of shape `[1, vocab]` with 1.0 at
/// `index` and 0.0 elsewhere. Used by the DFlash stochastic-verify reject path,
/// which models the draft (an n-gram lookup, not a probabilistic model) as a
/// degenerate one-hot distribution. Caller owns the returned array.
pub fn pldOneHotRow(index: u32, vocab: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var indices = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(indices);
    try mlx.check(mlx.mlx_arange(&indices, 0, @as(f64, @floatFromInt(vocab)), 1, .int32, s));

    const target_val: i32 = @intCast(index);
    const tgt_shape = [_]c_int{1};
    const target_idx = try mlx.newData(&target_val, &tgt_shape, .int32);
    defer _ = mlx.mlx_array_free(target_idx);

    var mask_bool = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask_bool);
    try mlx.check(mlx.mlx_equal(&mask_bool, indices, target_idx, s));

    var mask_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask_f32);
    try mlx.check(mlx.mlx_astype(&mask_f32, mask_bool, .float32, s));

    const out_shape = [_]c_int{ 1, vocab };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, mask_f32, &out_shape, 2, s));
    return out;
}

/// The DFlash2 selector's proposal density for one step as a `[1, V]` row:
/// its per-candidate softmax scattered into zeros — q is zero off the
/// candidate set by construction, so this is the exact density the draft was
/// drawn from (the residual-correction contract).
pub fn selectorQRow(sp: *const dflash_mod.SelectedPath, step: usize, m: u32, vocab: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const kk = sp.cand_ids.len / @as(usize, m);
    var zeros = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zeros);
    const z_shape = [_]c_int{ 1, vocab };
    try mlx.check(mlx.mlx_zeros(&zeros, &z_shape, 2, .float32, s));
    const row_shape = [_]c_int{ 1, @intCast(kk) };
    const ids_arr = try mlx.newData(sp.cand_ids.ptr + step * kk, &row_shape, .int32);
    defer _ = mlx.mlx_array_free(ids_arr);
    const vals_arr = try mlx.newData(sp.q.?.ptr + step * kk, &row_shape, .float32);
    defer _ = mlx.mlx_array_free(vals_arr);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_put_along_axis(&out, zeros, ids_arr, vals_arr, 1, s));
    return out;
}

/// One draft depth's token and the density it was drawn from: the `[1, V]`
/// row the verify's accept ratio and residual read for that depth.
const StepProposal = struct { id: mlx.mlx_array, q: mlx.mlx_array };

/// Sampled draft from the exact re-scored top-32: q is the draft sampler's
/// filtered softmax over the shortlist, the draft is drawn from that q, and q
/// goes to the verify as a dense `[1, V]` row that is zero off the shortlist.
/// Leviathan is exact for any q, so the residual reaches the tokens the
/// shortlist missed; filtering inside 32 rows costs acceptance at most. The
/// contract: the row the verify sees is the array the draft was drawn from.
pub fn shortlistProposal(sl: mtp_mod.Shortlist, sampling: SamplingParams, s: mlx.mlx_stream) !StepProposal {
    const shape = mlx.getShape(sl.exact);
    const n = shape[shape.len - 1];

    // f32: the density `min(1, p/q)` divides by must be the one the
    // categorical drew from, and a bf16 softmax does not sum to 1.
    var rows = mlx.mlx_array_new();
    {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        const row_shape = [_]c_int{ 1, n };
        try mlx.check(mlx.mlx_reshape(&flat, sl.exact, &row_shape, 2, s));
        errdefer _ = mlx.mlx_array_free(rows);
        try mlx.check(mlx.mlx_astype(&rows, flat, .float32, s));
    }
    // The suppress mask already applied to the coarse readout; the shortlist
    // holds no reserved id.
    var draft = sampling;
    draft.suppress_mask = null;
    const q32 = try filteredProbsRows(rows, draft, s);
    errdefer _ = mlx.mlx_array_free(q32);

    var id = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(id);
    {
        const pick = try sampleFromProbsLazy(q32, sampling, s);
        defer _ = mlx.mlx_array_free(pick);
        var picked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(picked);
        try mlx.check(mlx.mlx_take_axis(&picked, sl.cands, pick, 0, s));
        try mlx.check(mlx.mlx_astype(&id, picked, .int32, s));
    }

    const q = try scatterShortlistQ(sl, q32, s);
    _ = mlx.mlx_array_free(q32);
    return .{ .id = id, .q = q };
}

/// An argmax depth of a chain that carries densities (consumes `amax`): the
/// id reshaped to the `[1]` a sampled depth drafts, since the verify
/// concatenates a chain's ids, and its one-hot q.
pub fn argmaxStepProposal(amax: mlx.mlx_array, vocab: c_int, s: mlx.mlx_stream) !StepProposal {
    defer _ = mlx.mlx_array_free(amax);
    var id = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(id);
    try mlx.check(mlx.mlx_reshape(&id, amax, &[_]c_int{1}, 1, s));
    return .{ .id = id, .q = try lazyOneHotRow(id, vocab, s) };
}

/// `shortlistProposal` off the draft head's full `[1, 1, V]` logits.
pub fn logitsStepProposal(logits: mlx.mlx_array, sampling: SamplingParams, s: mlx.mlx_stream) !StepProposal {
    const q = try probsAtLastPos(logits, sampling, s);
    errdefer _ = mlx.mlx_array_free(q);
    return .{ .id = try sampleFromProbsLazy(q, sampling, s), .q = q };
}

/// `shortlistProposal` for K rows at once: ONE filtered block over the
/// stacked `[K, 32]` logits and ONE categorical (the kernels are launch-bound,
/// so rows are nearly free and a per-row loop is not). Requires one shared
/// sampler (`sampleRowsHomogeneous`) and no seeded row; row j draws under
/// `draws[j]` (`drawRowsEach`).
pub fn shortlistProposalRows(
    shortlists: []const mtp_mod.Shortlist,
    rows: []const usize,
    sampling: SamplingParams,
    draws: []const SamplingParams,
    s: mlx.mlx_stream,
) !struct {
    ids: [trunk.MAX_BATCH_ROWS]mlx.mlx_array,
    qs: [trunk.MAX_BATCH_ROWS]mlx.mlx_array,
} {
    const K = rows.len;
    if (K == 0 or K > trunk.MAX_BATCH_ROWS or draws.len != K) return error.BatchTooWide;
    const n = mlx.getShape(shortlists[rows[0]].exact)[mlx.getShape(shortlists[rows[0]].exact).len - 1];

    // [K, 32] f32, for the same reason as the single-row proposal.
    var block = mlx.mlx_array_new();
    var block_owned = true;
    errdefer if (block_owned) {
        _ = mlx.mlx_array_free(block);
    };
    {
        var parts: [trunk.MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (parts[0..K]) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        for (rows, 0..) |row, j| {
            parts[j] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&parts[j], shortlists[row].exact, &[_]c_int{ 1, n }, 2, s));
        }
        const vec = mlx.mlx_vector_array_new_data(parts[0..K].ptr, K);
        defer _ = mlx.mlx_vector_array_free(vec);
        var cat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 0, s));
        try mlx.check(mlx.mlx_astype(&block, cat, .float32, s));
    }
    // The suppress mask already applied to the coarse readout.
    var draft = sampling;
    draft.suppress_mask = null;
    block_owned = false; // `filteredProbsRows` takes ownership of `block`.
    const q_block = try filteredProbsRows(block, draft, s);
    defer _ = mlx.mlx_array_free(q_block);

    // ONE categorical over the block -> [K] shortlist indices.
    var picks: mlx.mlx_array = .{ .ctx = null };
    defer _ = mlx.mlx_array_free(picks);
    {
        var logq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(logq);
        try mlx.check(mlx.mlx_log(&logq, q_block, s));
        picks = try drawRowsEach(logq, draws, s);
    }

    var ids: [trunk.MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
    var qs: [trunk.MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
    var done: usize = 0;
    errdefer for (0..done) |j| {
        if (ids[j].ctx != null) _ = mlx.mlx_array_free(ids[j]);
        if (qs[j].ctx != null) _ = mlx.mlx_array_free(qs[j]);
    };
    for (rows, 0..) |row, j| {
        const j_c: c_int = @intCast(j);
        var pick = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pick);
        try mlx.check(mlx.mlx_slice(&pick, picks, &[_]c_int{j_c}, 1, &[_]c_int{j_c + 1}, 1, &[_]c_int{1}, 1, s));
        var picked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(picked);
        try mlx.check(mlx.mlx_take_axis(&picked, shortlists[row].cands, pick, 0, s));
        ids[j] = mlx.mlx_array_new();
        done = j + 1;
        try mlx.check(mlx.mlx_astype(&ids[j], picked, .int32, s));

        var q_row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_row);
        try mlx.check(mlx.mlx_slice(&q_row, q_block, &[_]c_int{ j_c, 0 }, 2, &[_]c_int{ j_c + 1, n }, 2, &[_]c_int{ 1, 1 }, 2, s));
        qs[j] = try scatterShortlistQ(shortlists[row], q_row, s);
    }
    return .{ .ids = ids, .qs = qs };
}

/// A draft off the rerank shortlist on the engine (`engineDraws`): the shortlist's logits at their own vocab ids, -inf
/// elsewhere, so each id takes the noise the target's draw at the same position gives it; an argmax depth takes the
/// shortlist's argmax.
pub fn shortlistDraw(sl: mtp_mod.Shortlist, sampling: SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    if (isGreedyTemperature(sampling.temperature)) return mtp_mod.shortlistArgmax(s, sl);
    const n = mlx.getShape(sl.exact)[mlx.getShape(sl.exact).len - 1];
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, sl.exact, &[_]c_int{ 1, n }, 2, s));
        try mlx.check(mlx.mlx_astype(&row, flat, .float32, s));
    }
    var cand_row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_row);
    try mlx.check(mlx.mlx_reshape(&cand_row, sl.cands, &[_]c_int{ 1, n }, 2, s));
    const neg_inf = try mlx.newFloat(-std.math.inf(f32));
    defer _ = mlx.mlx_array_free(neg_inf);
    var floor = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(floor);
    try mlx.check(mlx.mlx_full(&floor, &[_]c_int{ 1, sl.rows }, 2, neg_inf, .float32, s));
    var dense = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dense);
    try mlx.check(mlx.mlx_put_along_axis(&dense, floor, cand_row, row, 1, s));
    const drawn = try engineDraws(dense, sampling, s);
    defer _ = mlx.mlx_array_free(drawn);
    var id = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(id);
    try mlx.check(mlx.mlx_astype(&id, drawn, .int32, s));
    return id;
}

/// The serial step's draws of a verify block's first `1 + m` rows (`[1, >= 1+m, V]` logits, shifted as the serial step
/// shifts them): row j under the key of the position `sampling.draw + j`, as a lazy `[1+m]`.
pub fn verifyDraws(logits: mlx.mlx_array, m: u32, sampling: SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    var masked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked);
    if (sampling.suppress_mask) |mask| try applySuppressMask(&masked, logits, mask, s);
    const rows2d = try spec_types.verifyRows2d(if (sampling.suppress_mask != null) masked else logits, m, s);
    defer _ = mlx.mlx_array_free(rows2d);
    return engineDraws(rows2d, sampling, s);
}

/// One row's `[1, 32]` shortlist density as the dense `[1, V]` q the verify
/// takes, zero off the shortlist.
fn scatterShortlistQ(sl: mtp_mod.Shortlist, q32: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const n = mlx.getShape(q32)[mlx.getShape(q32).len - 1];
    var zeros = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zeros);
    try mlx.check(mlx.mlx_zeros(&zeros, &[_]c_int{ 1, sl.rows }, 2, .float32, s));
    var cand_row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_row);
    try mlx.check(mlx.mlx_reshape(&cand_row, sl.cands, &[_]c_int{ 1, n }, 2, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_put_along_axis(&out, zeros, cand_row, q32, 1, s));
    return out;
}

/// A lazy one-hot `[1, V]` f32 proposal row: the q of an argmax proposal, so
/// `min(1, p/q) == p`. The sampled path's fallback when the coarse head
/// retires mid-chain.
fn lazyOneHotRow(id: mlx.mlx_array, vocab: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var indices = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(indices);
    try mlx.check(mlx.mlx_arange(&indices, 0, @as(f64, @floatFromInt(vocab)), 1, .int32, s));
    var flat_id = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat_id);
    const one = [_]c_int{1};
    try mlx.check(mlx.mlx_reshape(&flat_id, id, &one, 1, s));
    var hit = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hit);
    try mlx.check(mlx.mlx_equal(&hit, indices, flat_id, s));
    var as_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(as_f32);
    try mlx.check(mlx.mlx_astype(&as_f32, hit, .float32, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const row_shape = [_]c_int{ 1, vocab };
    try mlx.check(mlx.mlx_reshape(&out, as_f32, &row_shape, 2, s));
    return out;
}

/// Computes `max(target_probs - draft_probs, 0)` along the vocab axis, falling back to
/// `target_probs` on any row whose residual is identically zero so all-`-inf` log-probs
/// are never submitted to categorical sampling (`proof/spec-commit/SpecCommitRollback.lean:budget_cut_terminal`).
pub fn safeResidualProbs(target_probs: mlx.mlx_array, draft_probs: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var diff = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(diff);
    try mlx.check(mlx.mlx_subtract(&diff, target_probs, draft_probs, s));

    const zero = try mlx.newFloat(0.0);
    defer _ = mlx.mlx_array_free(zero);
    var residual = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(residual);
    try mlx.check(mlx.mlx_maximum(&residual, diff, zero, s));

    var row_max = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row_max);
    try mlx.check(mlx.mlx_max_axis(&row_max, residual, -1, true, s));

    var has_mass = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(has_mass);
    try mlx.check(mlx.mlx_greater(&has_mass, row_max, zero, s));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_where(&out, has_mass, residual, target_probs, s));
    return out;
}

/// Sample from the residual distribution `residual = max(target - draft, 0)`,
/// renormalized. Used on stochastic-verify reject so the corrected token
/// preserves the target distribution (per Leviathan et al. speculative
/// decoding paper). Falls back to `target_probs` on an identically zero
/// residual row so all-`-inf` log-probs are never submitted to categorical sampling.
pub fn sampleResidual(target_probs: mlx.mlx_array, draft_probs: mlx.mlx_array, sampling: SamplingParams, s: mlx.mlx_stream) !u32 {
    const residual = try safeResidualProbs(target_probs, draft_probs, s);
    defer _ = mlx.mlx_array_free(residual);
    return sampleFromProbs(residual, sampling, s);
}

/// Lazy categorical sample from an already-filtered probability row
/// ([1, vocab]): log(probs) puts masked tokens at -inf, categorical draws
/// within the kept set — the same distribution as sampling the filtered
/// logits directly, but the caller keeps `probs` as the proposal density q.
pub fn sampleFromProbsLazy(probs: mlx.mlx_array, sampling: SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    var logp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logp);
    try mlx.check(mlx.mlx_log(&logp, probs, s));
    return drawRowsLogProbs(logp, sampling, s);
}

/// One categorical draw per row of `logp2d` (`[rows, vocab]` log-probabilities, -inf where a token is out) under the
/// draw index `sampling.draw`. On the engine's stream row j takes the key of that index under the request's root
/// salted by j, in one kernel: MLX is asked for nothing, and the rows of one verify block never share a key. On MLX's
/// stream every row takes `seedKey`, as before.
pub fn drawRowsLogProbs(logp2d: mlx.mlx_array, sampling: SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    const host = mlx.engine.enter(s);
    defer host.end();
    if (host.own) {
        const root = sampling.draw_root orelse {
            _ = mlx.engine.refuse("mtp draw", "a draw on the engine needs the request's draw root for its key");
            return error.EngineDrawNeedsRoot;
        };
        const n: usize = @intCast(mlx.getShape(logp2d)[0]);
        var keys: [sampler_draw.max_rows][2]u32 = undefined;
        if (n > keys.len) return error.SamplerDrawUnsupported;
        for (keys[0..n], 0..) |*k, j| k.* = random.drawKey(root ^ (@as(u64, j) *% row_salt), sampling.draw);
        return sampler_draw.rows(logp2d, 1.0, 1.0, 0, 0, keys[0..n], s);
    }
    var clean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(clean);
    try sanitizeLogits(&clean, logp2d, s);
    var sampled = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sampled);
    const key = try seedKey(sampling);
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_categorical(&sampled, clean, -1, key, s));
    return sampled;
}

const row_salt: u64 = 0xD1B5_4A32_D192_ED03;

/// What decides a sample's structure, from the logits to the token (docs/bill_redesign.md, D24): the root of its
/// execution on a load that plans its samples. The temperature's value, top-k, top-p, min-p and the seed are not in it:
/// the engine's draw takes them as arguments (`engineDraws`) and its keys come from the host.
pub const Mix = struct {
    entry: Entry,
    /// A verdict's rows; 1 for every other entry.
    rows: u8 = 1,
    suppress: bool = false,
    greedy: bool = false,
    /// The repeat penalty, and the presence and frequency penalties, which apply as one sum (`seen_penalty.apply`).
    repeat: bool = false,
    additive: bool = false,
    /// The grammar's mask: one row's (`step`), or each verify row's (`verdict`).
    grammar: bool = false,

    /// `step`: a lazy draw (`sampleStep`); `sync`: the serial draw that reads its token back (`sampleToken`); `verdict`:
    /// a verify block's draws judged against its drafts.
    pub const Entry = enum(u8) { step, sync, verdict };

    pub fn penalties(m: *Mix, pen: seen_penalty.Penalties) void {
        m.repeat = seen_penalty.repeatOn(pen.repeat);
        m.additive = pen.additiveActive();
    }
};

/// A lazy draw: the grammar's mask, the penalties over `generated`, then `sampleTokenLazy`.
pub const Step = struct {
    logits: mlx.mlx_array,
    sampling: SamplingParams,
    generated: []const u32 = &.{},
    grammar: ?[]const bool = null,
    counter: ?*seen_penalty.Counter = null,

    pub fn mix(st: Step) Mix {
        var m: Mix = .{ .entry = .step, .suppress = st.sampling.suppress_mask != null, .greedy = isGreedyTemperature(st.sampling.temperature), .grammar = st.grammar != null };
        if (penaltyActive(st.sampling) and st.generated.len > 0) m.penalties(penaltiesOf(st.sampling));
        return m;
    }
};

/// `st`'s token, lazy: `[1]` or `[1, 1]`.
pub fn sampleStep(allocator: std.mem.Allocator, st: Step, s: mlx.mlx_stream) !mlx.mlx_array {
    const host = mlx.engine.enter(s);
    defer host.end();
    var masked: mlx.mlx_array = .{ .ctx = null };
    defer if (masked.ctx != null) {
        _ = mlx.mlx_array_free(masked);
    };
    var logits = st.logits;
    if (st.grammar) |g| {
        masked = mlx.mlx_array_new();
        try applyGrammarMask(allocator, &masked, logits, g, s);
        logits = masked;
    }
    return penalizedSampleLazyCounted(allocator, logits, st.sampling, st.generated, st.counter, s);
}

/// The mix of `sampleToken` over these arguments.
pub fn syncMix(sampling: SamplingParams, generated_ids: ?[]const u32) Mix {
    var m: Mix = .{ .entry = .sync, .suppress = sampling.suppress_mask != null, .greedy = isGreedyTemperature(sampling.temperature) };
    if (penaltyActive(sampling)) if (generated_ids) |ids| if (ids.len > 0) m.penalties(penaltiesOf(sampling));
    return m;
}

/// A drawn token read back (`[1]` or `[1, 1]`, evaluated): a readback that steers no shape (`mlx.hostResult`).
fn tokenOf(drawn: mlx.mlx_array, vocab: c_int) !u32 {
    return (try mlx.hostResult(u32, drawn, @intCast(vocab)))[0];
}

/// `sampleTokenLazy` under the request's penalties over `generated_ids`.
pub fn penalizedSampleLazy(allocator: std.mem.Allocator, logits: mlx.mlx_array, sampling: SamplingParams, generated_ids: []const u32, s: mlx.mlx_stream) !mlx.mlx_array {
    return penalizedSampleLazyCounted(allocator, logits, sampling, generated_ids, null, s);
}

/// Like `penalizedSampleLazy`, reusing incremental `counter` when non-null to avoid per-token
/// full-vocab allocation and O(N) recount.
pub fn penalizedSampleLazyCounted(
    allocator: std.mem.Allocator,
    logits: mlx.mlx_array,
    sampling: SamplingParams,
    generated_ids: []const u32,
    counter: ?*seen_penalty.Counter,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const host = mlx.engine.enter(s);
    defer host.end();
    if (penaltyActive(sampling) and generated_ids.len > 0) {
        var penalized = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(penalized);
        if (counter) |c| {
            try applyPenaltiesCounted(&penalized, logits, generated_ids, c, penaltiesOf(sampling), s);
        } else {
            try applyPenaltiesWithAllocator(allocator, &penalized, logits, generated_ids, penaltiesOf(sampling), s);
        }
        return try sampleTokenLazy(penalized, sampling, s);
    }
    return try sampleTokenLazy(logits, sampling, s);
}

/// The token a forced call owns at position 0, if it does.
pub fn firstForced(sampling: SamplingParams) ?u32 {
    const cf = sampling.call_force orelse return null;
    return switch (cf.decide(&.{})) {
        .force => |id| id,
        .sample, .choose => null,
    };
}

/// Prefill's first draw: no penalty over ids yet.
pub fn firstStep(_: *const Trunk, logits: mlx.mlx_array, sampling: SamplingParams) Step {
    return .{ .logits = logits, .sampling = sampling };
}

pub fn sampleTokenLazy(logits_in: mlx.mlx_array, sampling: SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    const host = mlx.engine.enter(s);
    defer host.end();
    const in_sh = mlx.getShape(logits_in);
    if (in_sh.len == 3 and in_sh[1] == 1 and in_sh[2] == 1 and mlx.mlx_array_dtype(logits_in) == .uint32) {
        var result = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(result);
        const sq = [_]c_int{ 1, 1 };
        try mlx.check(mlx.mlx_reshape(&result, logits_in, &sq, 2, s));
        return result;
    }
    // Reserved-token suppression first, so every path below (greedy fast
    // path included — the collapse drew `<|fim_hole|>` at temp 0) sees the
    // masked row. Lazy like everything else here. The handle starts null-ctx
    // and is only materialized when a mask exists — the fast path below
    // exists to save ONE FFI call per decode step, so the no-mask case (every
    // non-suppressing model) must not spend two on an empty array.
    var suppressed: mlx.mlx_array = .{ .ctx = null };
    defer if (suppressed.ctx != null) {
        _ = mlx.mlx_array_free(suppressed);
    };
    const logits = if (sampling.suppress_mask) |m| blk: {
        suppressed = mlx.mlx_array_new();
        // A mask that could not be applied fails the draw: the unmasked row would hand out a reserved id.
        try applySuppressMask(&suppressed, logits_in, m, s);
        break :blk suppressed;
    } else logits_in;

    const shape = mlx.getShape(logits);
    const seq_len = shape[1];

    // Greedy + seq_len==1 (the decode hot path): one mlx op total. argmax_axis
    // over the vocab dim of a `[1, 1, V]` tensor yields a `[1, 1]` int array,
    // which downstream (resolvePendingToken / lazyForward / async_eval vector)
    // treats identically to `[1]`. Skipping the otherwise-needed reshape +
    // argmax-on-2D combo cuts ~one FFI call per decode step.
    if (seq_len == 1 and isGreedyTemperature(sampling.temperature)) {
        var result = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(result);
        try argmaxAxis(&result, logits, -1, s);
        return result;
    }

    // Extract last position: [1, seq_len, vocab] -> [1, vocab]
    // `current` is the single owned intermediate — freed before each reassignment.
    var current = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(current);

    if (seq_len == 1) {
        const sq_shape = [_]c_int{ 1, shape[2] };
        try mlx.check(mlx.mlx_reshape(&current, logits, &sq_shape, 2, s));
    } else {
        const start = [_]c_int{ 0, seq_len - 1, 0 };
        const stop = [_]c_int{ 1, seq_len, shape[2] };
        const strides = [_]c_int{ 1, 1, 1 };
        var sliced = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sliced);
        try mlx.check(mlx.mlx_slice(&sliced, logits, &start, 3, &stop, 3, &strides, 3, s));

        const sq_shape = [_]c_int{ 1, shape[2] };
        try mlx.check(mlx.mlx_reshape(&current, sliced, &sq_shape, 2, s));
    }

    // Greedy: argmax (no temperature)
    if (isGreedyTemperature(sampling.temperature)) {
        var result = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(result);
        try argmaxAxis(&result, current, -1, s);
        _ = mlx.mlx_array_free(current);
        current = .{ .ctx = null };
        return result;
    }

    if (host.own) {
        const drawn = engineDraws(current, sampling, s);
        _ = mlx.mlx_array_free(current);
        current = .{};
        return drawn;
    }

    // Scale by 1/temperature
    if (sampling.temperature != 1.0) {
        const temp_arr = try mlx.newFloat(sampling.temperature);
        defer _ = mlx.mlx_array_free(temp_arr);
        var next = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(next);
        try mlx.check(mlx.mlx_divide(&next, current, temp_arr, s));
        _ = mlx.mlx_array_free(current);
        current = next;
    }

    // Top-k and top-p in one pass, then min-p (lazy)
    if (filters(sampling)) {
        var next = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(next);
        try filterRows(&next, current, sampling, s);
        _ = mlx.mlx_array_free(current);
        current = next;
    }

    // Sample from categorical distribution (lazy — no eval!)
    var sampled = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sampled);
    try categorical(&sampled, current, sampling, s);
    _ = mlx.mlx_array_free(current);
    current = .{ .ctx = null };

    return sampled; // Shape [1], lazy
}

pub var sample_rows_evals: u64 = 0;

/// One sampling eval for every row of a batched tick. Homogeneous unseeded rows
/// draw over one stacked `[N, V]` graph (one argmax or one categorical draw);
/// a seed, mixed filters or a lone row take the per-row arm, whose parts are
/// reshaped to `[1]` before the concat because a greedy draw is `[1, 1]` and a
/// categorical draw is `[1]`. Every row advances its `draw` before the eval, so
/// a failed eval never replays a key.
pub fn sampleRows(out: []i32, row_logits: []const mlx.mlx_array, params: []SamplingParams, s: mlx.mlx_stream) !void {
    std.debug.assert(out.len == row_logits.len and out.len == params.len);
    const n = row_logits.len;
    if (n == 0) return;
    const lazy = try sampleRowsLazy(row_logits, params, s);
    defer _ = mlx.mlx_array_free(lazy);
    for (params) |*p| p.draw +%= 1;
    sample_rows_evals += 1;
    try mlx.check(mlx.mlx_array_eval(lazy));
    if (n == 1) {
        try mlx.check(mlx.mlx_array_item_int32(&out[0], lazy));
        return;
    }
    const data = mlx.mlx_array_data_uint32(lazy) orelse return error.MlxError;
    for (out, data[0..n]) |*dst, v| dst.* = @intCast(v);
}

/// Rows may share one stacked graph only when every filter matches; a seed
/// always takes the per-row arm so its key stays per row.
pub fn sampleRowsHomogeneous(params: []const SamplingParams) bool {
    const p0 = params[0];
    for (params[1..]) |p| {
        if (p.temperature != p0.temperature or p.top_k != p0.top_k or p.top_p != p0.top_p or p.min_p != p0.min_p) return false;
        const m0 = p0.suppress_mask;
        const m1 = p.suppress_mask;
        if (m0 == null and m1 == null) continue;
        if (m0 == null or m1 == null) return false;
        if (m0.?.ctx != m1.?.ctx) return false;
    }
    return true;
}

pub fn sampleRowsAllGreedy(params: []const SamplingParams) bool {
    for (params) |p| {
        if (!isGreedyTemperature(p.temperature)) return false;
    }
    return true;
}

fn concatLogitRows(rows: []const mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    if (rows.len == 1) {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_set(&out, rows[0]));
        return out;
    }
    const vec = mlx.mlx_vector_array_new_data(rows.ptr, rows.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, s));
    return out;
}

fn logitsAsNV(logits: mlx.mlx_array, n: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(logits);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (sh.len == 2) {
        try mlx.check(mlx.mlx_array_set(&out, logits));
        return out;
    }
    if (sh.len != 3 or sh[0] != n) return error.BadShape;
    if (sh[1] == 1) {
        const sq = [_]c_int{ n, sh[2] };
        try mlx.check(mlx.mlx_reshape(&out, logits, &sq, 2, s));
        return out;
    }
    const start = [_]c_int{ 0, sh[1] - 1, 0 };
    const stop = [_]c_int{ n, sh[1], sh[2] };
    const strides = [_]c_int{ 1, 1, 1 };
    var sliced = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sliced);
    try mlx.check(mlx.mlx_slice(&sliced, logits, &start, 3, &stop, 3, &strides, 3, s));
    const sq = [_]c_int{ n, sh[2] };
    try mlx.check(mlx.mlx_reshape(&out, sliced, &sq, 2, s));
    return out;
}

pub fn sampleRowsLazyConcat(row_logits: []const mlx.mlx_array, params: []const SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    var parts: [sched_policy.MAX_BATCH_GROUP]mlx.mlx_array = undefined;
    const n = row_logits.len;
    if (n > parts.len) return error.BatchTooWide;
    var n_parts: usize = 0;
    // One release on every exit: the concat output holds its own references.
    defer {
        for (parts[0..n_parts]) |a| _ = mlx.mlx_array_free(a);
    }
    const one = [_]c_int{1};
    for (row_logits, params) |logits, p| {
        const raw = try sampleTokenLazy(logits, p, s);
        defer _ = mlx.mlx_array_free(raw);
        var reshaped = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(reshaped);
        try mlx.check(mlx.mlx_reshape(&reshaped, raw, &one, 1, s));
        parts[n_parts] = reshaped;
        n_parts += 1;
    }
    return concatLogitRows(parts[0..n_parts], s);
}

pub fn sampleRowsAnySeed(params: []const SamplingParams) bool {
    for (params) |p| {
        if (p.seed != null) return true;
    }
    return false;
}

pub fn sampleRowsLazy(row_logits: []const mlx.mlx_array, params: []const SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    const n: c_int = @intCast(row_logits.len);
    const past_engine_draw = mlx.engine.isStream(s) and row_logits.len > sampler_draw.max_rows;
    if (row_logits.len == 1 or !sampleRowsHomogeneous(params) or sampleRowsAnySeed(params) or past_engine_draw) {
        return sampleRowsLazyConcat(row_logits, params, s);
    }
    const stacked = try concatLogitRows(row_logits, s);
    defer _ = mlx.mlx_array_free(stacked);
    var current = try logitsAsNV(stacked, n, s);
    var owned = true;
    errdefer if (owned) {
        _ = mlx.mlx_array_free(current);
    };
    const p0 = params[0];

    if (p0.suppress_mask) |m| {
        var suppressed = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(suppressed);
        // A mask that could not be applied fails the draw: the unmasked rows would hand out a reserved id.
        try applySuppressMask(&suppressed, current, m, s);
        _ = mlx.mlx_array_free(current);
        current = suppressed;
    }

    if (sampleRowsAllGreedy(params)) {
        var result = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(result);
        try argmaxAxis(&result, current, -1, s);
        _ = mlx.mlx_array_free(current);
        owned = false;
        return result;
    }
    if (mlx.engine.isStream(s)) {
        const drawn = try engineDrawsJoined(current, params, s);
        _ = mlx.mlx_array_free(current);
        owned = false;
        return drawn;
    }

    if (p0.temperature != 1.0) {
        const temp_arr = try mlx.newFloat(p0.temperature);
        defer _ = mlx.mlx_array_free(temp_arr);
        var next = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(next);
        try mlx.check(mlx.mlx_divide(&next, current, temp_arr, s));
        _ = mlx.mlx_array_free(current);
        current = next;
    }
    if (filters(p0)) {
        var next = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(next);
        try filterRows(&next, current, p0, s);
        _ = mlx.mlx_array_free(current);
        current = next;
    }

    var sampled = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sampled);
    try categorical(&sampled, current, p0, s);
    _ = mlx.mlx_array_free(current);
    owned = false;
    return sampled;
}

/// One draw from the filtered logits `row` on MLX, under `seedKey`.
pub fn categorical(res: *mlx.mlx_array, row: mlx.mlx_array, sampling: SamplingParams, s: mlx.mlx_stream) !void {
    var clean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(clean);
    try sanitizeLogits(&clean, row, s);
    const key = try seedKey(sampling);
    defer _ = mlx.mlx_array_free(key);
    return mlx.check(mlx.mlx_random_categorical(res, clean, -1, key, s));
}

/// The engine's sampled draws of `rows2d` (`[rows, vocab]`, masked and penalized, before temperature): row j under the
/// key of the position `sampling.draw + j`, via `sampler_draw` (one kernel per batch, or the equivalent 5-kernel 64-TG
/// `SD1` pipeline for single-row draws with `vocab >= 4096`). A serial step and a DSpark row both draw here, so one
/// position gives one token whichever of them draws it. A request with no root for its keys is refused.
pub fn engineDraws(rows2d: mlx.mlx_array, sampling: SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    const root = sampling.draw_root orelse {
        _ = mlx.engine.refuse("sampler draw", "a draw on the engine needs the request's draw root for its key");
        return error.EngineDrawNeedsRoot;
    };
    const n: usize = @intCast(mlx.getShape(rows2d)[0]);
    var keys: [sampler_draw.max_rows][2]u32 = undefined;
    if (n > keys.len) return error.SamplerDrawUnsupported;
    for (keys[0..n], 0..) |*k, j| k.* = random.drawKey(root, sampling.draw +% j);
    return sampler_draw.rows(rows2d, sampling.temperature, sampling.top_p, sampling.top_k, sampling.min_p, keys[0..n], s);
}

/// The engine's draws of joined rows `rows2d` (`[rows, vocab]`, masked, before temperature), one request a row under
/// one sampler: row j under its own request's key at its own draw index, as its one-row step draws (`engineDraws`).
fn engineDrawsJoined(rows2d: mlx.mlx_array, params: []const SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    var keys: [sampler_draw.max_rows][2]u32 = undefined;
    const p0 = params[0];
    return sampler_draw.rows(rows2d, p0.temperature, p0.top_p, p0.top_k, p0.min_p, try rowKeys(params, &keys), s);
}

/// Row j's key: its own request's root at its own draw index, as its one-row draw takes it.
fn rowKeys(params: []const SamplingParams, keys: *[sampler_draw.max_rows][2]u32) ![]const [2]u32 {
    if (params.len > keys.len) return error.SamplerDrawUnsupported;
    for (params, keys[0..params.len]) |p, *k| {
        const root = p.draw_root orelse {
            _ = mlx.engine.refuse("sampler draw", "a draw on the engine needs the request's draw root for its key");
            return error.EngineDrawNeedsRoot;
        };
        k.* = random.drawKey(root, p.draw);
    }
    return keys[0..params.len];
}

/// One categorical draw per row of `logp2d` (`[rows, vocab]` log-probabilities), row j under `draws[j]`: on the
/// engine's stream its request's key (`rowKeys`), on MLX's under `seedKey` of the first, whose rows share no seed.
fn drawRowsEach(logp2d: mlx.mlx_array, draws: []const SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    if (mlx.engine.isStream(s)) {
        var keys: [sampler_draw.max_rows][2]u32 = undefined;
        if (draws.len <= sampler_draw.max_rows) {
            return sampler_draw.rows(logp2d, 1.0, 1.0, 0, 0, try rowKeys(draws, &keys), s);
        }
        const sh = mlx.getShape(logp2d);
        if (sh.len != 2 or sh[0] != @as(c_int, @intCast(draws.len))) return error.SamplerDrawUnsupported;
        const max_chunks = (trunk.MAX_BATCH_ROWS + sampler_draw.max_rows - 1) / sampler_draw.max_rows;
        var chunks: [max_chunks]mlx.mlx_array = @splat(.{ .ctx = null });
        var n_chunks: usize = 0;
        defer for (chunks[0..n_chunks]) |a| {
            _ = mlx.mlx_array_free(a);
        };
        var off: usize = 0;
        while (off < draws.len) {
            if (n_chunks >= chunks.len) return error.SamplerDrawUnsupported;
            const len = @min(sampler_draw.max_rows, draws.len - off);
            var slice = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(slice);
            try mlx.check(mlx.mlx_slice(&slice, logp2d, &[_]c_int{ @intCast(off), 0 }, 2, &[_]c_int{ @intCast(off + len), sh[1] }, 2, &[_]c_int{ 1, 1 }, 2, s));
            chunks[n_chunks] = try sampler_draw.rows(slice, 1.0, 1.0, 0, 0, try rowKeys(draws[off..][0..len], &keys), s);
            n_chunks += 1;
            off += len;
        }
        return concatLogitRows(chunks[0..n_chunks], s);
    }
    var clean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(clean);
    try sanitizeLogits(&clean, logp2d, s);
    var sampled = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sampled);
    const key = try seedKey(draws[0]);
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_categorical(&sampled, clean, -1, key, s));
    return sampled;
}

/// PRNG key for one draw: `seed` mixed with the draw index, so a seeded
/// request replays byte-for-byte and consecutive draws never share a key.
/// Null-ctx (MLX global RNG) when the request set no seed.
pub fn seedKey(sampling: SamplingParams) !mlx.mlx_array {
    const seed = sampling.seed orelse return mlx.mlx_array_new();
    var key = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed +% sampling.draw *% 0x9E3779B97F4A7C15));
    return key;
}

pub const SampleResult = struct {
    token_id: u32,
};

/// Sample a token from the last position's logits.
/// temperature < 0.01 (`isGreedyTemperature`): greedy argmax. Otherwise: scale logits, apply top_p, and sample.
pub fn sampleToken(logits: mlx.mlx_array, sampling: SamplingParams, generated_ids: ?[]const u32, s: mlx.mlx_stream) !SampleResult {
    return sampleTokenCounted(logits, sampling, generated_ids, null, s);
}

/// `sampleToken` whose penalty counts come from the request's `counter` (kept across its ticks, see
/// `seen_penalty.Counter`) instead of a tally of `generated_ids` made anew; `counter` must follow `generated_ids`.
pub fn sampleTokenCounted(logits: mlx.mlx_array, sampling: SamplingParams, generated_ids: ?[]const u32, counter: ?*seen_penalty.Counter, s: mlx.mlx_stream) !SampleResult {
    const host = mlx.engine.enter(s);
    defer host.end();
    const shape = mlx.getShape(logits);
    const seq_len = shape[1];

    // Extract last position: [1, seq_len, vocab] -> [1, vocab]
    var last_logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(last_logits);

    if (seq_len == 1) {
        const sq_shape = [_]c_int{ 1, shape[2] };
        try mlx.check(mlx.mlx_reshape(&last_logits, logits, &sq_shape, 2, s));
    } else {
        const start = [_]c_int{ 0, seq_len - 1, 0 };
        const stop = [_]c_int{ 1, seq_len, shape[2] };
        const strides = [_]c_int{ 1, 1, 1 };
        var sliced = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sliced);
        try mlx.check(mlx.mlx_slice(&sliced, logits, &start, 3, &stop, 3, &strides, 3, s));

        const sq_shape = [_]c_int{ 1, shape[2] };
        try mlx.check(mlx.mlx_reshape(&last_logits, sliced, &sq_shape, 2, s));
    }

    // Track current working logits (avoid copies when no transform needed)
    var current = last_logits;

    // Reserved-token suppression — before any other transform, so the greedy
    // arm below can't draw a suppressed id.
    var suppressed = mlx.mlx_array_new();
    var suppressed_owned = false;
    defer if (suppressed_owned) {
        _ = mlx.mlx_array_free(suppressed);
    };
    if (sampling.suppress_mask) |m| {
        try applySuppressMask(&suppressed, current, m, s);
        current = suppressed;
        suppressed_owned = true;
    }

    // Apply repeat penalty to already-generated tokens
    var penalized = mlx.mlx_array_new();
    var penalized_owned = false;
    defer if (penalized_owned) {
        _ = mlx.mlx_array_free(penalized);
    };

    if (penaltyActive(sampling)) {
        if (generated_ids) |ids| {
            if (ids.len > 0) {
                try applyPenaltiesCounted(&penalized, current, ids, counter, penaltiesOf(sampling), s);
                current = penalized;
                penalized_owned = true;
            }
        }
    }

    // Greedy if temperature is ~0
    if (isGreedyTemperature(sampling.temperature)) {
        return .{ .token_id = try argmax(current, shape[2], s) };
    }

    // Scale logits by 1/temperature
    var scaled = mlx.mlx_array_new();
    var scaled_owned = false;
    defer if (scaled_owned) {
        _ = mlx.mlx_array_free(scaled);
    };

    // The engine's draw takes the temperature and the filters itself (`engineDraws`).
    if (!host.own and sampling.temperature != 1.0) {
        const temp_arr = try mlx.newFloat(sampling.temperature);
        defer _ = mlx.mlx_array_free(temp_arr);
        try mlx.check(mlx.mlx_divide(&scaled, current, temp_arr, s));
        current = scaled;
        scaled_owned = true;
    }

    // Top-k and top-p in one pass, then min-p
    var filtered = mlx.mlx_array_new();
    var filtered_owned = false;
    defer if (filtered_owned) {
        _ = mlx.mlx_array_free(filtered);
    };

    if (!host.own and filters(sampling)) {
        try filterRows(&filtered, current, sampling, s);
        current = filtered;
        filtered_owned = true;
    }

    // Sample from categorical distribution
    const sampled = if (host.own) try engineDraws(current, sampling, s) else blk: {
        var drawn = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(drawn);
        try categorical(&drawn, current, sampling, s);
        break :blk drawn;
    };
    defer _ = mlx.mlx_array_free(sampled);

    // Eval and extract
    try mlx.check(mlx.mlx_array_eval(sampled));
    return .{ .token_id = try tokenOf(sampled, shape[2]) };
}

/// Apply a grammar token mask to logits. `mask[i]==true` keeps `logits[i]`,
/// `false` replaces it with `-inf`. The mask is broadcast over leading dims so
/// `logits` can be either `[1, vocab]` or `[1, 1, vocab]`.
pub fn applyGrammarMask(allocator: std.mem.Allocator, res: *mlx.mlx_array, logits: mlx.mlx_array, mask: []const bool, s: mlx.mlx_stream) !void {
    const host = mlx.engine.enter(s);
    defer host.end();
    const shape = mlx.getShape(logits);
    const vocab_size: usize = @intCast(shape[shape.len - 1]);
    const arr_shape = [_]c_int{@intCast(vocab_size)};
    const mask_arr = if (mask.len == vocab_size)
        // Fast path: caller pre-sized mask_buf to logit vocab_size (zero alloc/memset/memcpy).
        try mlx.newData(@ptrCast(mask.ptr), &arr_shape, .bool_)
    else blk: {
        const logit_mask = try maskForLogitVocab(allocator, mask, vocab_size);
        defer logit_mask.deinit(allocator);
        break :blk try mlx.newData(@ptrCast(logit_mask.slice.ptr), &arr_shape, .bool_);
    };
    defer _ = mlx.mlx_array_free(mask_arr);

    const neg_inf = try scalarLike(-std.math.inf(f32), logits, s);
    defer _ = mlx.mlx_array_free(neg_inf);

    try mlx.check(mlx.mlx_where(res, mask_arr, logits, neg_inf, s));
}

/// `logits` `[1, rows, vocab]` with each row's forbidden tokens at -inf; `masks` is `rows * vocab` bools.
pub fn applyRowMasks(res: *mlx.mlx_array, logits: mlx.mlx_array, masks: []const bool, rows: usize, vocab: usize, s: mlx.mlx_stream) !void {
    const host = mlx.engine.enter(s);
    defer host.end();
    const shape = [_]c_int{ 1, @intCast(rows), @intCast(vocab) };
    const mask_arr = try mlx.newData(@ptrCast(masks.ptr), &shape, .bool_);
    defer _ = mlx.mlx_array_free(mask_arr);
    const neg_inf = try scalarLike(-std.math.inf(f32), logits, s);
    defer _ = mlx.mlx_array_free(neg_inf);
    try mlx.check(mlx.mlx_where(res, mask_arr, logits, neg_inf, s));
}

const LogitMaskView = struct {
    slice: []const bool,
    owned: ?[]bool = null,

    pub fn deinit(self: LogitMaskView, allocator: std.mem.Allocator) void {
        if (self.owned) |buf| allocator.free(buf);
    }
};

pub fn maskForLogitVocab(allocator: std.mem.Allocator, mask: []const bool, vocab_size: usize) !LogitMaskView {
    if (mask.len == vocab_size) return .{ .slice = mask };

    var adjusted = try allocator.alloc(bool, vocab_size);
    @memset(adjusted, false);
    const copy_len = @min(mask.len, vocab_size);
    @memcpy(adjusted[0..copy_len], mask[0..copy_len]);
    return .{ .slice = adjusted, .owned = adjusted };
}

/// Rank cap for the filter helpers. The widest shape a caller passes is
/// `[B, S, V]`; anything past this is a named error, never a wrong axis.
const SAMPLER_MAX_NDIM = 4;

/// `a[..., start..stop]`, every leading axis passed through whole.
pub fn sliceLastAxis(res: *mlx.mlx_array, a: mlx.mlx_array, start: usize, stop: usize, s: mlx.mlx_stream) !void {
    const shape = mlx.getShape(a);
    if (shape.len > SAMPLER_MAX_NDIM) return error.UnsupportedSamplerRank;
    var lo: [SAMPLER_MAX_NDIM]c_int = undefined;
    var hi: [SAMPLER_MAX_NDIM]c_int = undefined;
    var st: [SAMPLER_MAX_NDIM]c_int = undefined;
    for (shape, 0..) |dim, i| {
        const last = i == shape.len - 1;
        lo[i] = if (last) @intCast(start) else 0;
        hi[i] = if (last) @intCast(stop) else dim;
        st[i] = 1;
    }
    const n = shape.len;
    try mlx.check(mlx.mlx_slice(res, a, &lo, n, &hi, n, &st, n, s));
}

/// Column ids of `a` ranked by value DESCENDING, ties by LOWEST ORIGINAL INDEX.
///
/// mlx's merge sort is stable — `ThreadSort` swaps only on a strict less-than and
/// the merge takes from B only when `b < a` — so an ascending argsort of the
/// negated row is exactly that order, and it is the `sushi_qsa_select` tie rule.
/// Both filters and both of their routes rank through here, which is what makes a
/// shortlist cutoff agree with the whole row's on a tie-heavy row. Pinned by
/// `sampler ranks break ties by the lowest original index`.
fn ranksDescendingClean(res: *mlx.mlx_array, a: mlx.mlx_array, s: mlx.mlx_stream) !void {
    var neg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(neg);
    try mlx.check(mlx.mlx_negative(&neg, a, s));
    try mlx.check(mlx.mlx_argsort_axis(res, neg, -1, s));
}

pub fn ranksDescending(res: *mlx.mlx_array, a: mlx.mlx_array, s: mlx.mlx_stream) !void {
    var clean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(clean);
    try sanitizeNaN(&clean, a, s);
    return ranksDescendingClean(res, clean, s);
}

/// Candidate-chunk width for `topRanksDescending`: cost is one sort of
/// `V / chunk` chunk maxima plus one of `m * chunk` candidates, balanced at
/// sqrt(V / m).
fn shortlistChunkWidth(v: usize, m: usize) usize {
    const bal = @sqrt(@as(f64, @floatFromInt(v)) / @as(f64, @floatFromInt(@max(m, 1))));
    const c: usize = @intFromFloat(@max(16.0, @min(2048.0, bal)));
    return @min(c, v);
}

/// The top `m` of every row — values and their column ids, both in
/// `ranksDescending` order — without ranking the whole row.
///
/// Every element of a chunk is at most that chunk's max, so a chunk whose max is
/// not among the `m` largest chunk maxima holds no top-`m` element: at most `m`
/// chunks can, and ranking their `m * chunk` candidates is exact. On Metal a
/// full-row `mlx_argsort_axis` is a multi-block merge sort over the whole
/// vocabulary — and so are `mlx_topk` and `mlx_argpartition`, which mlx routes to
/// that same sort, so neither of those buys a shortlist.
pub fn topRanksDescending(
    vals: *mlx.mlx_array,
    ids: *mlx.mlx_array,
    logits: mlx.mlx_array,
    m: u32,
    s: mlx.mlx_stream,
) !void {
    const shape = mlx.getShape(logits);
    if (shape.len == 0 or shape.len > SAMPLER_MAX_NDIM) return error.UnsupportedSamplerRank;
    const v: usize = @intCast(shape[shape.len - 1]);
    const want: usize = @min(@as(usize, m), v);
    if (want == 0) return error.EmptyShortlist;
    var clean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(clean);
    try sanitizeNaN(&clean, logits, s);
    return topRanksDescendingClean(vals, ids, clean, m, s);
}

fn topRanksDescendingClean(
    vals: *mlx.mlx_array,
    ids: *mlx.mlx_array,
    logits: mlx.mlx_array,
    m: u32,
    s: mlx.mlx_stream,
) !void {
    const shape = mlx.getShape(logits);
    if (shape.len == 0 or shape.len > SAMPLER_MAX_NDIM) return error.UnsupportedSamplerRank;
    const v: usize = @intCast(shape[shape.len - 1]);
    const want: usize = @min(@as(usize, m), v);
    if (want == 0) return error.EmptyShortlist;
    const chunk = if (want == nucleus_width and v > want) @min(shortlistChunkWidth(v, want), (v - 1) / want) else shortlistChunkWidth(v, want);
    const groups = (v + chunk - 1) / chunk;

    // Nothing left to win once the candidate set is the row itself.
    if (want >= v or want * chunk >= v) {
        var order = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(order);
        try ranksDescendingClean(&order, logits, s);
        try sliceLastAxis(ids, order, 0, want, s);
        return mlx.check(mlx.mlx_take_along_axis(vals, logits, ids.*, -1, s));
    }

    const neg_inf_dt = try scalarLike(-std.math.inf(f32), logits, s);
    defer _ = mlx.mlx_array_free(neg_inf_dt);

    // Pad the last chunk with -inf so the reshape is exact.
    var padded = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(padded);
    if (groups * chunk != v) {
        const axes = [_]c_int{@intCast(shape.len - 1)};
        const low = [_]c_int{0};
        const high = [_]c_int{@intCast(groups * chunk - v)};
        try mlx.check(mlx.mlx_pad(&padded, logits, &axes, 1, &low, 1, &high, 1, neg_inf_dt, "constant", s));
    } else {
        try mlx.check(mlx.mlx_array_set(&padded, logits));
    }

    var dims: [SAMPLER_MAX_NDIM + 1]c_int = undefined;
    @memcpy(dims[0 .. shape.len - 1], shape[0 .. shape.len - 1]);
    const lead = shape.len - 1;
    dims[lead] = @intCast(groups);
    dims[lead + 1] = @intCast(chunk);
    var blk = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blk);
    try mlx.check(mlx.mlx_reshape(&blk, padded, &dims, lead + 2, s));

    var chunk_max = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(chunk_max);
    try mlx.check(mlx.mlx_max_axis(&chunk_max, blk, -1, false, s));

    // Chunks ranked by max, ties by lowest chunk id. A tie group's contributing
    // chunks are a PREFIX of its ascending-id list — a lower id holds a lower
    // column id, which outranks — so taking the lowest ids is what keeps the
    // shortlist equal to the whole row's ranking.
    var chunk_ranks = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(chunk_ranks);
    try ranksDescendingClean(&chunk_ranks, chunk_max, s);
    var picked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(picked);
    try sliceLastAxis(&picked, chunk_ranks, 0, want, s);
    // Ascending chunk ids lay the candidates out in ascending COLUMN id, so the
    // stable rank below breaks candidate ties the way the whole row would.
    var win = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(win);
    try mlx.check(mlx.mlx_sort_axis(&win, picked, -1, s));
    var win_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(win_i32);
    try mlx.check(mlx.mlx_astype(&win_i32, win, .int32, s));

    var win_col = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(win_col);
    try mlx.check(mlx.mlx_expand_dims(&win_col, win_i32, -1, s));
    dims[lead] = @intCast(want);
    var gather_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gather_idx);
    try mlx.check(mlx.mlx_broadcast_to(&gather_idx, win_col, &dims, lead + 2, s));
    var cand_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_2d);
    try mlx.check(mlx.mlx_take_along_axis(&cand_2d, blk, gather_idx, @intCast(lead), s));

    // Column id of every candidate: chunk id * chunk + offset within the chunk.
    const chunk_arr = try mlx.newInt(@intCast(chunk));
    defer _ = mlx.mlx_array_free(chunk_arr);
    var base = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(base);
    try mlx.check(mlx.mlx_multiply(&base, win_col, chunk_arr, s));
    var offsets = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(offsets);
    try mlx.check(mlx.mlx_arange(&offsets, 0, @floatFromInt(chunk), 1, .int32, s));
    var cand_ids_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_ids_2d);
    try mlx.check(mlx.mlx_add(&cand_ids_2d, base, offsets, s));

    dims[lead] = @intCast(want * chunk);
    var cand_vals = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_vals);
    try mlx.check(mlx.mlx_reshape(&cand_vals, cand_2d, &dims, lead + 1, s));
    var cand_ids_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_ids_flat);
    try mlx.check(mlx.mlx_reshape(&cand_ids_flat, cand_ids_2d, &dims, lead + 1, s));
    // A padded tail column is -inf, so it only ranks when the row holds fewer
    // than `want` finite values; clamp so the scatter stays in range regardless.
    const last_col = try mlx.newInt(@intCast(v - 1));
    defer _ = mlx.mlx_array_free(last_col);
    var cand_ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_ids);
    try mlx.check(mlx.mlx_minimum(&cand_ids, cand_ids_flat, last_col, s));

    var cand_ranks = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_ranks);
    try ranksDescendingClean(&cand_ranks, cand_vals, s);
    var sel = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sel);
    try sliceLastAxis(&sel, cand_ranks, 0, want, s);
    try mlx.check(mlx.mlx_take_along_axis(vals, cand_vals, sel, -1, s));
    try mlx.check(mlx.mlx_take_along_axis(ids, cand_ids, sel, -1, s));
}

/// Apply top-k filtering: keep only the top k logits, set the rest to -inf.
pub fn applyTopK(res: *mlx.mlx_array, logits: mlx.mlx_array, k: u32, s: mlx.mlx_stream) !void {
    // Per-ROW top-k by RANK: the k highest-ranked column ids, scattered back as a
    // keep mask. A value cutoff (`logits >= kth largest`) keeps every token tied
    // with the k-th, and bf16 logits tie at the top constantly on a 250k vocab —
    // top_k 1 stopped being greedy.
    const shape = mlx.getShape(logits);
    if (shape.len == 0 or shape.len > SAMPLER_MAX_NDIM) return error.UnsupportedSamplerRank;
    const v: usize = @intCast(shape[shape.len - 1]);
    if (k == 0 or k >= v) return mlx.check(mlx.mlx_array_set(res, logits));
    var clean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(clean);
    try sanitizeNaN(&clean, logits, s);
    var vals = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vals);
    var ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids);
    try topRanksDescendingClean(&vals, &ids, clean, k, s);
    try keepByIndex(res, clean, ids, s);
}

/// Mask `logits` to -inf everywhere except the per-row `keep_idx` columns.
pub fn keepByIndex(res: *mlx.mlx_array, logits: mlx.mlx_array, keep_idx: mlx.mlx_array, s: mlx.mlx_stream) !void {
    const shape = mlx.getShape(logits);
    var zeros = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zeros);
    try mlx.check(mlx.mlx_zeros(&zeros, shape.ptr, shape.len, .bool_, s));
    const t = try mlx.newBool(true);
    defer _ = mlx.mlx_array_free(t);
    var mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask);
    try mlx.check(mlx.mlx_put_along_axis(&mask, zeros, keep_idx, t, -1, s));
    const neg_inf = try scalarLike(-std.math.inf(f32), logits, s);
    defer _ = mlx.mlx_array_free(neg_inf);
    try mlx.check(mlx.mlx_where(res, mask, logits, neg_inf, s));
}

/// Top-k and top-p in ONE pass. A bounded `applyTopP` ranks the row's top
/// `top_k` columns and scatters its keep flags at exactly those column ids, so a
/// preceding `applyTopK` selects the same shortlist and masks a SUPERSET of what
/// the nucleus keeps — one full-vocab selection and one full-row `where` of pure
/// tax on every filtered row. Byte-identical to the pair either way round.
pub fn filterTopKTopP(res: *mlx.mlx_array, logits: mlx.mlx_array, top_p: f32, top_k: u32, s: mlx.mlx_stream) !void {
    // `proof/sampler-stop/SamplerFilters.lean:k_one_draw`: top-1 is already singleton, so nucleus is a no-op.
    if (!(top_p < 1.0) or top_k == 1) return applyTopK(res, logits, top_k, s);
    return applyTopP(res, logits, top_p, top_k, s);
}

/// Whether a filter runs over the scaled logits: top-k, the nucleus or min-p.
pub fn filters(p: SamplingParams) bool {
    return p.top_k > 0 or p.top_p < 1.0 or sampler_draw.effectiveMinP(p.min_p) > 0;
}

/// The filters in llama.cpp's order over logits after temperature: top-k and the nucleus (`filterTopKTopP`), then
/// min-p (`applyMinP`).
fn filterRows(res: *mlx.mlx_array, logits: mlx.mlx_array, p: SamplingParams, s: mlx.mlx_stream) !void {
    // `proof/sampler-stop/SamplerFilters.lean:k_one_draw`: a singleton top-1 shortlist cannot be
    // shortened by top-p or any valid min-p (`<= 1`), skipping nucleus softmax/cumsum and min-p.
    if (p.top_k == 1) return applyTopK(res, logits, 1, s);
    const q = sampler_draw.effectiveMinP(p.min_p);
    if (q <= 0) return filterTopKTopP(res, logits, p.top_p, p.top_k, s);
    if (p.top_k == 0 and !(p.top_p < 1.0)) return applyMinP(res, logits, q, s);
    var cut = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cut);
    try filterTopKTopP(&cut, logits, p.top_p, p.top_k, s);
    return applyMinP(res, cut, q, s);
}

/// Min-p: an id whose value less the row's top value is under `ln(min_p)` goes to -inf, compared in f32 as
/// `sampler_draw` compares it. Clamps `min_p` via `sampler_draw.effectiveMinP` so `q > 1` never empties support.
/// Sanitizes `NaN` to `-inf` and clamps `+inf` to `FLT_MAX` (matching `sampler_draw` / `spec/commit`) so a `+inf`
/// or `NaN` logit never wipes the row to all `-inf`/`NaN`.
fn applyMinP(res: *mlx.mlx_array, logits: mlx.mlx_array, min_p: f32, s: mlx.mlx_stream) !void {
    const q = sampler_draw.effectiveMinP(min_p);
    if (q <= 0) return mlx.check(mlx.mlx_array_set(res, logits));
    var vals = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vals);
    try mlx.check(mlx.mlx_astype(&vals, logits, .float32, s));
    var clamped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(clamped);
    try sanitizeLogits(&clamped, vals, s);
    const neg_inf = try mlx.newFloat(-std.math.inf(f32));
    defer _ = mlx.mlx_array_free(neg_inf);
    var top = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(top);
    try mlx.check(mlx.mlx_max_axis(&top, clamped, -1, true, s));
    var below = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(below);
    try mlx.check(mlx.mlx_subtract(&below, clamped, top, s));
    const floor = try mlx.newFloat(@log(q));
    defer _ = mlx.mlx_array_free(floor);
    var keep = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(keep);
    try mlx.check(mlx.mlx_greater_equal(&keep, below, floor, s));
    try mlx.check(mlx.mlx_where(res, keep, clamped, neg_inf, s));
}

/// Apply top-p (nucleus) sampling: mask logits outside the top-p probability
/// mass. The nucleus is decided over ranked values and scattered back by column
/// id, so a token tied with the cutoff value but outside the mass is masked
/// (top_p -> 0 is greedy even on tied bf16 logits).
///
/// `nucleus_bound` is the caller's top-k. With top-k applied first the row holds
/// exactly `k` finite columns, so the nucleus cannot reach past the k-shortlist
/// and the cutoff is exact without ranking the row; 0 means the row is unfiltered
/// and the nucleus is unbounded.
pub fn applyTopP(res: *mlx.mlx_array, logits: mlx.mlx_array, top_p: f32, nucleus_bound: u32, s: mlx.mlx_stream) !void {
    _ = try applyTopPRoute(res, logits, top_p, nucleus_bound, true, s);
}

const nucleus_width = 256;

/// Returns whether the unbounded shortlist succeeded. Tests can disable it
/// to compare the same input with the original full ranking.
pub fn applyTopPRoute(res: *mlx.mlx_array, logits: mlx.mlx_array, top_p: f32, nucleus_bound: u32, allow_shortlist: bool, s: mlx.mlx_stream) !bool {
    if (!(top_p < 1.0) or nucleus_bound == 1) {
        try applyTopK(res, logits, nucleus_bound, s);
        return false;
    }
    const shape = mlx.getShape(logits);
    if (shape.len == 0 or shape.len > SAMPLER_MAX_NDIM) return error.UnsupportedSamplerRank;
    const v: usize = @intCast(shape[shape.len - 1]);
    const bounded = nucleus_bound > 0 and nucleus_bound < v;
    const cutoff = @max(top_p, std.math.floatMin(f32));
    var clean = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(clean);
    try sanitizeLogits(&clean, logits, s);
    // Cooler draws have their own fused kernel. Never force an evaluation
    // inside an engine stream. MLX pays one scalar readback for the batch.
    if (allow_shortlist and !bounded and v > nucleus_width and v <= 524288 and
        std.math.isFinite(top_p) and !mlx.engine.isStream(s))
    {
        if (try tryNucleus(res, clean, cutoff, v, s)) return true;
    }
    try rankedNucleus(res, clean, cutoff, if (bounded) nucleus_bound else 0, s);
    return false;
}

fn tryNucleus(res: *mlx.mlx_array, logits: mlx.mlx_array, cutoff: f32, v: usize, s: mlx.mlx_stream) !bool {
    var vals = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vals);
    var ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids);
    try topRanksDescendingClean(&vals, &ids, logits, nucleus_width, s);

    // Normalize before gathering. Subtracting a rounded logsumexp can
    // destroy the entire fractional part for large common logit offsets.
    var wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wide);
    try mlx.check(mlx.mlx_astype(&wide, logits, .float32, s));
    var full = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(full);
    try mlx.check(mlx.mlx_softmax_axis(&full, wide, -1, true, s));
    var probs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(probs);
    try mlx.check(mlx.mlx_take_along_axis(&probs, full, ids, -1, s));
    var above = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(above);
    try mlx.check(mlx.mlx_cumsum(&above, probs, -1, false, false, s));
    var mass = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mass);
    try mlx.check(mlx.mlx_add(&mass, above, probs, s));

    // Permuting a positive f32 reduction changes rounding. Budget both
    // orders of the normalizer and prefix scan (unit roundoff eps/2).
    // Limit v above so v * eps <= 1/16 and leave slack for division.
    const guard = 2.5 * std.math.floatEps(f32) * @as(f32, @floatFromInt(v + nucleus_width));
    const threshold = try mlx.newFloat(cutoff);
    defer _ = mlx.mlx_array_free(threshold);
    const margin = try mlx.newFloat(guard * cutoff);
    defer _ = mlx.mlx_array_free(margin);
    var delta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(delta);
    try mlx.check(mlx.mlx_subtract(&delta, mass, threshold, s));
    var distance = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(distance);
    try mlx.check(mlx.mlx_abs(&distance, delta, s));
    var clear = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(clear);
    try mlx.check(mlx.mlx_greater(&clear, distance, margin, s));
    var last = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(last);
    try sliceLastAxis(&last, mass, nucleus_width - 1, nucleus_width, s);
    var covered = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(covered);
    try mlx.check(mlx.mlx_greater_equal(&covered, last, threshold, s));
    var safe = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(safe);
    try mlx.check(mlx.mlx_logical_and(&safe, clear, covered, s));
    var all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(all);
    try mlx.check(mlx.mlx_all(&all, safe, false, s));
    try mlx.check(mlx.mlx_array_eval(all));
    var ok = false;
    try mlx.check(mlx.mlx_array_item_bool(&ok, all));
    if (!ok) return false;
    try scatterNucleus(res, logits, ids, above, threshold, s);
    return true;
}

fn rankedNucleus(res: *mlx.mlx_array, logits: mlx.mlx_array, top_p: f32, nucleus_bound: u32, s: mlx.mlx_stream) !void {
    var vals = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vals);
    var ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids);
    if (nucleus_bound != 0) {
        try topRanksDescendingClean(&vals, &ids, logits, nucleus_bound, s);
    } else {
        try ranksDescendingClean(&ids, logits, s);
        try mlx.check(mlx.mlx_take_along_axis(&vals, logits, ids, -1, s));
    }

    // f32 throughout: mlx instantiates cumsum at the INPUT dtype and a bf16
    // accumulator loses nucleus tail mass. The ranked values ARE the row's
    // finite entries (top-k left exactly k), so their softmax is the row's.
    var vals_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vals_f32);
    try mlx.check(mlx.mlx_astype(&vals_f32, vals, .float32, s));
    var probs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(probs);
    try mlx.check(mlx.mlx_softmax_axis(&probs, vals_f32, -1, true, s));

    // Mass STRICTLY above each rank — an exclusive scan down the ranking, so the
    // term is a function of the shortlist alone (everything outranking a top-k
    // column is itself top-k). Rank 0 sees 0, so the argmax is always kept —
    // the threshold floors above 0 so a literal top_p 0 is greedy, not empty.
    var above = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(above);
    try mlx.check(mlx.mlx_cumsum(&above, probs, -1, false, false, s));
    const threshold = try mlx.newFloat(@max(top_p, std.math.floatMin(f32)));
    defer _ = mlx.mlx_array_free(threshold);
    try scatterNucleus(res, logits, ids, above, threshold, s);
}

fn scatterNucleus(res: *mlx.mlx_array, logits: mlx.mlx_array, ids: mlx.mlx_array, above: mlx.mlx_array, threshold: mlx.mlx_array, s: mlx.mlx_stream) !void {
    const shape = mlx.getShape(logits);
    var in_nucleus = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(in_nucleus);
    try mlx.check(mlx.mlx_less(&in_nucleus, above, threshold, s));

    var zeros = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zeros);
    try mlx.check(mlx.mlx_zeros(&zeros, shape.ptr, shape.len, .bool_, s));
    var mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask);
    try mlx.check(mlx.mlx_put_along_axis(&mask, zeros, ids, in_nucleus, -1, s));
    const neg_inf = try scalarLike(-std.math.inf(f32), logits, s);
    defer _ = mlx.mlx_array_free(neg_inf);
    try mlx.check(mlx.mlx_where(res, mask, logits, neg_inf, s));
}

/// Penalties over the already-generated tokens. Pure MLX GPU ops after the host tally: no readback,
/// the lazy graph stays intact.
pub fn applyPenalties(res: *mlx.mlx_array, logits: mlx.mlx_array, generated_ids: []const u32, pen: seen_penalty.Penalties, s: mlx.mlx_stream) !void {
    return applyPenaltiesWithAllocator(std.heap.page_allocator, res, logits, generated_ids, pen, s);
}

/// `applyPenalties` over the counts `counter` holds for `generated_ids` (a tally made anew when it is null).
pub fn applyPenaltiesCounted(res: *mlx.mlx_array, logits: mlx.mlx_array, generated_ids: []const u32, counter: ?*seen_penalty.Counter, pen: seen_penalty.Penalties, s: mlx.mlx_stream) !void {
    const c = counter orelse return applyPenalties(res, logits, generated_ids, pen, s);
    const shape = mlx.getShape(logits);
    const counts = try c.array(generated_ids, @intCast(shape[shape.len - 1]));
    defer _ = mlx.mlx_array_free(counts);
    try seen_penalty.apply(res, logits, counts, pen, s);
}

fn applyPenaltiesWithAllocator(allocator: std.mem.Allocator, res: *mlx.mlx_array, logits: mlx.mlx_array, generated_ids: []const u32, pen: seen_penalty.Penalties, s: mlx.mlx_stream) !void {
    const shape = mlx.getShape(logits);
    const counts = try seen_penalty.buildCounts(allocator, generated_ids, @intCast(shape[shape.len - 1]));
    defer _ = mlx.mlx_array_free(counts);
    try seen_penalty.apply(res, logits, counts, pen, s);
}

/// Greedy argmax over the last axis, `vocab` wide.
pub fn argmax(last_logits: mlx.mlx_array, vocab: c_int, s: mlx.mlx_stream) !u32 {
    var argmax_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(argmax_arr);
    try argmaxAxis(&argmax_arr, last_logits, -1, s);

    try mlx.check(mlx.mlx_array_eval(argmax_arr));
    return tokenOf(argmax_arr, vocab);
}

/// One flat f32 host copy of a lazy array, for the proposal-row assertions.
pub fn proposalTestRead(allocator: std.mem.Allocator, arr: mlx.mlx_array, n: usize, s: mlx.mlx_stream) ![]f32 {
    var as_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(as_f32);
    try mlx.check(mlx.mlx_astype(&as_f32, arr, .float32, s));
    var dense = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dense);
    try mlx.check(mlx.mlx_contiguous(&dense, as_f32, false, s));
    const flat_shape = [_]c_int{@intCast(n)};
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, dense, &flat_shape, 1, s));
    try mlx.check(mlx.mlx_array_eval(flat));
    const out = try allocator.alloc(f32, n);
    @memcpy(out, mlx.mlx_array_data_float32(flat).?[0..n]);
    return out;
}
