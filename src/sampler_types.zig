//! Pure sampling data layouts and stateless predicates shared across `src/sampler.zig`,
//! `src/arch/vtable.zig`, `src/arch/traits.zig`, `src/arch/sched_types.zig`, `src/drafter_rows.zig`,
//! and `src/mtp_plan.zig`.
//!
//! Imports ONLY `std`, `tensor.zig`, `seen_penalty.zig`, and `text/decode_constraints.zig`
//! so vtables and speculation planners never import `src/sampler.zig`.
const std = @import("std");
const mlx = @import("tensor.zig");
const seen_penalty = @import("seen_penalty.zig");
const decode_constraints = @import("text_chat.zig").decode_constraints;

pub const CallForce = decode_constraints.CallForce;
pub const Constraint = decode_constraints.Constraint;
pub const ThinkBound = decode_constraints.ThinkBound;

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
    /// must never draw this id. Model-lifetime, owned by the Trunk (`suppress_mask`),
    /// non-owning here.
    suppress_mask: ?mlx.mlx_array = null,
};

pub fn penaltiesOf(sampling: SamplingParams) seen_penalty.Penalties {
    return .{ .repeat = sampling.repeat_penalty, .presence = sampling.presence_penalty, .frequency = sampling.frequency_penalty };
}

pub fn penaltyActive(sampling: SamplingParams) bool {
    return penaltiesOf(sampling).active();
}

/// Whether a request consumes only each position's argmax: greedy (or top-1), no logit-moving
/// penalty, no grammar or forced call choosing among ids. Only then may a
/// forward serve pruned or shortlisted logits.
pub fn argmaxOnlyRequest(sampling: SamplingParams) bool {
    return (isGreedyTemperature(sampling.temperature) or sampling.top_k == 1) and
        !penaltyActive(sampling) and
        sampling.constraint == null and
        sampling.call_force == null;
}

/// What decides a sample's structure, from the logits to the token (docs/bill_redesign.md, D24): the root of its
/// execution on a load that plans its samples.
pub const Mix = struct {
    entry: Entry,
    /// A verdict's rows; 1 for every other entry.
    rows: u8 = 1,
    /// True for multi-slot grouped verdicts (`group_sched`), which run against `State.rows_max` rather than `State.solo_rows_max`.
    grouped: bool = false,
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

/// Why a request runs without MTP, for the log; null when MTP may run.
pub fn mtpRefusal(sampling: SamplingParams) ?[]const u8 {
    if (sampling.constraint) |c| if (!c.rowsDraftable()) return "grammar-constrained output";
    if (sampling.call_force != null) return "forced tool call";
    return null;
}

/// MTP rounds shift every verify row for a repeat, presence or frequency penalty (`penaltyShiftRows`), so
/// only what a draft run cannot honour keeps them off.
pub fn mtpUnsupported(sampling: SamplingParams) bool {
    return mtpRefusal(sampling) != null;
}

/// A grammar mask or a forced tool call decides tokens a draft run would skip past, and a
/// repeat, presence or frequency penalty reads ids no verify row has committed yet; only MTP shifts the rows.
pub fn draftsRefused(sampling: SamplingParams) bool {
    return sampling.constraint != null or sampling.call_force != null or penaltyActive(sampling);
}
