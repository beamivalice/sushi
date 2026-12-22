//! Qwen4's samples on the arena (D97 everywhere), backed by `sample_binding`.
const mlx = @import("../tensor.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const sample_arena = plan_host.sample_arena;
const sample_binding = @import("../tensor/plan/sample_binding.zig");
const mtp_mod = @import("../mtp.zig");
const trunk_mod = @import("../trunk.zig");
const qwen4_plan = @import("qwen4_plan_exec.zig");
const qwen4_state = @import("qwen4_state.zig");

const Spec = struct {
    pub const Model = trunk_mod.Trunk;
    pub const Plans = qwen4_plan.Plans;
    pub const max_verdict_rows: usize = 0;
    pub const token_held_err = error.Qwen4SampleTokensHeld;
    pub const token_cfg: sample_arena.TokenConfig = .{
        .probe_grammar_off = false,
        .flat_logits = true,
        .settle_bf16 = true,
        .log_tag = "[qwen4-plan]",
    };

    pub fn plansOf(xfm: *Model) ?*Plans {
        return qwen4_state.ofConst(xfm).plans;
    }

    pub fn vocabOf(xfm: *const Model) u32 {
        return xfm.config.vocab_size;
    }

    pub fn logitsOf(_: *const Model, p: ?*const Plans) mlx.mlx_array {
        return p.?.verify_logits_fixed[0].?;
    }

    pub fn ensureLogits(xfm: *Model, p: *Plans) !void {
        if (p.verify_logits_fixed[0] == null) try p.makeLogitsBlocks(xfm);
    }

    pub fn rowsMax(xfm: *const Model, _: *const Plans) u8 {
        return if (qwen4_state.ofConst(xfm).mtp != null) @intCast(@min(mtp_mod.MAX_DEPTH + 1, 17)) else 0;
    }
};

const Binding = sample_binding.Bind(Spec);

pub const token_slots = Binding.token_slots;
pub const Masks = Binding.Masks;
pub const State = Binding.State;
pub const begin = Binding.begin;
pub const end = Binding.end;
pub const fail = Binding.fail;
pub const token = Binding.token;
pub const forced = Binding.forced;
pub const makeTokens = Binding.makeTokens;
pub const initCached = Binding.initCached;
pub const record = Binding.record;
