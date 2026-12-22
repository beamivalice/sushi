//! Pure std-only generator ABI handle and decode-end-point enum shared across
//! `src/generate.zig`, `src/mtp_plan.zig`, `src/arch/vtable.zig`, `src/arch/traits.zig`,
//! and `src/arch/sched_types.zig`. Zero internal imports.

/// Type-erased handle to `generate.Generator` across vtable and unit boundaries.
pub const GeneratorOpaque = opaque {};

/// Result of one speculative step: the tokens to emit and how many drafts landed.
pub const DrafterStepResult = struct {
    /// Tokens to emit this step. On a full accept this is
    /// `[t1, ...all_drafts]` (length `block_size`); on partial accept j
    /// it is `[t1, draft[0..j]]` (length `1+j`). The corrected fallback
    /// becomes `next_token_id` for the next call.
    tokens: []const u32,
    /// Number of *drafted* tokens accepted (excludes always-accepted t1).
    accepted_tokens: u32,
};

/// A finished request's restore point at the end of its reply, or why its entry has none
/// ([engine-prefix-cache](../docs/engine-prefix-cache.md#decode-end-points)).
pub const EndPoint = enum {
    taken,
    /// The last tokens came from serial decode, whose trunk runs ahead of what it committed.
    serial_finish,
    /// No end-of-turn token: a length cut, a stop string or a cancel; the next prompt does not repeat the reply as generated.
    not_eos,
    /// The template re-renders an edge of the reply differently.
    edges,
    failed,

    pub fn label(self: EndPoint) []const u8 {
        return switch (self) {
            .taken => "taken",
            .serial_finish => "serial-finish",
            .not_eos => "not-eos",
            .edges => "edges",
            .failed => "failed",
        };
    }
};
