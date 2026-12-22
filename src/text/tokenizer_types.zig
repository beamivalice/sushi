//! Pure std-only tokenizer ABI/type leaf (`TokenizerOpaque`, `WordRules`, `FlaggedSpecial`).
//!
//! Rank 0 in `scripts/lint/text_layer_import.zig`: zero internal imports so `arch/vtable.zig`,
//! `arch/traits.zig`, and `arch/sched_types.zig` can carry `*const TokenizerOpaque` without
//! pulling `src/text/tokenizer.zig` or `src/template/template.zig`.

/// Type-erased handle to `text/tokenizer.zig`'s `Tokenizer` across unit and vtable boundaries.
pub const TokenizerOpaque = opaque {};

pub const WordRules = enum { legacy, letters, letters_marks };

/// An added token flagged `special: true` in tokenizer.json.
pub const FlaggedSpecial = struct { id: u32, content: []const u8 };
