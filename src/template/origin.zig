//! Pure string-origin and byte-run leaf shared by `src/template/value.zig` and `src/chat_types.zig`.
//! Zero internal imports so `chat_types.zig` never pulls in the Jinja template engine.

/// Who wrote a string's bytes, from least to most guarded: the template's own text, an assistant message (the model's
/// earlier output), any other text a request brings. The tokenizer reads a special token's text as that token only
/// where its bytes' origin allows (`Tokenizer.encodeSpans`).
pub const Origin = enum(u8) {
    template,
    assistant,
    input,

    pub fn strictest(a: Origin, b: Origin) Origin {
        @setRuntimeSafety(true);
        return @fromBackingInt(@intCast(@max(@backingInt(a), @backingInt(b))));
    }
};

/// The bytes from the previous run's end up to `end` are `origin`'s.
pub const Run = struct { end: usize, origin: Origin };
