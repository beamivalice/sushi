//! Pure leaf holding the internal reply tag-lead marker and its zero-dependency
//! stripping helpers (`withoutLead`, `bareLen`, `hasLead`, `leadLenBefore`,
//! `leadLenAt`). Kept separate from `reply_tags.zig` so `text/json_text.zig`
//! (and `sushibar`) never pulls `tokenizer.zig` or `arch/registry.zig`.
const std = @import("std");

/// Noncharacter lead prefixing special tag tokens inside internal reply buffers.
/// Only `reply_tags.zig` writes it; every client-bound string strips it via `withoutLead`.
pub const tag_lead = "\u{fdd1}";

/// Returns the noncharacter tag-lead marker bytes (for tests outside `reply_tags.zig`).
pub fn leadBytes() []const u8 {
    return tag_lead;
}

/// Bytes of `tag_lead` that end right before `at` (0 or its length).
pub fn leadLenBefore(text: []const u8, at: usize) usize {
    return if (std.mem.endsWith(u8, text[0..at], tag_lead)) tag_lead.len else 0;
}

/// Bytes of `tag_lead` that start at `at` (0 or its length).
pub fn leadLenAt(text: []const u8, at: usize) usize {
    return if (std.mem.startsWith(u8, text[at..], tag_lead)) tag_lead.len else 0;
}

/// `text` without any `tag_lead`, owned, or null when it holds none. The one exit of the lead: every JSON string the server
/// writes (`json_text.jsonEscape`) and every parsed call (`tool_calls.parseToolCallsOpen`) takes this,
/// so a tag no scan consumed reaches a client as the tag the model wrote and never with its lead.
pub fn withoutLead(allocator: std.mem.Allocator, text: []const u8) !?[]u8 {
    if (std.mem.indexOf(u8, text, tag_lead) == null) return null;
    const out = try allocator.alloc(u8, text.len - std.mem.count(u8, text, tag_lead) * tag_lead.len);
    var n: usize = 0;
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, text, from, tag_lead)) |at| {
        @memcpy(out[n..][0 .. at - from], text[from..at]);
        n += at - from;
        from = at + tag_lead.len;
    }
    @memcpy(out[n..], text[from..]);
    return out;
}

/// Byte length of `text` with every `tag_lead` removed (zero allocation).
pub fn bareLen(text: []const u8) usize {
    return text.len - std.mem.count(u8, text, tag_lead) * tag_lead.len;
}

/// Whether `text` contains any `tag_lead` marker (zero allocation).
pub fn hasLead(text: []const u8) bool {
    return std.mem.indexOf(u8, text, tag_lead) != null;
}
