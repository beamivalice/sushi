//! Single-page Web UI assembled and validated at build time by `build/webui_gen.zig`
//! from `src/webui/manifest.json` and modular sources under `src/webui/`.
//! Zero external bundler, zero extra HTTP requests, zero runtime allocation:
//! `index_html` is baked into the binary as one contiguous `text/html; charset=utf-8` document.

const std = @import("std");
const generated = @import("webui_generated");

/// Complete single-page Web UI HTML served for `/`, `/chat`, `/dashboard`, `/models`, `/settings`, `/downloads`.
pub const index_html: []const u8 = generated.index_html;

test "webui: build-generated index_html is wired" {
    const t = std.testing;
    try t.expect(index_html.len > 0);
    try t.expect(std.mem.startsWith(u8, index_html, "<!DOCTYPE html>\n"));
    try t.expect(std.mem.endsWith(u8, index_html, "</html>\n"));
}
