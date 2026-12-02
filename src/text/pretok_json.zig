//! Pure JSON inspection helpers shared by HF `tokenizer.json` pre-tokenizer parsers.
const std = @import("std");

/// Extracts `pattern.Regex` from a Hugging Face `Split` pre-tokenizer JSON object.
pub fn splitRegexOf(node: std.json.Value) ?[]const u8 {
    if (node != .object) return null;
    const obj = node.object;
    const ty = obj.get("type") orelse return null;
    if (ty != .string or !std.mem.eql(u8, ty.string, "Split")) return null;
    const pat = obj.get("pattern") orelse return null;
    if (pat != .object) return null;
    const rx = pat.object.get("Regex") orelse return null;
    if (rx != .string) return null;
    return rx.string;
}

const testing = std.testing;

test "pretok_json: splitRegexOf extracts Regex only from Split object nodes" {
    const a = testing.allocator;
    const ok = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"\\\\p{N}{1,3}\"}}", .{});
    defer ok.deinit();
    try testing.expectEqualStrings("\\p{N}{1,3}", splitRegexOf(ok.value).?);

    const rejects = [_][]const u8{
        "5",
        "{\"type\":\"ByteLevel\",\"pattern\":{\"Regex\":\"x\"}}",
        "{\"type\":\"Split\",\"pattern\":{\"String\":\"x\"}}",
        "{\"type\":\"Split\",\"pattern\":5}",
        "{\"type\":\"Split\",\"pattern\":{\"Regex\":5}}",
    };
    for (rejects) |raw| {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer parsed.deinit();
        try testing.expectEqual(@as(?[]const u8, null), splitRegexOf(parsed.value));
    }
}
