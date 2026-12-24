//! Pure JSON inspection helpers shared by HF `tokenizer.json` pre-tokenizer parsers.
const std = @import("std");

/// Exact OpenAI `o200k_base` / Muse-Glimmer-1.5 Split pre-tokenizer regex pattern.
pub const o200k_regex =
    \\[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
;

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

fn isO200kSplitNode(node: std.json.Value) bool {
    if (node != .object) return false;
    const rx = splitRegexOf(node) orelse return false;
    const behavior = node.object.get("behavior") orelse return false;
    const invert = node.object.get("invert") orelse return false;
    if (behavior != .string or !std.mem.eql(u8, behavior.string, "Isolated")) return false;
    if (invert != .bool or invert.bool) return false;
    return std.mem.eql(u8, rx, o200k_regex);
}

/// Returns true when a Hugging Face `tokenizer.json` `pre_tokenizer` specifies the
/// o200k Unicode Split regex (either standalone `Split` or `Sequence([Split, ByteLevel(use_regex=false)])`).
pub fn isO200kPreTokenizer(pre_tokenizer: std.json.Value) bool {
    if (pre_tokenizer != .object) return false;
    const ty = pre_tokenizer.object.get("type") orelse return false;
    if (ty != .string) return false;
    if (std.mem.eql(u8, ty.string, "Split")) return isO200kSplitNode(pre_tokenizer);
    if (!std.mem.eql(u8, ty.string, "Sequence")) return false;
    const list = pre_tokenizer.object.get("pretokenizers") orelse return false;
    if (list != .array or list.array.items.len != 2) return false;
    if (!isO200kSplitNode(list.array.items[0])) return false;
    const byte_level = list.array.items[1];
    if (byte_level != .object) return false;
    const bl_ty = byte_level.object.get("type") orelse return false;
    if (bl_ty != .string or !std.mem.eql(u8, bl_ty.string, "ByteLevel")) return false;
    const ur = byte_level.object.get("use_regex") orelse return false;
    if (ur != .bool or ur.bool) return false;
    if (byte_level.object.get("add_prefix_space")) |aps| if (aps != .bool or aps.bool) return false;
    return true;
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

test "pretok_json: isO200kPreTokenizer matches o200k Split and Sequence(Split, ByteLevel) only" {
    const a = testing.allocator;
    const seq_json = try std.fmt.allocPrint(
        a,
        "{{\"type\":\"Sequence\",\"pretokenizers\":[{{\"type\":\"Split\",\"pattern\":{{\"Regex\":{f}}},\"behavior\":\"Isolated\",\"invert\":false}},{{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}}]}}",
        .{std.json.fmt(o200k_regex, .{})},
    );
    defer a.free(seq_json);
    const seq = try std.json.parseFromSlice(std.json.Value, a, seq_json, .{});
    defer seq.deinit();
    try testing.expect(isO200kPreTokenizer(seq.value));

    const split_json = try std.fmt.allocPrint(
        a,
        "{{\"type\":\"Split\",\"pattern\":{{\"Regex\":{f}}},\"behavior\":\"Isolated\",\"invert\":false}}",
        .{std.json.fmt(o200k_regex, .{})},
    );
    defer a.free(split_json);
    const split = try std.json.parseFromSlice(std.json.Value, a, split_json, .{});
    defer split.deinit();
    try testing.expect(isO200kPreTokenizer(split.value));

    const not_o200k = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"\\\\p{N}{1,3}\"},\"behavior\":\"Isolated\",\"invert\":false}", .{});
    defer not_o200k.deinit();
    try testing.expect(!isO200kPreTokenizer(not_o200k.value));

    // Reject GPT-2 / Qwen / Llama pre-tokenizers and ByteLevel configurations that re-run regex or add prefix spaces.
    const rx_json = try std.fmt.allocPrint(a, "{f}", .{std.json.fmt(o200k_regex, .{})});
    defer a.free(rx_json);
    const bad_seqs = [_][]const u8{
        "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":true}",
        "{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":@RX@},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":true}]}",
        "{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":@RX@},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false}]}",
        "{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":@RX@},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"use_regex\":false}]}",
        "{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":@RX@},\"behavior\":\"Removed\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false}]}",
    };
    for (bad_seqs) |tmpl| {
        const raw = try std.mem.replaceOwned(u8, a, tmpl, "@RX@", rx_json);
        defer a.free(raw);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer parsed.deinit();
        try testing.expect(!isO200kPreTokenizer(parsed.value));
    }
}
