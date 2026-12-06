//! Unlimited-SVG (`baidu/Unlimited-SVG`) MLX-free chat face (`arch/registry.zig` reads it).
//!
//! The checkpoint ships `model_type: "deepseek_vl_v2"` with `use_mla: false`, `vision_config.model_name: "deeplip_b_l"`,
//! and `architectures: ["UnlimitedSVGForCausalLM", "DeepseekOCRForCausalLM"]`, and NO `chat_template` in
//! `tokenizer_config.json`. We claim it via a composite JSON predicate so standard MLA `deepseek_vl_v2` checkpoints
//! are never misrouted, and pin the plain prompt format `[BOS] <image> SVG:` with `<image>` deduplication so
//! Baidu's `infer_vllm.py` (`[{"type":"image_url",...}, {"type":"text","text":"<image> SVG:"}]`) works drop-in.
const std = @import("std");
const arch_chat = @import("../arch/chat.zig");
const pretok = @import("../text/tokenizer_deepseek.zig");

pub const model_types = [_][]const u8{"unlimited_svg"};
pub const config_types = model_types;

pub const image_atom = "<image>";

pub const pretokenizer = pretok.face;

/// Pinned plain prompt template:
/// - Deduplicates a redundant `<image>` when a client like Baidu's `infer_vllm.py` sends both an
///   `image_url` part and `"<image> SVG:"` in the text part.
/// - Defaults empty/image-only user text to `"<image> SVG:"`.
pub const pinned_template =
    \\{{- bos_token -}}{%- for m in messages -%}
    \\{%- if m.role == 'user' -%}
    \\{%- set tail = m.content.replace('<image>', '').strip() -%}
    \\{%- if tail == '' or tail == 'SVG:' -%}<image> SVG:{%- else -%}<image> {{ tail }}{%- endif -%}
    \\{%- endif -%}
    \\{%- endfor -%}
;

pub const pin: arch_chat.Pin = .{
    .template = pinned_template,
    .image_placeholder = image_atom,
};

/// Composite config.json predicate: claims `baidu/Unlimited-SVG` checkpoints (`model_type == "deepseek_vl_v2"`
/// with `use_mla == false`, `vision_config.model_name == "deeplip_b_l"`, and an Unlimited-SVG/DeepSeek-OCR
/// architecture entry), or an explicit `model_type == "unlimited_svg"`.
pub fn claimsConfigJson(root: std.json.ObjectMap) bool {
    const mt = root.get("model_type") orelse return false;
    if (mt != .string) return false;
    if (std.mem.eql(u8, mt.string, "unlimited_svg")) return true;
    if (!std.mem.eql(u8, mt.string, "deepseek_vl_v2")) return false;

    // Must explicitly disable MLA (standard DeepSeek-VL2 uses MLA).
    const use_mla = blk: {
        if (root.get("use_mla")) |v| if (v == .bool) break :blk v.bool;
        if (root.get("language_config")) |lc| if (lc == .object) {
            if (lc.object.get("use_mla")) |v| if (v == .bool) break :blk v.bool;
        };
        break :blk true;
    };
    if (use_mla) return false;

    // Must declare DeepEncoder (`vision_config.model_name == "deeplip_b_l"`).
    const vc = root.get("vision_config") orelse return false;
    if (vc != .object) return false;
    const vname = vc.object.get("model_name") orelse return false;
    if (vname != .string or !std.mem.eql(u8, vname.string, "deeplip_b_l")) return false;

    // Must carry UnlimitedSVGForCausalLM or DeepseekOCRForCausalLM in `architectures`.
    const archs = root.get("architectures") orelse return false;
    if (archs != .array) return false;
    for (archs.array.items) |item| {
        if (item == .string and (std.mem.eql(u8, item.string, "UnlimitedSVGForCausalLM") or
            std.mem.eql(u8, item.string, "DeepseekOCRForCausalLM")))
        {
            return true;
        }
    }
    return false;
}

/// Validates single-turn image-to-SVG invariants for OpenAI `/v1/chat/completions` requests
/// targeting `Unlimited-SVG`. Returns a human-readable 400 error message when violated, or null when valid.
pub fn validateChatRequest(
    messages: anytype,
    has_tools: bool,
    has_json_schema: bool,
) ?[]const u8 {
    if (has_tools) return "Unlimited-SVG is a single-turn image-to-SVG model and does not support tool calling.";
    if (has_json_schema) return "Unlimited-SVG outputs SVG XML and does not support JSON response_format schemas.";
    var user_turns: usize = 0;
    var total_images: usize = 0;
    for (messages) |m| {
        if (std.mem.eql(u8, m.role, "assistant") or std.mem.eql(u8, m.role, "tool")) {
            return "Unlimited-SVG is single-turn only and does not support multi-turn chat history.";
        }
        if (std.mem.eql(u8, m.role, "user")) user_turns += 1;
        if (m.videos != null and m.videos.?.len > 0) {
            return "Unlimited-SVG accepts a single image and does not support video inputs.";
        }
        if (m.audio != null and m.audio.?.len > 0) {
            return "Unlimited-SVG accepts a single image and does not support audio inputs.";
        }
        if (m.images) |imgs| total_images += imgs.len;
    }
    if (user_turns != 1) return "Unlimited-SVG requires exactly one user message containing one image.";
    if (total_images != 1) return "Unlimited-SVG requires exactly one image per request.";
    return null;
}

test "claimsConfigJson matches Unlimited-SVG and rejects MLA deepseek_vl_v2" {
    const a = std.testing.allocator;
    const good_json =
        \\{"model_type":"deepseek_vl_v2","architectures":["UnlimitedSVGForCausalLM","DeepseekOCRForCausalLM"],"use_mla":false,"vision_config":{"model_name":"deeplip_b_l"}}
    ;
    var p1 = try std.json.parseFromSlice(std.json.Value, a, good_json, .{});
    defer p1.deinit();
    try std.testing.expect(claimsConfigJson(p1.value.object));

    const mla_json =
        \\{"model_type":"deepseek_vl_v2","architectures":["DeepseekVLV2ForCausalLM"],"use_mla":true,"vision_config":{"model_name":"siglip"}}
    ;
    var p2 = try std.json.parseFromSlice(std.json.Value, a, mla_json, .{});
    defer p2.deinit();
    try std.testing.expect(!claimsConfigJson(p2.value.object));
}

test "pinned template deduplicates Baidu infer_vllm.py <image> and defaults empty user text" {
    const chat = @import("../chat.zig");
    const a = std.testing.allocator;
    var cfg = chat.ChatConfig{
        .chat_template = pinned_template,
        .image_placeholder = image_atom,
        .bos_token = "<\xef\xbd\x9cbegin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>",
        .eos_token = "<\xef\xbd\x9cend\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>",
        .add_bos_token = true,
        .allocator = a,
        .model_type = "unlimited_svg",
    };
    try cfg.compile();
    defer cfg.dropCompiled();

    const want = "<\xef\xbd\x9cbegin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c><image> SVG:";

    // Case 1: Baidu infer_vllm.py sends image at offset 0 + text "<image> SVG:"
    const parts = [_]chat.MediaPart{.{ .at = 0, .kind = .image }};
    const m1 = [_]chat.Message{.{ .role = "user", .content = "<image> SVG:", .media_parts = &parts }};
    const r1 = try chat.renderChatTemplate(a, &m1, &cfg, null, null, false, null, false);
    defer a.free(r1);
    try std.testing.expectEqualStrings(want, r1);

    // Case 2: Image-only user message defaults to "<image> SVG:"
    const m2 = [_]chat.Message{.{ .role = "user", .content = "", .media_parts = &parts }};
    const r2 = try chat.renderChatTemplate(a, &m2, &cfg, null, null, false, null, false);
    defer a.free(r2);
    try std.testing.expectEqualStrings(want, r2);

    // Case 3: Image + clean text " SVG:"
    const m3 = [_]chat.Message{.{ .role = "user", .content = " SVG:", .media_parts = &parts }};
    const r3 = try chat.renderChatTemplate(a, &m3, &cfg, null, null, false, null, false);
    defer a.free(r3);
    try std.testing.expectEqualStrings(want, r3);
}
