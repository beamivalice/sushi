//! Pure runtime-free architecture metadata: `Tag`, registered names, model types, gate rank,
//! guest eligibility, and seam terms. Imports ONLY `std` and `build_options` — NEVER any
//! runtime `src/<arch>/arch.zig`, chat face, or metallib module.
//!
//! Dropping an architecture deletes `src/<arch>/` and its `// arch:<name>` lines here, in
//! `src/arch/registry.zig`, and in `src/arch/metallib_registry.zig` (`tests/test_arch_drop.sh`).
const std = @import("std");
const opts = @import("build_options");

pub const ExpertSource = enum { none, language_model_banks, flat_banks, individual_source, mxfp4_w123, fused_banks, split_bf16_banks, mxfp4_w12 };

pub const archs = struct {
    pub const dsv41 = struct { pub const name = "dsv41"; pub const default_arch = false; pub const has_drafter = true; pub const effort_sections = [_][]const u8{"deepseek_v41"}; pub const guest = true; pub const seam_terms = [_][]const u8{}; pub const model_types = [_][]const u8{"deepseek_v41"}; pub const config_types = [_][]const u8{"deepseek_v41"}; pub const infer_keys = [_][]const u8{}; pub const media_mode = "dsv41"; pub const pretok_style: ?[]const u8 = "deepseek"; pub const product = "DeepSeek-V4.1-Flash"; pub const published = true; pub const pack_short_names = [_][]const u8{"deepseek-v4.1-flash"}; pub const streamed_mtp_phrase: ?[]const u8 = "DeepSeek-V4.1-Flash"; pub const expert_source: ExpertSource = .mxfp4_w123; pub const streams_rate_groups = true; pub const gate_rank: u8 = 1; pub const has_metallib = true; }; // arch:dsv41
    pub const qwen4 = struct { pub const name = "qwen4"; pub const default_arch = true; pub const has_drafter = true; pub const effort_sections = [_][]const u8{ "qwen4_exp", "qwen4_moe" }; pub const guest = true; pub const seam_terms = [_][]const u8{ "qsa", "gdn", "ple", "compiled_hc" }; pub const model_types = [_][]const u8{ "qwen4_exp", "qwen4_moe" }; pub const config_types = [_][]const u8{ "qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text" }; pub const infer_keys = [_][]const u8{}; pub const media_mode = "qwen"; pub const pretok_style: ?[]const u8 = null; pub const product = "Qwen3.8-Flash-Next"; pub const published = true; pub const pack_short_names = [_][]const u8{ "qwen3.8-flash-next", "qwen4-35b-a3b" }; pub const streamed_mtp_phrase: ?[]const u8 = "a Sushi EXL3 Qwen3.8-Flash-Next pack"; pub const expert_source: ExpertSource = .language_model_banks; pub const streams_rate_groups = true; pub const gate_rank: u8 = 0; pub const has_metallib = true; }; // arch:qwen4
    pub const step5 = struct { pub const name = "step5"; pub const default_arch = false; pub const has_drafter = true; pub const effort_sections = [_][]const u8{"step5_vl"}; pub const guest = false; pub const seam_terms = [_][]const u8{}; pub const model_types = [_][]const u8{"step5_vl"}; pub const config_types = [_][]const u8{ "step5_vl", "step5" }; pub const infer_keys = [_][]const u8{}; pub const media_mode = "step5"; pub const pretok_style: ?[]const u8 = "deepseek"; pub const product = "Step-5"; pub const published = false; pub const pack_short_names = [_][]const u8{}; pub const streamed_mtp_phrase: ?[]const u8 = "a Step-5 pack that ships MTP"; pub const expert_source: ExpertSource = .split_bf16_banks; pub const streams_rate_groups = true; pub const gate_rank: u8 = 2; pub const has_metallib = true; }; // arch:step5
    pub const mistral5 = struct { pub const name = "mistral5"; pub const default_arch = false; pub const has_drafter = true; pub const effort_sections = [_][]const u8{"mistral5"}; pub const guest = true; pub const seam_terms = [_][]const u8{}; pub const model_types = [_][]const u8{ "mistral5", "mistral_large5" }; pub const config_types = [_][]const u8{ "mistral5", "mistral_large5" }; pub const infer_keys = [_][]const u8{ "hybrid_layer_pattern", "gdp" }; pub const media_mode = "mistral5"; pub const pretok_style: ?[]const u8 = null; pub const product = "Mistral 5"; pub const published = false; pub const pack_short_names = [_][]const u8{}; pub const streamed_mtp_phrase: ?[]const u8 = "a Mistral 5 pack that ships MTP"; pub const expert_source: ExpertSource = .mxfp4_w12; pub const streams_rate_groups = false; pub const gate_rank: u8 = 3; pub const has_metallib = true; }; // arch:mistral5
    pub const glimmer = struct { pub const name = "glimmer"; pub const default_arch = false; pub const has_drafter = false; pub const effort_sections = [_][]const u8{"glimmer"}; pub const guest = true; pub const seam_terms = [_][]const u8{}; pub const model_types = [_][]const u8{ "muse_glimmer", "muse_glimmer_text" }; pub const config_types = [_][]const u8{ "muse_glimmer", "muse_glimmer_text" }; pub const infer_keys = [_][]const u8{}; pub const media_mode = "glimmer"; pub const pretok_style: ?[]const u8 = "o200k"; pub const product = "Muse-Glimmer-1.5"; pub const published = false; pub const pack_short_names = [_][]const u8{"glimmer-1.5"}; pub const streamed_mtp_phrase: ?[]const u8 = null; pub const expert_source: ExpertSource = .none; pub const streams_rate_groups = false; pub const gate_rank: u8 = 4; pub const has_metallib = true; }; // arch:glimmer
};

const all_names = blk: {
    const decls = std.meta.declarations(archs);
    var out: [decls.len][:0]const u8 = undefined;
    for (decls, &out) |d, *name| name.* = @field(archs, d).name;
    break :blk out;
};

/// Every registered arch's name, built or not.
pub const registered_names: []const [:0]const u8 = &all_names;

/// Every registered arch's `seam_terms`, built or not.
pub const registered_seam_terms: []const []const u8 = blk: {
    var out: []const []const u8 = &.{};
    for (std.meta.declarations(archs)) |d| for (@field(archs, d).seam_terms) |term| {
        out = out ++ &[_][]const u8{term};
    };
    break :blk out;
};

pub fn selected(wanted: []const []const u8, name: []const u8) bool {
    if (wanted.len == 0) return true;
    for (wanted) |w| if (std.mem.eql(u8, w, name)) return true;
    return false;
}

fn registered(name: []const u8) bool {
    for (all_names) |n| if (std.mem.eql(u8, n, name)) return true;
    return false;
}

pub const enabled = blk: {
    const wanted: []const []const u8 = if (@hasDecl(opts, "archs")) opts.archs else &.{};
    for (wanted) |w| if (!registered(w))
        @compileError("-Darchs names \"" ++ w ++ "\", which src/arch/meta.zig does not register");
    var buf: [all_names.len][:0]const u8 = undefined;
    var n: usize = 0;
    for (all_names) |name| if (selected(wanted, name)) {
        buf[n] = name;
        n += 1;
    };
    if (n == 0) @compileError("-Darchs leaves no architecture to build");
    const out = buf[0..n].*;
    break :blk out;
};

pub const Tag = blk: {
    var names: [enabled.len][]const u8 = undefined;
    var values: [enabled.len]u8 = undefined;
    for (enabled, &names, &values, 0..) |name, *n, *value, i| {
        n.* = name;
        value.* = i;
    }
    break :blk @Enum(u8, .exhaustive, &names, &values);
};

/// The default arch tag when selected in `-Darchs`, or null if excluded/dropped.
pub const default: ?Tag = blk: {
    for (enabled, 0..) |name, i| {
        if (@field(archs, name).default_arch) break :blk @enumFromInt(i);
    }
    break :blk null;
};

/// Whether `name` is enabled in `-Darchs`.
pub fn has(comptime name: []const u8) bool {
    return @hasField(Tag, name);
}

/// Whether `name` is enabled and ships a speculative drafter head (pure comptime).
pub fn hasDrafter(comptime name: []const u8) bool {
    if (!@hasField(Tag, name)) return false;
    return @field(archs, name).has_drafter;
}

/// Whether an enabled arch declares an effort table for `section` (pure comptime).
pub fn hasEffortSection(section: []const u8) bool {
    inline for (enabled) |name| {
        for (@field(archs, name).effort_sections) |s| {
            if (std.mem.eql(u8, s, section)) return true;
        }
    }
    return false;
}

/// Where the arch gate lists the arch: the `gate_rank` of its metadata line.
pub fn gateRank(comptime tag: Tag) u8 {
    return @field(archs, @tagName(tag)).gate_rank;
}

/// Whether `tag` ships a Sushi Cooler precompiled kernel catalog (`src/<arch>/metallib.zig`).
pub fn hasMetallib(comptime tag: Tag) bool {
    return @field(archs, @tagName(tag)).has_metallib;
}

/// The model types `tag`'s metadata line names.
pub fn lineModelTypes(comptime tag: Tag) []const []const u8 {
    return &@field(archs, @tagName(tag)).model_types;
}

pub fn ofModelType(model_type: []const u8) ?Tag {
    inline for (comptime std.meta.tags(Tag)) |t| {
        for (lineModelTypes(t)) |m| if (std.mem.eql(u8, m, model_type)) return t;
    }
    return null;
}

pub const served_model_types: []const []const u8 = blk: {
    var out: []const []const u8 = &.{};
    for (std.meta.tags(Tag)) |t| for (lineModelTypes(t)) |m| {
        out = out ++ &[_][]const u8{m};
    };
    break :blk out;
};

/// The model types of the built archs marked `guest`, in `gate_rank` order: what the engine dylib's `probe` accepts.
pub const guest_model_types: []const []const u8 = blk: {
    var out: []const []const u8 = &.{};
    for (0..all_names.len) |rank| for (std.meta.tags(Tag)) |t| {
        if (gateRank(t) == rank and @field(archs, @tagName(t)).guest) for (lineModelTypes(t)) |m| {
            out = out ++ &[_][]const u8{m};
        };
    };
    break :blk out;
};

/// Every registered arch's model types, enabled or not, in the order the arch gate's refusal lists them (`gate_rank`).
pub const registered_model_types: []const []const u8 = blk: {
    const decls = std.meta.declarations(archs);
    var order: [decls.len]type = undefined;
    for (decls, &order) |d, *a| a.* = @field(archs, d);
    for (1..order.len) |i| {
        var j = i;
        while (j > 0 and order[j].gate_rank < order[j - 1].gate_rank) : (j -= 1) {
            const a = order[j];
            order[j] = order[j - 1];
            order[j - 1] = a;
        }
    }
    var out: []const []const u8 = &.{};
    for (order) |a| for (a.model_types) |m| {
        out = out ++ &[_][]const u8{m};
    };
    break :blk out;
};

/// The config model_types `tag`'s metadata line names (including text-only twins).
pub fn lineConfigTypes(comptime tag: Tag) []const []const u8 {
    return &@field(archs, @tagName(tag)).config_types;
}

/// Runtime lookup of `tag`'s primary `model_types` slice.
pub fn modelTypesOfTag(tag: Tag) []const []const u8 {
    return switch (tag) {
        inline else => |t| lineModelTypes(t),
    };
}

/// First `model_type` served by the arch named `name`, or null when not built.
pub fn modelTypeOf(comptime name: []const u8) ?[]const u8 {
    if (comptime !@hasField(Tag, name)) return null;
    return lineModelTypes(@field(Tag, name))[0];
}

/// Resolves `model_type` against `model_types` and `config_types` of every enabled arch.
pub fn ofConfigType(model_type: []const u8) ?Tag {
    inline for (comptime std.meta.tags(Tag)) |t| {
        for (lineConfigTypes(t)) |m| if (std.mem.eql(u8, m, model_type)) return t;
    }
    return null;
}

/// Vision image-processor mode enum derived purely from enabled arch metadata.
pub const Mode = blk: {
    const tags = std.meta.tags(Tag);
    var names: [tags.len + 1][]const u8 = undefined;
    var values: [tags.len + 1]u8 = undefined;
    names[0] = "none";
    values[0] = 0;
    for (tags, 1..) |t, i| {
        names[i] = @field(archs, @tagName(t)).media_mode;
        values[i] = i;
    }
    break :blk @Enum(u8, .exhaustive, &names, &values);
};

/// The media processor mode for `tag`.
pub fn mediaModeOf(tag: Tag) Mode {
    return switch (tag) {
        inline else => |t| @field(Mode, @field(archs, @tagName(t)).media_mode),
    };
}

/// The mode a processor goes by when an enabled arch declares it; null when the build left that arch out.
pub fn modeNamed(comptime name: []const u8) ?Mode {
    return if (@hasField(Mode, name)) @field(Mode, name) else null;
}

fn hasName(names: []const []const u8, name: []const u8) bool {
    for (names) |n| if (std.mem.eql(u8, n, name)) return true;
    return false;
}

/// Pre-tokenizer grammar styles: `gpt2` and `o200k` plus every unique `pretok_style` declared by enabled archs.
pub const PretokStyle = blk: {
    var names: []const []const u8 = &.{ "gpt2", "o200k" };
    for (std.meta.tags(Tag)) |t| {
        if (@field(archs, @tagName(t)).pretok_style) |s| {
            if (!hasName(names, s)) names = names ++ &[_][]const u8{s};
        }
    }
    var values: [names.len]u8 = undefined;
    for (&values, 0..) |*v, i| v.* = i;
    break :blk @Enum(u8, .exhaustive, names, &values);
};

/// Pre-tokenizer style declared by `tag`, or null when the arch uses the shared `gpt2` rules.
pub fn pretokStyleOfTag(tag: Tag) ?PretokStyle {
    return switch (tag) {
        inline else => |t| if (@field(archs, @tagName(t)).pretok_style) |s| @field(PretokStyle, s) else null,
    };
}

/// The enabled archs in `gate_rank` order.
pub const gate_order = blk: {
    const tags = std.meta.tags(Tag);
    var order: [tags.len]Tag = undefined;
    for (tags, 0..) |t, i| order[i] = t;
    for (1..order.len) |i| {
        var j = i;
        while (j > 0 and gateRank(order[j]) < gateRank(order[j - 1])) : (j -= 1) {
            const a = order[j];
            order[j] = order[j - 1];
            order[j - 1] = a;
        }
    }
    break :blk order;
};

/// The names the arch gate's refusal lists: the enabled archs, in `gate_rank` order.
pub const gate_text = blk: {
    var text: []const u8 = "";
    for (registered_model_types) |t| {
        if (ofModelType(t) != null) text = text ++ (if (text.len > 0) ", " else "") ++ t;
    }
    break :blk text;
};

/// "qwen4_exp (Qwen3.8-Flash-Next), ...": what a build loads, for the load refusal.
pub const served_list = blk: {
    var text: []const u8 = "";
    for (gate_order, 0..) |t, i| {
        const sep = if (i == 0) "" else if (gate_order.len == 2) " and " else if (i + 1 == gate_order.len) ", and " else ", ";
        const a = @field(archs, @tagName(t));
        text = text ++ sep ++ a.model_types[0] ++ " (" ++ a.product ++ ")";
    }
    break :blk text;
};

/// "qwen4_exp, deepseek_v41 or step5_vl": types a refusal names where it asks for a supported checkpoint.
pub const served_types_or = blk: {
    var text: []const u8 = "";
    for (gate_order, 0..) |t, i| {
        const sep = if (i == 0) "" else if (i + 1 == gate_order.len) " or " else ", ";
        text = text ++ sep ++ @field(archs, @tagName(t)).model_types[0];
    }
    break :blk text;
};

/// Unique short-name families of every enabled arch's published packs, in gate order.
pub const pull_short_names = blk: {
    var out: []const u8 = "";
    for (gate_order) |t| {
        for (@field(archs, @tagName(t)).pack_short_names) |name| {
            if (out.len > 0) out = out ++ ", ";
            out = out ++ name ++ "[:tag]";
        }
    }
    break :blk out;
};

/// What the load refusal says a streamed MTP head needs.
pub const mtp_unsupported = blk: {
    var text: []const u8 = "MTP under expert streaming needs --mtp on ";
    var first = true;
    for (gate_order) |t| {
        if (@field(archs, @tagName(t)).streamed_mtp_phrase) |phrase| {
            text = text ++ (if (first) "" else " or ") ++ phrase;
            first = false;
        }
    }
    break :blk text;
};

/// Whether `t` declares published packs.
pub fn isPublished(comptime t: Tag) bool {
    return @field(archs, @tagName(t)).published;
}

/// Expert-streaming source convention declared by `model_type` (`.none` when not a served streaming arch).
pub fn expertSourceOfModelType(model_type: []const u8) ExpertSource {
    const tag = ofModelType(model_type) orelse return .none;
    return switch (tag) {
        inline else => |t| @field(archs, @tagName(t)).expert_source,
    };
}

/// Whether `model_type` (among built archs) streams EXL3 rate groups.
pub fn streamsRateGroupsOfModelType(model_type: []const u8) bool {
    const tag = ofModelType(model_type) orelse return false;
    return switch (tag) {
        inline else => |t| @field(archs, @tagName(t)).streams_rate_groups,
    };
}

/// Required top-level JSON keys that identify an arch's consolidated `params.json` when `"model_type"` is omitted.
pub const InferRule = struct {
    arch: []const u8,
    model_type: []const u8,
    keys: []const []const u8,
};

pub const infer_rules: []const InferRule = blk: {
    var out: []const InferRule = &.{};
    for (std.meta.declarations(archs)) |d| {
        const A = @field(archs, d);
        if (A.infer_keys.len > 0) {
            out = out ++ &[_]InferRule{.{
                .arch = A.name,
                .model_type = A.model_types[0],
                .keys = &A.infer_keys,
            }};
        }
    }
    break :blk out;
};
