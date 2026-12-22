const std = @import("std");
const builtin = @import("builtin");
const shared_cell = @import("shared_cell.zig");
const media_mode = @import("arch/chat.zig");
const effort_mod = @import("effort.zig");
const arch_chat = @import("arch/chat.zig");
const template_engine = @import("template/template.zig");
const tokenizer_mod = @import("text/tokenizer.zig");
const log = @import("log.zig");
const json_text = @import("text/json_text.zig");
const utf8_seq = @import("text/utf8_seq.zig");
const reply_tags = @import("reply_tags.zig");
const tool_syntax = @import("tool_syntax.zig");

const Tokenizer = tokenizer_mod.Tokenizer;
const think_tags = @import("think_tags.zig");

pub const ToolCall = struct {
    id: []const u8,
    name: []const u8,
    arguments: []const u8, // JSON string
};

/// Client-requested image detail level (`image_url.detail` / `input_image.detail`).
pub const ImageDetail = enum { auto, low, high };

/// Raw image pixel data for vision encoder (float32, CHW format).
pub const ImageData = struct {
    pixels: []const u8, // merge-order patches [N*1536*4] for a patch-grid tower.
    width: u32,
    height: u32,
    // Full patch grid (h=resized_H/patch, w=resized_W/patch): `pixels` holds the
    // processor's merge-order pixel_values. Every served processor plans one.
    grid_h: u32 = 0,
    grid_w: u32 = 0,
    /// `pixels` is still the encoded file (JPEG/PNG/WebP) and `width`/`height`/`grid_*` are the plan the
    /// processor will reach; the tower's turn decodes it, so a request holds the compressed bytes only.
    undecoded: bool = false,
    /// Client-requested detail level (`"low"` skips Step-5 local sub-crops; `"high"` / `"auto"` use full tiling).
    detail: ImageDetail = .auto,
};

/// Per-request image preprocessing selector, derived from the loaded model's
/// config. Threaded into `parseImageUrlContent`/`decodeImageToPixels` so decode
/// stays race-safe (no global state) under `--max-concurrent ≥ 2`.
pub const VisionPreproc = struct {
    /// Which processor produced `ImageData.pixels`: `none` when no enabled arch claims the config, else one of the
    /// patch-grid towers (each with its own resize + patch order).
    mode: media_mode.Mode = .none,
    patch: u32 = 16,
    tps: u32 = 2,
    merge: u32 = 2,
    min_pixels: u32 = 0,
    max_pixels: u32 = 0,
    /// Resize cap and floor are on MERGED tokens rather than raw pixels when non-zero.
    max_tokens: u32 = 0,
    max_video_tokens: u32 = 0,
    min_tokens: u32 = 0,
    /// dsv41: an image wider than this many heights is stretched into the capped canvas (0 = no cap).
    max_wh_ratio: u32 = 0,
};

/// Raw mono 16 kHz audio samples for a unified audio embedder.
/// Bytes are little-endian float32 PCM; an encoder frames them into 640-sample
/// tokens (40 ms @ 16 kHz) and projects each straight into language-model space.
pub const AudioData = struct {
    samples: []const u8, // Raw float32-LE bytes (n_samples * 4)
};

/// Qwen3-VL video: pre-patchified pixel_values for ALL `grid_t` temporal-patch
/// groups, concatenated (see `vision_common.buildPixelValuesVideo` /
/// `QwenVision.forwardVideo`) — the video-equivalent of `ImageData.pixels`'s
/// Qwen merge-order layout. `grid_t` is a TEMPORAL PATCH count (raw sampled
/// frames grouped `tps`-at-a-time), not a raw frame count; `grid_h`/`grid_w`
/// are the shared per-frame patch grid every frame in the video was resized to.
pub const VideoData = struct {
    pixels: []const u8, // merge-order patches [grid_t*(grid_h*grid_w)*feat*4]
    grid_t: u32,
    grid_h: u32,
    grid_w: u32,
    /// Rate of the pre-sampled input frames. GLM uses it for frame timestamps.
    fps: f64 = 24,
};

/// Every role a chat or Responses request may give a message; `canonicalRole` reads each as a template role.
pub const request_roles = [_][]const u8{ "system", "developer", "user", "assistant", "tool", "function" };

/// The roles `/v1/chat/completions` reads besides `request_roles`: DeepSeek-V4.1's standing reminder, whose turn only
/// the arch declaring `reminder_role` renders; every other arch refuses the role at the render, by name.
pub const chat_roles = request_roles ++ [_][]const u8{"latest_reminder"};

/// The six quick instructions an encoder writes as a token of their own (a message's `task`), read by
/// `request_fields` on the surfaces that take the field. Only the arch declaring `tasks` renders one; every other arch
/// refuses the field at the render, by name (`ChatTaskUnsupported`).
pub const task_names = arch_chat.task_names;

/// The roles every template is rendered with: readers spell a request's role through `canonicalRole` into one of them.
pub const template_roles = [_][]const u8{ "system", "user", "assistant", "tool" };

pub fn isTemplateRole(role: []const u8) bool {
    for (template_roles) |r| if (std.mem.eql(u8, role, r)) return true;
    return false;
}

/// The role a template knows `role` by: OpenAI's `developer` (reasoning models; no served template tells it from
/// `system`) is the system turn and its older `function` result a tool's.
pub fn canonicalRole(role: []const u8) []const u8 {
    if (std.mem.eql(u8, role, "developer")) return "system";
    if (std.mem.eql(u8, role, "function")) return "tool";
    return role;
}

/// A request's messages in the order its model's encoder renders them in (`arch_chat.orderMessages`): every surface
/// calls it where it has read them.
pub fn orderMessages(model_type: []const u8, messages: []Message) void {
    arch_chat.orderMessages(model_type, messages);
}

/// Fold every `system` message past index 0 into the leading one (created
/// when absent). Qwen3.8's template raises on a system turn that is not first
/// and the raise is a silent generic fallback; MiMo's renders it in place.
/// Returns the joined buffer the caller owns, null when nothing moved.
pub fn foldSystemMessages(allocator: std.mem.Allocator, messages: *std.ArrayList(Message)) !?[]const u8 {
    if (messages.items.len <= 1) return null;
    const lead_is_system = std.mem.eql(u8, messages.items[0].role, "system");
    var extra: usize = 0;
    var joined_len: usize = if (lead_is_system) messages.items[0].content.len else 0;
    for (messages.items[1..]) |m| {
        if (std.mem.eql(u8, m.role, "system")) {
            extra += 1;
            if (joined_len > 0) joined_len += 2;
            joined_len += m.content.len;
        }
    }
    if (extra == 0) return null;

    const text = try allocator.alloc(u8, joined_len);
    var pos: usize = 0;
    if (lead_is_system) {
        @memcpy(text[0..messages.items[0].content.len], messages.items[0].content);
        pos = messages.items[0].content.len;
    }

    const items = messages.items;
    var dst: usize = if (lead_is_system) 1 else 0;
    const start: usize = if (lead_is_system) 1 else 0;
    for (items[start..]) |m| {
        if (std.mem.eql(u8, m.role, "system")) {
            if (pos > 0) {
                @memcpy(text[pos..][0..2], "\n\n");
                pos += 2;
            }
            @memcpy(text[pos..][0..m.content.len], m.content);
            pos += m.content.len;
        } else {
            items[dst] = m;
            dst += 1;
        }
    }
    std.debug.assert(pos == joined_len);
    if (lead_is_system) {
        items[0].content = text;
        messages.items.len = dst;
    } else {
        // extra >= 1 guarantees dst <= old_len - 1, so items[1 .. dst + 1] stays within items[0..old_len].
        std.mem.copyBackwards(Message, items[1 .. dst + 1], items[0..dst]);
        items[0] = .{ .role = "system", .content = text };
        messages.items.len = dst + 1;
    }
    return text;
}

/// The most images one request may carry, counted across every message.
pub const MAX_REQUEST_IMAGES: usize = 1024;

/// Where one image or video sits in `Message.content`: the template renders
/// its placeholder at byte offset `at`. Parts of a kind consume the message's
/// `images` / `videos` in order.
pub const MediaPart = struct {
    at: usize,
    kind: Kind,

    pub const Kind = enum { image, video };
};

pub const PlacedMedia = struct {
    kind: MediaPart.Kind,
    start: usize,
    rows: usize,
    token_len: usize = 0,
};

pub const JoinedText = struct { text: []const u8, owned: bool };

/// The one rule every surface joins a message's text parts (and its reasoning parts) by: an empty part drops, the
/// rest join with '\n'. One part borrows its bytes (`owned=false`); 2+ allocate (`owned=true`, the caller frees).
///
/// Multiple text parts are real traffic: opencode plan mode appends its "Plan Mode - System Reminder" as a SECOND text
/// part on the user message, and last-wins here dropped the user's actual prompt (issue #195).
pub const TextJoin = struct {
    single: []const u8 = "",
    buf: std.ArrayList(u8) = .empty,
    n: usize = 0,

    pub fn add(self: *TextJoin, allocator: std.mem.Allocator, text: []const u8) !void {
        if (text.len == 0) return;
        self.n += 1;
        if (self.n == 1) {
            self.single = text;
            return;
        }
        if (self.n == 2) try self.buf.appendSlice(allocator, self.single);
        try self.buf.append(allocator, '\n');
        try self.buf.appendSlice(allocator, text);
    }

    /// The joined length so far: where a media part between text parts renders.
    pub fn len(self: *const TextJoin) usize {
        return if (self.n <= 1) self.single.len else self.buf.items.len;
    }

    pub fn finish(self: *TextJoin, allocator: std.mem.Allocator) !JoinedText {
        if (self.n <= 1) return .{ .text = self.single, .owned = false };
        return .{ .text = try self.buf.toOwnedSlice(allocator), .owned = true };
    }

    pub fn deinit(self: *TextJoin, allocator: std.mem.Allocator) void {
        self.buf.deinit(allocator);
    }
};

pub const Message = struct {
    role: []const u8,
    content: []const u8,
    tool_calls: ?[]const ToolCall = null,
    tool_call_id: ?[]const u8 = null,
    images: ?[]const ImageData = null, // Preprocessed image data for vision
    videos: ?[]const VideoData = null, // Preprocessed video data for vision
    audio: ?[]const AudioData = null, // Raw PCM for the unified audio embedder
    media_parts: ?[]const MediaPart = null,
    /// Reasoning the client round-trips on assistant HISTORY messages
    /// (`reasoning_content`/`reasoning` on chat completions, `thinking`
    /// blocks on /v1/messages). Templates that persist reasoning across
    /// turns read it; templates that strip history reasoning
    /// never reference the field and render unchanged.
    reasoning_content: ?[]const u8 = null,
    /// DeepSeek-V4.1's quick instruction (`action`, `query`, `authority`, ...): the template opens this message's
    /// transition with the instruction's own token instead of a plain assistant turn.
    task: ?[]const u8 = null,
    /// Who wrote each byte of `content` when the server put it together from its own text and the client's (the tool
    /// fallbacks); null when all of it is the role's.
    content_origins: ?[]const template_engine.Run = null,

    /// A message a client sent with nothing in it: no text, call, media or reasoning. Every surface's reader drops
    /// one, so a conversation renders the same prompt on each; a tool result is kept, empty or not, and so is a
    /// reminder turn, whose header is all it carries.
    pub fn carriesNothing(self: Message) bool {
        return self.content.len == 0 and self.tool_calls == null and self.images == null and self.videos == null and
            self.audio == null and self.reasoning_content == null and self.task == null and
            !std.mem.eql(u8, self.role, "tool") and !std.mem.eql(u8, self.role, "latest_reminder");
    }

    /// This message as `role`, its content `before ++ content ++ after`: every other field is carried, and its media
    /// moves with the text it sat in.
    pub fn derive(self: Message, arena: std.mem.Allocator, role: []const u8, before: []const template_engine.Str, after: []const template_engine.Str) !Message {
        var b: template_engine.Builder = .{};
        for (before) |p| try b.append(arena, p);
        const shift = b.bytes.items.len;
        try b.append(arena, contentSpans(self));
        for (after) |p| try b.append(arena, p);
        var out = self;
        out.role = role;
        out.content = b.bytes.items;
        out.content_origins = b.runs.items;
        if (self.media_parts) |parts| if (shift > 0) {
            const moved = try arena.alloc(MediaPart, parts.len);
            for (parts, moved) |p, *m| m.* = .{ .at = p.at + shift, .kind = p.kind };
            out.media_parts = moved;
        };
        return out;
    }
};

/// Only a template that reads `preserve_thinking` is handed the switch; `--preserve-thinking` and the per-model key do nothing elsewhere.
pub fn templateTakesPreserveThinking(chat_config: *const ChatConfig) bool {
    const p = chat_config.profile();
    return p.reads_preserve_thinking or p.reads_preserved_thinking;
}

/// Chat template configuration loaded from tokenizer_config.json.
pub const ChatConfig = struct {
    chat_template: []const u8,
    bos_token: ?[]const u8,
    eos_token: ?[]const u8,
    add_bos_token: bool,
    allocator: std.mem.Allocator,
    /// The template's `preserve_thinking`, resolved per request; null leaves it
    /// undefined, which Qwen3.8 reads as keeping every turn's thinking.
    preserve_thinking: ?bool = null,
    /// A template that reads `content` as a STRING (DeepSeek-V4.1): each image becomes this atom where it sits,
    /// joined to the text around it by blank lines, as the release's encoder renders image blocks.
    image_placeholder: ?[]const u8 = null,
    /// The checkpoint's `model_type` (config.json), owned when loaded: only that arch's face edits the template
    /// (`arch_chat.lateSystemTemplate`). Null edits nothing.
    model_type: ?[]const u8 = null,
    /// `chat_template` compiled, with the late-system form its arch edits in: set by `loadChatConfig`, so no
    /// request parses a template. Null on a config built by hand (a test), which compiles for each render.
    compiled: ?*Compiled = null,

    /// Compiles the template and its late-system form; a template that does not compile is
    /// `error.ChatTemplateInvalid`, logged with its line and column.
    pub fn compile(self: *ChatConfig) !void {
        return self.compileSaying(true);
    }

    fn compileSaying(self: *ChatConfig, say: bool) !void {
        self.dropCompiled();
        if (self.chat_template.len == 0) return;
        const c = try Compiled.init(self.allocator, self.chat_template, true, self.model_type);
        if (c.failure()) |f| {
            var buf: [1200]u8 = undefined;
            if (say) log.err("[load] chat template: {s}\n", .{f.describe(&buf)});
            c.deinit(self.allocator);
            return error.ChatTemplateInvalid;
        }
        self.compiled = c;
        c.turns_arena = std.heap.ArenaAllocator.init(self.allocator);
        c.turns = try assistantTurnRenders(c.turns_arena.?.allocator(), self);
        c.dialect = try probeCallDialect(self.allocator, self);
    }

    /// What the compiled template says about itself (`template/facts.zig`); a config with no template has none.
    /// A template never compiled, or swapped in after the compile, has no answer: empty facts would answer "no" to
    /// every question.
    pub fn compiledFacts(self: *const ChatConfig) error{TemplateNotCompiled}!*const Facts {
        if (self.compiled) |c| if (c.compiledFrom(self.chat_template)) return c.facts();
        return if (self.chat_template.len == 0) &no_facts else error.TemplateNotCompiled;
    }

    /// `compiledFacts`, for a config that is compiled by contract: every load compiles, a test calls `compile`.
    pub fn facts(self: *const ChatConfig) *const Facts {
        return self.compiledFacts() catch @panic("ChatConfig: a fact asked of a template never compiled; call compile()");
    }

    fn profile(self: *const ChatConfig) *const TemplateProfile {
        if (self.compiled) |c| if (c.compiledFrom(self.chat_template)) return &c.profile;
        if (self.chat_template.len == 0) return &empty_profile;
        @panic("ChatConfig: a fact asked of a template never compiled; call compile()");
    }

    /// What the template may print and where, for the reserved-token mask: null with no template, so suppression
    /// stays off.
    pub fn printedFacts(self: *const ChatConfig) ?tokenizer_mod.TemplatePrinting {
        if (self.chat_template.len == 0) return null;
        const turns = self.compiled.?.turns;
        return .{ .facts = self.facts(), .turns = turns.turns, .outside = turns.outside };
    }

    /// Frees what `compile` built, for a config built by hand whose other fields it does not own.
    pub fn dropCompiled(self: *ChatConfig) void {
        if (self.compiled) |c| c.deinit(self.allocator);
        self.compiled = null;
    }

    pub fn deinit(self: *ChatConfig) void {
        if (self.compiled) |c| c.deinit(self.allocator);
        self.allocator.free(self.chat_template);
        if (self.bos_token) |t| self.allocator.free(t);
        if (self.eos_token) |t| self.allocator.free(t);
        if (self.model_type) |t| self.allocator.free(t);
    }
};

/// A template ready to render, and the text it came from (the engine spy names a render by its text). A template
/// that does not compile keeps why, and every render of it fails with that.
const Tpl = struct {
    text: []const u8,
    tree: union(enum) { ok: template_engine.Template, bad: EngineFailure },
    at_load: bool,
    memo: *ProbeMemo,

    fn init(allocator: std.mem.Allocator, text: []const u8, at_load: bool) !Tpl {
        const memo = try allocator.create(ProbeMemo);
        errdefer allocator.destroy(memo);
        memo.* = .{ .gpa = allocator };
        var failure: EngineFailure = .{};
        const tree = template_engine.Template.compile(allocator, text, &failure.diag) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                failure.err = EngineFailure.Kind.fromError(e);
                return .{ .text = text, .tree = .{ .bad = failure }, .at_load = at_load, .memo = memo };
            },
        };
        return .{ .text = text, .tree = .{ .ok = tree }, .at_load = at_load, .memo = memo };
    }

    fn deinit(self: *Tpl) void {
        if (self.tree == .ok) self.tree.ok.deinit();
        const gpa = self.memo.gpa;
        self.memo.deinit();
        gpa.destroy(self.memo);
    }
};

/// The probes a request may run, each a fixed conversation rendered without a generation prompt.
const Probe = enum {
    tool_content,
    late_system,
    call,
    call_empty,
    answer,

    const tool_marker = "__sushi_tool_role_probe__";
    const answer_marker = "__sushi_answer_probe__";
    const late_marker = "__sushi_late_system_probe__";
    const call_tools = [_]ToolCall{.{ .id = "call_probe", .name = probe_name, .arguments = "{\"a\": \"v\"}" }};
    const call_empty_tools = [_]ToolCall{.{ .id = "call_probe", .name = probe_name, .arguments = "{}" }};

    fn messages(self: Probe) []const Message {
        return switch (self) {
            .tool_content => &.{.{ .role = "tool", .content = tool_marker }},
            .late_system => &.{ .{ .role = "user", .content = "u" }, .{ .role = "system", .content = late_marker }, .{ .role = "user", .content = "u" } },
            .call => &.{ .{ .role = "user", .content = "u" }, .{ .role = "assistant", .content = "", .tool_calls = &call_tools, .reasoning_content = "r" } },
            .call_empty => &.{ .{ .role = "user", .content = "u" }, .{ .role = "assistant", .content = "", .tool_calls = &call_empty_tools, .reasoning_content = "r" } },
            .answer => &.{ .{ .role = "user", .content = "u" }, .{ .role = "assistant", .content = answer_marker, .reasoning_content = "r" } },
        };
    }
};

/// One compiled template's probe renders, by probe and settings (`Settings.key`): nothing else moves a probe, so a
/// model renders each once. Bounded: a full memo starts over, so client-chosen effort words cannot grow it.
const ProbeMemo = struct {
    const cap = 256;
    const Entry = struct { probe: Probe, extra: []u8, rendered: ?[]u8 };
    gpa: std.mem.Allocator,
    mu: std.Io.Mutex = .init,
    entries: std.ArrayList(Entry) = .empty,

    fn lock(self: *ProbeMemo) std.Io {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        return io;
    }

    /// A copy of the memoized render (null inside when the probe failed), or null when not memoized.
    fn get(self: *ProbeMemo, allocator: std.mem.Allocator, probe: Probe, extra: []const u8) !??[]u8 {
        const io = self.lock();
        defer self.mu.unlock(io);
        for (self.entries.items) |e| if (e.probe == probe and std.mem.eql(u8, e.extra, extra)) {
            const r = e.rendered orelse return @as(?[]u8, null);
            return try allocator.dupe(u8, r);
        };
        return null;
    }

    fn put(self: *ProbeMemo, probe: Probe, extra: []const u8, rendered: ?[]const u8) !void {
        const io = self.lock();
        defer self.mu.unlock(io);
        for (self.entries.items) |e| if (e.probe == probe and std.mem.eql(u8, e.extra, extra)) return;
        if (self.entries.items.len == cap) self.clear();
        const owned_extra = try self.gpa.dupe(u8, extra);
        errdefer self.gpa.free(owned_extra);
        const owned = if (rendered) |r| try self.gpa.dupe(u8, r) else null;
        errdefer if (owned) |r| self.gpa.free(r);
        try self.entries.append(self.gpa, .{ .probe = probe, .extra = owned_extra, .rendered = owned });
    }

    fn clear(self: *ProbeMemo) void {
        for (self.entries.items) |e| {
            self.gpa.free(e.extra);
            if (e.rendered) |r| self.gpa.free(r);
        }
        self.entries.clearRetainingCapacity();
    }

    fn deinit(self: *ProbeMemo) void {
        self.clear();
        self.entries.deinit(self.gpa);
    }
};

/// Precomputed answers to `asks.*` over a compiled template's facts (`Compiled.init`), turning per-request scans
/// of `facts.emitted` (`asks.thinkOpener`, `Facts.emits`, etc.) into O(1) field reads.
const TemplateProfile = struct {
    const EffortDialect = enum {
        effort_words,
        scale_style,
        effort_off_ladder,
        effort_ladder,
        no_think_word,
        reasoning_header,
        model_settings_effort,
        default,
    };

    effort_dialect: EffortDialect = .default,
    scale_style: bool = false,
    reads_preserve_thinking: bool = false,
    reads_preserved_thinking: bool = false,
    reads_tools: bool = false,
    compares_tool: bool = false,
    reads_effort: bool = false,
    reads_enable_thinking: bool = false,
    supports_reasoning: bool = false,
    think_opener: ?[]const u8 = null,

    fn fromFacts(f: *const Facts) TemplateProfile {
        const scale_style = asks.thinkingMode(f);
        const effort_dialect: EffortDialect = if (asks.effortWords(f))
            .effort_words
        else if (scale_style)
            .scale_style
        else if (asks.effortOffLadder(f))
            .effort_off_ladder
        else if (asks.effortLadder(f))
            .effort_ladder
        else if (asks.noThinkWord(f))
            .no_think_word
        else if (asks.reasoningHeader(f))
            .reasoning_header
        else if (f.reads("reasoning_effort") and f.emits("[MODEL_SETTINGS]"))
            .model_settings_effort
        else
            .default;
        return .{
            .effort_dialect = effort_dialect,
            .scale_style = scale_style,
            .reads_preserve_thinking = f.reads("preserve_thinking"),
            .reads_preserved_thinking = f.reads("preserved_thinking"),
            .reads_tools = asks.tools(f),
            .compares_tool = asks.toolRole(f),
            .reads_effort = asks.effort(f),
            .reads_enable_thinking = asks.enableThinking(f),
            .supports_reasoning = asks.reasoning(f),
            .think_opener = asks.thinkOpener(f),
        };
    }
};
const empty_profile: TemplateProfile = .{};

/// A chat template compiled, with the late-system form its arch edits in (`arch_chat.lateSystemTemplate`).
pub const Compiled = struct {
    main: Tpl,
    source: []const u8,
    main_text: ?[]const u8,
    late_system: ?Tpl,
    late_text: ?[]const u8,
    profile: TemplateProfile = .{},
    /// `assistantTurnRenders` of a load's compile, in `turns_arena`; empty for a compile no config keeps.
    turns: TurnRenders = .{ .turns = &.{}, .outside = &.{} },
    turns_arena: ?std.heap.ArenaAllocator = null,
    /// The call dialect the template teaches (`callDialect`), read once by a load's compile; null inside until then.
    dialect: ??tool_syntax.Dialect = null,

    fn init(allocator: std.mem.Allocator, text: []const u8, at_load: bool, model_type: ?[]const u8) !*Compiled {
        const c = try allocator.create(Compiled);
        errdefer allocator.destroy(c);
        c.turns = .{ .turns = &.{}, .outside = &.{} };
        c.turns_arena = null;
        c.dialect = null;
        c.source = text;
        c.main_text = if (model_type) |m| try arch_chat.videoTemplate(m, allocator, text) else null;
        errdefer if (c.main_text) |t| allocator.free(t);
        const effective_text = c.main_text orelse text;
        c.main = try Tpl.init(allocator, effective_text, at_load);
        errdefer c.main.deinit();
        c.profile = TemplateProfile.fromFacts(c.facts());
        c.late_text = if (model_type) |m| try arch_chat.lateSystemTemplate(m, allocator, effective_text) else null;
        errdefer if (c.late_text) |t| allocator.free(t);
        c.late_system = if (c.late_text) |t| try Tpl.init(allocator, t, at_load) else null;
        return c;
    }

    /// Whether this is `text`'s compile: the same bytes, not a copy, so a template swapped in later is not.
    fn compiledFrom(self: *const Compiled, text: []const u8) bool {
        return self.source.ptr == text.ptr and self.source.len == text.len;
    }

    fn deinit(self: *Compiled, allocator: std.mem.Allocator) void {
        if (self.turns_arena) |*a| a.deinit();
        self.main.deinit();
        if (self.main_text) |t| allocator.free(t);
        if (self.late_system) |*l| l.deinit();
        if (self.late_text) |t| allocator.free(t);
        allocator.destroy(self);
    }

    fn facts(self: *const Compiled) *const Facts {
        return if (self.main.tree == .ok) &self.main.tree.ok.facts else &no_facts;
    }

    /// Why the template or its late-system form does not compile; null when both do.
    fn failure(self: *const Compiled) ?*const EngineFailure {
        if (self.main.tree == .bad) return &self.main.tree.bad;
        if (self.late_system) |*l| if (l.tree == .bad) return &l.tree.bad;
        return null;
    }

    /// Drops memoized probe renders (used by oracle capture so load-time probes do not hide corpus probes).
    pub fn clearProbeMemo(self: *Compiled) void {
        self.main.memo.clear();
        if (self.late_system) |*l| l.memo.clear();
    }
};

pub const Facts = template_engine.Facts;
const no_facts: Facts = .{};

/// What the server asks of a chat template, answered from its facts, never by searching its text: a word in a
/// comment or an unrelated literal is not use.
pub const asks = struct {
    /// It reads `preserve_thinking` or `preserved_thinking`: only then is the switch handed over.
    pub fn preserveThinking(f: *const Facts) bool {
        return f.reads("preserve_thinking") or f.reads("preserved_thinking");
    }
    /// It reads `tools`, so it renders the tool list itself.
    pub fn tools(f: *const Facts) bool {
        return f.reads("tools");
    }
    /// It compares a role with 'tool': an explicit tool branch, so no probe is needed.
    pub fn toolRole(f: *const Facts) bool {
        return f.compares("tool");
    }
    /// It reads `reasoning_effort`: the word is a lever on this checkpoint, so the server derives no budget from it.
    pub fn effort(f: *const Facts) bool {
        return f.reads("reasoning_effort");
    }
    /// Qwen4's effort ladder: reads `reasoning_effort` with both 'xhigh' and 'off' (`xhigh | high | low | off`).
    pub fn effortOffLadder(f: *const Facts) bool {
        return f.reads("reasoning_effort") and f.hasLiteral("xhigh") and f.hasLiteral("off");
    }
    /// Qwen3.8's effort ladder: the literal 'xhigh' among its accepted words.
    pub fn effortLadder(f: *const Facts) bool {
        return f.hasLiteral("xhigh");
    }
    /// Templates that read `reasoning_effort` and take the literal 'no_think' for a turn that does not think.
    pub fn noThinkWord(f: *const Facts) bool {
        return f.reads("reasoning_effort") and f.hasLiteral("no_think");
    }
    /// DeepSeek-V4.1's encoder: it reads `thinking_mode`.
    pub fn thinkingMode(f: *const Facts) bool {
        return f.reads("thinking_mode");
    }
    /// GLM's effort words: it reads `effective_reasoning_effort` and opens with `[gMASK]<sop>`.
    pub fn effortWords(f: *const Facts) bool {
        return f.reads("effective_reasoning_effort") and f.emits("[gMASK]<sop>");
    }
    /// Direct effort-header words (Step-5): reads `reasoning_effort` and emits `"Reasoning: "` without
    /// `thinking_mode`, `effective_reasoning_effort`, `'xhigh'` or `'no_think'`.
    pub fn reasoningHeader(f: *const Facts) bool {
        return f.reads("reasoning_effort") and f.emits("Reasoning: ") and
            !f.reads("thinking_mode") and !f.reads("effective_reasoning_effort") and
            !f.hasLiteral("xhigh") and !f.hasLiteral("no_think");
    }
    /// It reads `enable_thinking`.
    pub fn enableThinking(f: *const Facts) bool {
        return f.reads("enable_thinking");
    }
    /// The one think opener its printed literals spell, each in full: a piece that starts a tag it does not finish
    /// (`'<think' ~ '>'`) or a second spelling leaves none.
    pub fn thinkOpener(f: *const Facts) ?[]const u8 {
        var found: ?[]const u8 = null;
        var it = f.pieces();
        while (it.next()) |piece| {
            var offset: usize = 0;
            while (std.mem.indexOfPos(u8, piece, offset, "<think")) |start| {
                const len = reply_tags.thinkOpenTagLenAt(piece[start..]) orelse return null;
                const tag = piece[start..][0..len];
                if (found) |previous| if (!std.mem.eql(u8, previous, tag)) return null;
                found = tag;
                offset = start + len;
            }
            offset = 0;
            while (std.mem.indexOfPos(u8, piece, offset, "[THINK]")) |start| {
                const tag = piece[start..][0.."[THINK]".len];
                if (found) |previous| if (!std.mem.eql(u8, previous, tag)) return null;
                found = tag;
                offset = start + tag.len;
            }
        }
        return found;
    }
    /// It reads `enable_thinking` or prints a think opener: the model can produce reasoning_content.
    pub fn reasoning(f: *const Facts) bool {
        return enableThinking(f) or f.emits("<think>") or f.emits("[THINK]") or f.emits("thought");
    }
};

/// The compiled templates of `chat_config`, or for a config built by hand, compiled now into `own`, which the caller
/// frees with `Compiled.deinit`.
fn templatesOf(allocator: std.mem.Allocator, chat_config: *const ChatConfig, own: *?*Compiled) !*const Compiled {
    if (chat_config.compiled) |c| if (c.compiledFrom(chat_config.chat_template)) return c;
    own.* = try Compiled.init(allocator, chat_config.chat_template, false, chat_config.model_type);
    return own.*.?;
}

/// Is this `chat_template` entry just an `{% include %}` POINTER at the
/// sidecar file? transformers >= 5 saves the real template to
/// `chat_template.jinja` and writes that one-liner into tokenizer_config.json
/// (mlx-community oQ4e / oQ5e builds, issue #169). The template engine has
/// no `include` statement, so the pointer taken literally would fail the
/// template's compile.
/// The file it names is always the sidecar the caller already falls back to.
fn isIncludeStub(template: []const u8) bool {
    const t = std.mem.trim(u8, template, " \t\r\n");
    if (!std.mem.startsWith(u8, t, "{%") or !std.mem.endsWith(u8, t, "%}")) return false;
    const body = std.mem.trim(u8, t[2 .. t.len - 2], " \t\r\n-");
    if (!std.mem.startsWith(u8, body, "include")) return false;
    // Exactly one statement: a second `{%` would make it a real template.
    return std.mem.indexOf(u8, t[2..], "{%") == null;
}

/// The `chat_template` entry of tokenizer_config.json, as a string.
///
/// HF allows TWO shapes and we only handled one: a bare string, or a LIST of
/// `{name, template}` objects (Mistral-7B-Instruct-v0.3 ships `default` +
/// `tool_use`). Reading the list as `v.string` is not a graceful failure — it
/// is a Zig union panic that kills the process at LOAD, so the checkpoint
/// could not be served at all (live 2026-08-07: `access of union field
/// 'string' while field 'array' is active`).
///
/// Selection follows transformers: the entry named "default", which is what
/// `apply_chat_template` uses unless the caller names another. Falls back to
/// the first entry when nothing is named "default", and returns null for any
/// other shape so the caller drops to its chat_template.jinja / family
/// fallback instead of panicking.
fn chatTemplateFromValue(v: ?std.json.Value) ?[]const u8 {
    const val = v orelse return null;
    switch (val) {
        .string => |s| return if (isIncludeStub(s)) null else s,
        .array => |arr| {
            var first: ?[]const u8 = null;
            for (arr.items) |entry| {
                if (entry != .object) continue;
                const tpl = entry.object.get("template") orelse continue;
                if (tpl != .string) continue;
                if (first == null) first = tpl.string;
                const name = entry.object.get("name") orelse continue;
                if (name == .string and std.mem.eql(u8, name.string, "default")) return tpl.string;
            }
            return first;
        },
        else => return null,
    }
}

/// Load chat template configuration from tokenizer_config.json.
/// The chat template of `model_dir`, read for a look (the settings page) and never logged; `loadChatConfig` loads one.
pub fn peekChatConfig(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, model_type: ?[]const u8) !ChatConfig {
    return readChatConfig(io, allocator, model_dir, model_type, false);
}

pub fn loadChatConfig(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, model_type: ?[]const u8) !ChatConfig {
    return readChatConfig(io, allocator, model_dir, model_type, true);
}

/// A key of `tokenizer_config.json` in a shape the load cannot read: named in a `[load]` line when `say`.
fn badConfigKey(say: bool, key: []const u8, want: []const u8) error{InvalidTokenizerConfig} {
    if (say) log.err("[load] tokenizer_config.json: {s} is not {s}\n", .{ key, want });
    return error.InvalidTokenizerConfig;
}

/// `bos_token` or `eos_token`: a string, HF's AddedToken object (its `content`), or null for none. Caller frees.
fn specialTokenText(allocator: std.mem.Allocator, v: ?std.json.Value, key: []const u8, say: bool) !?[]const u8 {
    const t = switch (v orelse return null) {
        .null => return null,
        .string => |text| text,
        .object => |o| if (o.get("content")) |c| (if (c == .string) c.string else return badConfigKey(say, key, "a string or an AddedToken")) else return badConfigKey(say, key, "a string or an AddedToken"),
        else => return badConfigKey(say, key, "a string or an AddedToken"),
    };
    return try allocator.dupe(u8, t);
}

/// The pack's `chat_template.jinja` (falling back to `tokenizer-compat/chat_template.jinja`
/// for checkpoints such as Qwen4 that place their Jinja template in a compatibility subdir),
/// or null when it has none. Caller frees.
fn chatTemplateFile(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !?[]u8 {
    for ([_][]const u8{ "chat_template.jinja", "tokenizer-compat/chat_template.jinja" }) |rel| {
        const path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, rel });
        defer allocator.free(path);
        const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch continue;
        defer f.close(io);
        var buf: [4096]u8 = undefined;
        var reader = f.reader(io, &buf);
        return try reader.interface.allocRemaining(allocator, .limited(1 * 1024 * 1024));
    }
    return null;
}

/// `model_type` is the one the load parsed from config.json: it picks the arch's pinned template and its edits.
/// `say`: a load, whose template failure and fold the log states.
fn readChatConfig(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, model_type: ?[]const u8, say: bool) !ChatConfig {
    var config: ChatConfig = .{ .chat_template = &.{}, .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = allocator };
    errdefer config.deinit();

    const pin = if (model_type) |m| arch_chat.pinOf(m) else null;
    const path = try std.fmt.allocPrint(allocator, "{s}/tokenizer_config.json", .{model_dir});
    defer allocator.free(path);
    const file = std.Io.Dir.openFileAbsolute(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => if (pin) |p| {
            if (model_type) |m| config.model_type = try allocator.dupe(u8, m);
            config.image_placeholder = p.image_placeholder;
            config.chat_template = try allocator.dupe(u8, p.template);
            config.add_bos_token = false;
            try config.compileSaying(say);
            if (!say) return config;
            if (model_type) |m| if (config.compiled) |c| if (c.late_system == null and arch_chat.editsLateSystem(m))
                log.info("[load] chat template: no late-system branch to edit; a system turn after the first folds into the first\n", .{});
            return config;
        } else return err,
        else => return err,
    };
    defer file.close(io);
    var read_buf: [4096]u8 = undefined;
    var reader_state = file.reader(io, &read_buf);
    const content = try reader_state.interface.allocRemaining(allocator, .limited(10 * 1024 * 1024));
    defer allocator.free(content);

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, content, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return badConfigKey(say, "the root", "an object");
    const root = parsed.value.object;

    if (model_type) |m| config.model_type = try allocator.dupe(u8, m);
    config.image_placeholder = if (pin) |p| p.image_placeholder else null;
    const own: ?[]const u8 = switch (root.get("chat_template") orelse .null) {
        .null, .string, .array => chatTemplateFromValue(root.get("chat_template")),
        else => return badConfigKey(say, "chat_template", "a string or a list of named templates"),
    };
    // As transformers loads a pack: its `chat_template.jinja` outranks the copy inside tokenizer_config.json.
    config.chat_template = if (pin) |p|
        try allocator.dupe(u8, p.template)
    else if (try chatTemplateFile(io, allocator, model_dir)) |file_text|
        file_text
    else if (own) |t|
        try allocator.dupe(u8, t)
    else
        &.{};
    config.bos_token = try specialTokenText(allocator, root.get("bos_token"), "bos_token", say);
    config.eos_token = try specialTokenText(allocator, root.get("eos_token"), "eos_token", say);
    config.add_bos_token = switch (root.get("add_bos_token") orelse .null) {
        .null => false,
        .bool => |b| b,
        else => return badConfigKey(say, "add_bos_token", "a bool"),
    };

    try config.compileSaying(say);
    if (!say) return config;
    if (model_type) |m| if (config.compiled) |c| if (c.late_system == null and arch_chat.editsLateSystem(m))
        log.info("[load] chat template: no late-system branch to edit; a system turn after the first folds into the first\n", .{});
    return config;
}

/// Format chat messages into token IDs using the model's Jinja chat template.
/// `effort` is the client's raw `reasoning_effort` string (see
/// `templateSettings`) — null when the request didn't send one.
pub fn formatChat(
    allocator: std.mem.Allocator,
    tok: *const Tokenizer,
    messages: []const Message,
    chat_config: *const ChatConfig,
    tools_json: ?[]const u8,
    tool_choice_instruction: ?[]const u8,
    enable_thinking: bool,
    effort: ?[]const u8,
    /// Extend the trailing assistant message instead of answering after it.
    continue_final: bool,
) ![]u32 {
    const rendered = try renderChatSpans(allocator, messages, chat_config, tools_json, tool_choice_instruction, enable_thinking, effort, continue_final);
    defer freeSpans(allocator, rendered);

    const body = try tok.encodeSpans(allocator, rendered);
    const ids = if (chat_config.add_bos_token and tok.bos_id != null and (body.len == 0 or body[0] != tok.bos_id.?)) blk: {
        defer allocator.free(body);
        break :blk try std.mem.concat(allocator, u32, &.{ &.{tok.bos_id.?}, body });
    } else body;
    log.debug("  prompt: {d} chars -> {d} tokens\n", .{ rendered.bytes.len, ids.len });
    return ids;
}

/// Renders whose shipped template raised and fell to the generic format; `/props` reports it.
pub const SharedState = struct {
    template_fallbacks: std.atomic.Value(u64) = .init(0),
};
pub const state_cell = shared_cell.SharedOwned(.engine, SharedState, "chat_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

/// Render the Jinja chat template with the given messages: `renderChatSpans`'s text.
pub fn renderChatTemplate(
    allocator: std.mem.Allocator,
    messages: []const Message,
    chat_config: *const ChatConfig,
    tools_json: ?[]const u8,
    tool_choice_instruction: ?[]const u8,
    enable_thinking: bool,
    effort: ?[]const u8,
    continue_final: bool,
) ![]const u8 {
    const rendered = try renderChatSpans(allocator, messages, chat_config, tools_json, tool_choice_instruction, enable_thinking, effort, continue_final);
    allocator.free(rendered.runs);
    return rendered.bytes;
}

/// A rendered prompt and who wrote each byte, every piece owned by one allocator (`freeSpans`).
pub const Spans = template_engine.Str;

pub fn freeSpans(allocator: std.mem.Allocator, s: Spans) void {
    allocator.free(s.bytes);
    allocator.free(s.runs);
}

fn dupeSpans(allocator: std.mem.Allocator, s: Spans) !Spans {
    const bytes = try allocator.dupe(u8, s.bytes);
    errdefer allocator.free(bytes);
    return .{ .bytes = bytes, .origin = s.origin, .runs = try allocator.dupe(template_engine.Run, s.runs) };
}

/// What `b` built, owned: the builder is spent.
fn ownBuilt(allocator: std.mem.Allocator, b: *template_engine.Builder) !Spans {
    const shape = b.str();
    if (shape.runs.len == 0) b.runs.clearAndFree(allocator);
    const runs = try b.runs.toOwnedSlice(allocator);
    errdefer allocator.free(runs);
    return .{ .bytes = try b.bytes.toOwnedSlice(allocator), .origin = shape.origin, .runs = runs };
}

fn joinSpans(allocator: std.mem.Allocator, parts: []const Spans) !Spans {
    var b: template_engine.Builder = .{};
    errdefer b.deinit(allocator);
    for (parts) |p| try b.append(allocator, p);
    return ownBuilt(allocator, &b);
}

/// The server's own text, read as the template's.
fn server(text: []const u8) Spans {
    return .{ .bytes = text };
}

/// Render the Jinja chat template with the given messages, each byte with who wrote it: the template (and the server's
/// own text around it), an assistant message, or other request text (`Tokenizer.encodeSpans`).
pub fn renderChatSpans(
    allocator: std.mem.Allocator,
    messages: []const Message,
    chat_config: *const ChatConfig,
    tools_json: ?[]const u8,
    tool_choice_instruction: ?[]const u8,
    enable_thinking: bool,
    effort: ?[]const u8,
    /// Extend the trailing assistant message instead of answering after it —
    /// the prompt ends mid-turn and generation resumes from its last word.
    continue_final: bool,
) !Spans {
    // Split the partial reply off FIRST, so every transform below (tool
    // fallback synthesis) sees exactly the message list
    // an ordinary turn would have. The template must open the assistant turn
    // once, which it only does when the trailing assistant is not in `messages`.
    // The partial is joined to the render as it is, so it is mended once here, as the engine mends what it reads.
    // A role no template is written for would raise, and the ChatML fallback would write it into a turn header.
    // The reminder turn is the one role an arch adds to its own template; no other arch renders it.
    const reminder = arch_chat.reminderRole(chat_config.model_type orelse "");
    for (messages) |m| {
        if (isTemplateRole(m.role)) continue;
        if (reminder) |r| if (std.mem.eql(u8, m.role, r)) continue;
        return refuseRole(m.role);
    }
    // A quick instruction is a field of its own, and only an arch whose template writes its token renders one. An arch
    // without it refuses the field by name here, as it refuses the reminder's role: a request control that silently
    // vanishes is worse than one the client is told about.
    const tasks = arch_chat.taskNames(chat_config.model_type orelse "");
    for (messages) |m| {
        const task = m.task orelse continue;
        const shown = task[0..@min(task.len, 32)];
        if (std.mem.eql(u8, m.role, "tool"))
            return refuseTask("a tool message carries no task (got one, \"{s}\"): this encoder reads no task there, so it would be silently dropped", .{shown});
        const names = tasks orelse return refuseTask("task \"{s}\" is a quick instruction, and this model's chat template renders none (model_type \"{s}\")", .{ shown, chat_config.model_type orelse "(unset)" });
        for (names) |name| {
            if (std.mem.eql(u8, name, task)) break;
        } else return refuseTask("task \"{s}\" is no quick instruction this model's chat template renders", .{shown});
    }
    var mend = std.heap.ArenaAllocator.init(allocator);
    defer mend.deinit();
    const prefill = if (continuationPrefill(messages, continue_final)) |p| try utf8Text(mend.allocator(), p) else null;
    const msgs = if (prefill != null) messages[0 .. messages.len - 1] else messages;
    // The thought of a continued turn rides `reasoning_content`; a close tag in its text would close the block twice.
    if (prefill) |partial| if (think_tags.indexOfThinkCloseTag(.text, partial, 0) != null) return error.ContinuationThoughtInContent;
    // A turn holding only its thought is continued only as the template writes its think block.
    const thought_only = if (prefill) |partial| partial.len == 0 else false;

    if (chat_config.chat_template.len == 0) {
        if (!fallbackIsChatMl(chat_config)) return refuseTemplate("the model has no chat template and no fallback format");
        if (thought_only) return error.ContinuationDropsThought;
        const base = try fallbackFormatChat(allocator, msgs, chat_config, tools_json, tool_choice_instruction, enable_thinking);
        if (prefill) |partial| {
            defer freeSpans(allocator, base);
            return joinSpans(allocator, &.{ base, .{ .bytes = partial, .origin = .assistant } });
        }
        return base;
    }

    // Some chat templates (e.g. DeepSeek V4) don't reference `tools` or `role == 'tool'`
    // at all — Jinja silently drops the tool definitions, and tool-result messages render
    // as empty. Detect that gap and synthesize an equivalent system-prompt + user-message
    // form so the model still sees the tool context.
    // A Qwen template whose late-system branch its chat face edits renders the note in place; the fold below would
    // rewrite every earlier byte of the prompt. Only the render and its probe see the adapted text.
    var own: ?*Compiled = null;
    defer if (own) |c| c.deinit(allocator);
    const compiled = try templatesOf(allocator, chat_config, &own);
    const main_tpl = &compiled.main;
    const render_tpl: *const Tpl = if (hasLateSystem(msgs)) if (compiled.late_system) |*l| l else main_tpl else main_tpl;
    const tpl_has_tools = compiled.profile.reads_tools;
    const messages_have_tool_content = messagesHaveToolContent(msgs);
    const settings = try templateSettings(allocator, chat_config, enable_thinking, effort);
    switch (settings.reasoning_effort) {
        .word => |w| log.debug("[chat] template kwargs: enable_thinking={} reasoning_effort={s} thinking_mode={?s} preserve_thinking={?}\n", .{ enable_thinking, w, settings.thinking_mode, settings.preserve_thinking }),
        .budget => |n| log.debug("[chat] template kwargs: enable_thinking={} reasoning_effort={d} thinking_mode={?s} preserve_thinking={?}\n", .{ enable_thinking, n, settings.thinking_mode, settings.preserve_thinking }),
    }

    // A generic role header is not proof that the template emits every role:
    // some templates guard the header to user/assistant/system. Probe only
    // tool-bearing requests; explicit tool branches remain the zero-cost path.
    const tpl_has_tool_role = !messages_have_tool_content or
        compiled.profile.compares_tool or
        try templateProbePreservesToolContent(allocator, main_tpl, &settings);
    const needs_inject_tools = tools_json != null and !tpl_has_tools;
    const needs_rewrite_tool_role = !tpl_has_tool_role and messages_have_tool_content;

    var fallback_arena: ?std.heap.ArenaAllocator = null;
    defer if (fallback_arena) |*a| a.deinit();
    var effective_messages = msgs;
    // A template that refuses a system turn past index 0 (Qwen's raises) gets it folded
    // into the leading one; a template that renders it in place (MiMo's) keeps it there.
    if (hasLateSystem(msgs) and !try templateProbeRendersLateSystem(allocator, render_tpl, &settings)) {
        fallback_arena = std.heap.ArenaAllocator.init(allocator);
        const arena_alloc = fallback_arena.?.allocator();
        var folded = try std.ArrayList(Message).initCapacity(arena_alloc, msgs.len);
        folded.appendSliceAssumeCapacity(msgs);
        _ = try foldSystemMessages(arena_alloc, &folded);
        effective_messages = folded.items;
    }
    // The render fills the optional keys a template may dump blindly (`fillToolDefKeys`).
    var effective_tools_json = tools_json;
    if (needs_inject_tools or needs_rewrite_tool_role) {
        // NEVER re-init: the fold above may already own this arena, and clobbering it orphans what it holds.
        if (fallback_arena == null) fallback_arena = std.heap.ArenaAllocator.init(allocator);
        const arena_alloc = fallback_arena.?.allocator();
        effective_messages = try synthesizeToolFallbackMessages(
            arena_alloc,
            effective_messages,
            tools_json,
            tool_choice_instruction,
            needs_inject_tools,
            !tpl_has_tool_role,
            !tpl_has_tools,
        );
        if (needs_inject_tools) {
            effective_tools_json = null; // already inlined as system content
        }
    }
    // The fallback above inlines the instruction with the tools; a template that
    // renders tools itself gets it on the last turn instead. A continuation keeps
    // the client's own prefill.
    // It stays only where the render keeps every byte it has without it (Qwen3.8 with preserve_thinking off drops the
    // in-flight turn's reasoning once a user turn follows); else the decode-time CallForce forces the call alone.
    var unforced: ?[]const Message = null;
    if (tool_choice_instruction) |instr| {
        if (tools_json != null and !needs_inject_tools and prefill == null) {
            if (fallback_arena == null) fallback_arena = std.heap.ArenaAllocator.init(allocator);
            unforced = effective_messages;
            effective_messages = try appendTurnInstruction(fallback_arena.?.allocator(), effective_messages, std.mem.trim(u8, instr, "\n"));
        }
    }

    if (prefill) |partial| {
        const turn = messages[messages.len - 1];
        if (try renderContinuation(allocator, render_tpl, &settings, effective_tools_json, effective_messages, turn, partial, chat_config)) |cont| return cont;
        if (thought_only) return error.ContinuationDropsThought;
    }

    var failure: EngineFailure = .{};
    const context = RenderContext{ .messages = effective_messages, .image_atom = chat_config.image_placeholder, .tools = effective_tools_json, .settings = &settings };
    if (try renderEngine(allocator, render_tpl, &context, true, &failure)) |first_out| {
        var engine_out = first_out;
        defer freeSpans(allocator, engine_out);
        if (unforced) |plain_messages| {
            var plain_failure: EngineFailure = .{};
            const plain_context = RenderContext{ .messages = plain_messages, .image_atom = chat_config.image_placeholder, .tools = effective_tools_json, .settings = &settings };
            if (try renderEngine(allocator, render_tpl, &plain_context, true, &plain_failure)) |plain| {
                if (keepsEveryByte(plain.bytes, engine_out.bytes)) freeSpans(allocator, plain) else {
                    freeSpans(allocator, engine_out);
                    engine_out = plain;
                }
            }
        }
        const collapsed = try collapseDoubledThinkTags(allocator, engine_out);
        // A continuation commits the content channel and then hands the model
        // its own unfinished sentence. It runs INSTEAD of the thinking-off
        // tail, never beside it — both append the same channel commit, and
        // twice is a malformed turn header.
        if (prefill) |partial| {
            defer freeSpans(allocator, collapsed);
            return joinSpans(allocator, &.{
                collapsed, server(channelTail(collapsed)), .{ .bytes = partial, .origin = .assistant },
            });
        }
        if (think_tags.noThinkTailSuffix(collapsed.bytes, enable_thinking)) |suffix| if (channelTail(collapsed).len > 0) {
            defer freeSpans(allocator, collapsed);
            return joinSpans(allocator, &.{ collapsed, server(suffix) });
        };
        return collapsed;
    }

    // WARN, not debug: a failed render silently swaps a ChatML model's prompt into
    // fallbackFormatChat's format, so the downgrade must be visible at the default
    // log level. Any other model has no fallback: its turn tokens are not ChatML's.
    var reason_buf: [1200]u8 = undefined;
    const reason = failure.describe(&reason_buf);
    if (!fallbackIsChatMl(chat_config)) {
        log.warn("jinja render failed ({s}), and this model has no fallback chat format\n", .{reason});
        return refuseTemplate(reason);
    }
    // The template says the conversation has nothing to answer: a request defect, not a render fault.
    if (failure.err == .raised and failure.diag.messageIs(NO_USER_QUERY_RAISE)) return error.ChatNeedsUserTurn;
    _ = shared().template_fallbacks.fetchAdd(1, .monotonic);
    log.warn("jinja render failed ({s}), falling back to generic chat format\n", .{reason});
    if (thought_only) return error.ContinuationDropsThought;
    const base = try fallbackFormatChat(allocator, msgs, chat_config, tools_json, tool_choice_instruction, enable_thinking);
    if (prefill) |partial| {
        defer freeSpans(allocator, base);
        return joinSpans(allocator, &.{ base, .{ .bytes = partial, .origin = .assistant } });
    }
    return base;
}

/// Whether this conversation SHAPE is a continuation: it ends with an
/// assistant message carrying prose or only its thought. The one predicate every surface asks, so
/// "what counts as continuable" cannot differ between the endpoint that
/// implies it and the endpoint that takes a flag — and so the answer matches
/// what `continuationPrefill` will actually do with it.
pub fn continuationRequested(messages: []const Message) bool {
    return continuationPrefill(messages, true) != null;
}

/// The partial assistant reply a continuation request is asking to extend, or
/// null when this is an ordinary turn. Empty when the reply holds only its
/// thought (`reasoning_content`): generation resumes in the content channel.
///
/// The flag describes the SHAPE of the request, so a client that sets it on a
/// conversation not ending in an assistant message gets an ordinary turn —
/// never the user's own words committed into the assistant's mouth.
///
/// The prefill is trimmed of trailing whitespace: a tokenizer merges a trailing
/// space into the word that follows, so a prompt ending in one tokenizes
/// differently than the same text does mid-reply. (Anthropic's API rejects such
/// a prefill outright; trimming keeps the request serviceable, and only the
/// PROMPT is trimmed — the stored reply keeps its whitespace.)
pub fn continuationPrefill(messages: []const Message, continue_final: bool) ?[]const u8 {
    if (!continue_final or messages.len == 0) return null;
    const last = messages[messages.len - 1];
    if (!std.mem.eql(u8, last.role, "assistant")) return null;
    // A reply that ended in a tool call has no prose to resume — splicing a
    // continuation onto it would re-run the parse chain over half a call.
    if (last.tool_calls != null) return null;
    // A turn carrying a quick instruction renders the instruction's own token
    // after its text, and the continuation cut rebuilds the turn without the
    // field: continuing one would silently drop the token the client asked for.
    if (last.task != null) return null;
    const trimmed = std.mem.trimEnd(u8, last.content, " \t\r\n");
    if (trimmed.len > 0) return trimmed;
    const thought = std.mem.trim(u8, last.reasoning_content orelse "", " \t\r\n");
    return if (thought.len > 0) trimmed else null;
}

/// A continuation as the template writes the partial turn when it is history,
/// cut right after its text (transformers' `continue_final_message` rule): the
/// think block and separators match every earlier turn, thinking on or off.
/// Null when the render fails or does not carry the text, and the caller falls
/// back to the generation prompt plus the content-channel tail. An empty
/// `partial` is a turn holding only its thought: the cut is where the template
/// starts its content, and a render without the thought is refused by name.
fn renderContinuation(
    allocator: std.mem.Allocator,
    tmpl: *const Tpl,
    settings: *const Settings,
    tools: ?[]const u8,
    history: []const Message,
    turn: Message,
    partial: []const u8,
    chat_config: *const ChatConfig,
) !?Spans {
    const turns = try allocator.alloc(Message, history.len + 1);
    defer allocator.free(turns);
    @memcpy(turns[0..history.len], history);
    // A probe stands in for the absent text so the template writes the turn up to where its content starts.
    const probe = "\u{E000}sushi-content\u{E000}";
    turns[history.len] = .{ .role = "assistant", .content = if (partial.len == 0) probe else partial, .reasoning_content = turn.reasoning_content };
    var failure: EngineFailure = .{};
    const context = RenderContext{ .messages = turns, .image_atom = chat_config.image_placeholder, .tools = tools, .settings = settings };
    const engine_out = try renderEngine(allocator, tmpl, &context, false, &failure) orelse return null;
    defer freeSpans(allocator, engine_out);
    const rendered = try collapseDoubledThinkTags(allocator, engine_out);
    defer freeSpans(allocator, rendered);
    var cut = std.heap.ArenaAllocator.init(allocator);
    defer cut.deinit();
    if (partial.len == 0) {
        const at = std.mem.lastIndexOf(u8, rendered.bytes, probe) orelse return null;
        if (rendered.originOf(at, at + probe.len) != .assistant) return null;
        const thought = std.mem.trim(u8, turn.reasoning_content.?, " \t\r\n");
        const t = std.mem.lastIndexOf(u8, rendered.bytes[0..at], thought) orelse return error.ContinuationDropsThought;
        if (rendered.originOf(t, t + thought.len) != .assistant) return error.ContinuationDropsThought;
        return try dupeSpans(allocator, try rendered.slice(cut.allocator(), 0, at));
    }
    // A template may trim the text's leading whitespace, as transformers allows for. The cut is where the partial
    // turn's own bytes end, and they must end with its text: a search could land inside an earlier turn.
    const text = std.mem.trimStart(u8, partial, " \t\r\n");
    const end = rendered.lastEnd(.assistant) orelse return null;
    if (end < text.len or !std.mem.eql(u8, rendered.bytes[end - text.len .. end], text)) return null;
    if (rendered.originOf(end - text.len, end) != .assistant) return null;
    return try dupeSpans(allocator, try rendered.slice(cut.allocator(), 0, end));
}

/// `think_tags.contentChannelTail` for a think opener the template wrote; one a request's text spells is left open.
fn channelTail(rendered: Spans) []const u8 {
    const at = think_tags.tailThinkOpener(rendered.bytes) orelse return "";
    if (rendered.originOf(at.start, at.end) != .template) return "";
    return think_tags.contentChannelTail(rendered.bytes);
}

/// DSV4's chat template emits `</think></think>` between every user→assistant
/// pair in chat mode — the user role appends `</think>` after `<|Assistant|>`
/// and the assistant role prepends `</think>` before its content. The doubling
/// is structurally invalid (no legitimate rendered prompt should contain
/// `</think></think>`), and at 2-bit DQ it pushes the model into prompt-echo
/// / phrase-loop collapse on the second turn (a 24-token "Hello / Hi! / What
/// is 2+2?" chat reliably degenerates). The HF tokenizer renders the same
/// doubling so this is a template-side artifact, not our renderer; mlx-lm
/// must be tolerating it via reduction-order quirks we don't share. Strip
/// it here. Safe across all model families because `</think></think>` never
/// appears legitimately.
fn collapseDoubledThinkTags(allocator: std.mem.Allocator, rendered: Spans) !Spans {
    const tag = "</think>";
    const needle = "</think></think>";
    const text = rendered.bytes;
    var i = std.mem.indexOf(u8, text, needle) orelse return dupeSpans(allocator, rendered);
    var out: template_engine.Builder = .{};
    errdefer out.deinit(allocator);
    try out.bytes.ensureTotalCapacity(allocator, text.len);
    // At each `</think></think>` drop the FIRST tag and look again from the survivor, so 3x, 4x, … also collapse
    // to one; every kept byte keeps its origin. Monotonic cursors keep collapse strictly O(N + M).
    var keep_from: usize = 0;
    var origin_cursor: usize = 0;
    var append_cursor: usize = 0;
    while (true) {
        if (rendered.originOfFrom(&origin_cursor, i, i + needle.len) == .template) {
            try out.appendPartFrom(allocator, rendered, &append_cursor, keep_from, i);
            i += tag.len;
            keep_from = i;
        } else {
            i += 1;
        }
        i = std.mem.indexOfPos(u8, text, i, needle) orelse break;
    }
    try out.appendPartFrom(allocator, rendered, &append_cursor, keep_from, text.len);
    return ownBuilt(allocator, &out);
}

/// Execute a tiny role probe instead of trying to infer Jinja control flow
/// from source spelling. A missing marker means the template filtered the tool
/// message, so the caller rewrites it through the lossless tool fallback.
fn templateProbePreservesToolContent(
    allocator: std.mem.Allocator,
    tpl: *const Tpl,
    settings: *const Settings,
) !bool {
    return templateProbeRendersMarker(allocator, tpl, .tool_content, settings, Probe.tool_marker);
}

fn hasLateSystem(messages: []const Message) bool {
    if (messages.len < 2) return false;
    for (messages[1..]) |m| {
        if (std.mem.eql(u8, m.role, "system")) return true;
    }
    return false;
}

/// False when the template raises on a system turn that is not first, or drops it.
fn templateProbeRendersLateSystem(
    allocator: std.mem.Allocator,
    tpl: *const Tpl,
    settings: *const Settings,
) !bool {
    return templateProbeRendersMarker(allocator, tpl, .late_system, settings, Probe.late_marker);
}

fn templateProbeRendersMarker(
    allocator: std.mem.Allocator,
    tpl: *const Tpl,
    probe: Probe,
    settings: *const Settings,
    marker: []const u8,
) !bool {
    const rendered = (try templateProbeRender(allocator, tpl, probe, settings)) orelse return false;
    defer allocator.free(rendered);
    return std.mem.indexOf(u8, rendered, marker) != null;
}

/// The template's render of `probe`, or null when it fails, memoized on the template. Probe failures are
/// conservative: the real render either renders or logs its own failure.
fn templateProbeRender(allocator: std.mem.Allocator, tpl: *const Tpl, probe: Probe, settings: *const Settings) !?[]u8 {
    const key = try settings.key(allocator);
    defer allocator.free(key);
    if (try tpl.memo.get(allocator, probe, key)) |memoized| return memoized;
    const rendered = try renderProbeFresh(allocator, tpl, probe, settings);
    errdefer if (rendered) |r| allocator.free(r);
    try tpl.memo.put(probe, key, rendered);
    return rendered;
}

fn renderProbeFresh(allocator: std.mem.Allocator, tpl: *const Tpl, probe: Probe, settings: *const Settings) !?[]u8 {
    var failure: EngineFailure = .{};
    const context = RenderContext{ .messages = probe.messages(), .settings = settings };
    const rendered = try renderEngine(allocator, tpl, &context, false, &failure) orelse return null;
    allocator.free(rendered.runs);
    return @constCast(rendered.bytes);
}

/// Tests only: the JSON writer of a template's context (`chat_json_test.zig`), never compiled into the served binary.
const test_json = if (builtin.is_test) @import("chat_json_test.zig") else struct {};

const ContextTexts = struct { messages: []const u8, tools: ?[]const u8, extra: []const u8 };

/// A render's context as the JSON text the server once handed the engine: the oracle keys its cases by it.
fn contextTexts(arena: std.mem.Allocator, context: *const RenderContext) !ContextTexts {
    var tools = context.tools;
    if (context.tools) |t| if (t.len > 0) {
        var diag: template_engine.Diagnostic = .{};
        if (template_engine.readJson(arena, t, "tools", .input, &diag)) |v| {
            if (try fillToolDefKeys(arena, v, context.facts)) {
                var buf = std.ArrayList(u8).empty;
                try test_json.writeValue(arena, &buf, v);
                tools = buf.items;
            }
        } else |_| {}
    };
    return .{
        .messages = try test_json.alloc(arena, try templateMessages(arena, context.messages, context.image_atom)),
        .tools = tools,
        .extra = try test_json.alloc(arena, context.settings.*),
    };
}

/// Tests only: `messages` as the JSON text a template's context once held, owned by `allocator`.
pub fn messagesJsonForTest(allocator: std.mem.Allocator, messages: []const Message, image_atom: ?[]const u8) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    return allocator.dupe(u8, try test_json.alloc(arena.allocator(), try templateMessages(arena.allocator(), messages, image_atom)));
}

/// Tests only: a template's settings as the JSON text its context once held, owned by `allocator`.
fn extraJsonForTest(allocator: std.mem.Allocator, chat_config: *const ChatConfig, enable_thinking: bool, effort: ?[]const u8) ![]u8 {
    const settings = try templateSettings(allocator, chat_config, enable_thinking, effort);
    return test_json.alloc(allocator, settings);
}

/// One call into the template engine, its inputs as the JSON text they once were (tests only, `engine_spy`).
pub const EngineCall = struct {
    template: []const u8,
    messages: []const u8,
    tools: ?[]const u8,
    extra: []const u8,
    add_generation_prompt: bool,
    /// Null when the engine raised.
    rendered: ?[]const u8,
    /// The work the render took against the engine's limits.
    usage: template_engine.Usage,
    /// The template was compiled when its model loaded, not for this render.
    compiled_at_load: bool,
};

pub const EngineSpy = struct { ctx: *anyopaque, see: *const fn (ctx: *anyopaque, call: EngineCall) void };

/// Read only by a test build: the test that sets it sees every call `renderEngine` makes.
pub var engine_spy: ?EngineSpy = null;

/// Why a render failed: the engine's error and its diagnostic (for a raise, the template's own text).
const EngineFailure = struct {
    pub const Kind = enum {
        syntax,
        raised,
        runtime,
        oom,

        pub fn fromError(e: template_engine.Error) Kind {
            return switch (e) {
                error.TemplateSyntax => .syntax,
                error.TemplateRaised => .raised,
                error.TemplateRuntime => .runtime,
                error.OutOfMemory => .oom,
            };
        }
    };

    err: Kind = .runtime,
    diag: template_engine.Diagnostic = .{},

    /// `line L column C: message`, or the message alone when it has no place in the template.
    fn describe(self: *const EngineFailure, buf: []u8) []const u8 {
        if (self.diag.line == 0) return std.fmt.bufPrint(buf, "{s}", .{self.diag.message()}) catch self.diag.message();
        return std.fmt.bufPrint(buf, "line {d} column {d}: {s}", .{ self.diag.line, self.diag.column, self.diag.message() }) catch self.diag.message();
    }
};

/// The only call into the template engine: the render, owned by `allocator`, or null with why in `failure`.
fn renderEngine(allocator: std.mem.Allocator, tmpl: *const Tpl, context: *const RenderContext, add_generation_prompt: bool, failure: *EngineFailure) error{OutOfMemory}!?Spans {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    var usage: template_engine.Usage = .{};
    var ctx = context.*;
    if (tmpl.tree == .ok) ctx.facts = &tmpl.tree.ok.facts;
    const in: template_engine.Inputs = .{ .context = ctx.context(), .add_generation_prompt = add_generation_prompt, .usage = if (builtin.is_test) &usage else null };
    const rendered: ?Spans = switch (tmpl.tree) {
        .bad => |b| blk: {
            failure.* = b;
            break :blk null;
        },
        .ok => |*t| if (t.renderSpans(arena.allocator(), in, &failure.diag)) |out| try dupeSpans(allocator, out) else |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => blk: {
                failure.err = EngineFailure.Kind.fromError(e);
                break :blk null;
            },
        },
    };
    if (builtin.is_test) if (engine_spy) |spy| {
        var json = std.heap.ArenaAllocator.init(allocator);
        defer json.deinit();
        const texts = contextTexts(json.allocator(), &ctx) catch |e| switch (e) {
            error.OutOfMemory => {
                if (rendered) |r| freeSpans(allocator, r);
                return error.OutOfMemory;
            },
            else => std.debug.panic("engine spy: the context is not writable as JSON ({s})", .{@errorName(e)}),
        };
        spy.see(spy.ctx, .{
            .template = tmpl.text,
            .compiled_at_load = tmpl.at_load,
            .messages = texts.messages,
            .tools = texts.tools,
            .extra = texts.extra,
            .add_generation_prompt = add_generation_prompt,
            .rendered = if (rendered) |r| r.bytes else null,
            .usage = usage,
        });
    };
    return rendered;
}

pub const TurnRenders = struct { turns: []const []const u8, outside: []const []const u8 };

/// Assistant turns of every shape a reply takes (an answer, a thought, calls, an answer after a tool result), each
/// last in its conversation.
const turn_probes = [_][]const Message{
    &.{ .{ .role = "user", .content = "u" }, .{ .role = "assistant", .content = "a" } },
    &.{ .{ .role = "user", .content = "u" }, .{ .role = "assistant", .content = "a", .reasoning_content = "r" } },
    &.{ .{ .role = "user", .content = "u" }, .{ .role = "assistant", .content = "", .reasoning_content = "r", .tool_calls = &Probe.call_tools } },
    &.{ .{ .role = "user", .content = "u" }, .{ .role = "assistant", .content = "a", .reasoning_content = "r", .tool_calls = &Probe.call_tools } },
    &.{
        .{ .role = "system", .content = "s" },
        .{ .role = "user", .content = "u" },
        .{ .role = "assistant", .content = "", .reasoning_content = "r", .tool_calls = &Probe.call_tools },
        .{ .role = "tool", .content = "t", .tool_call_id = "call_probe" },
        .{ .role = "assistant", .content = "a", .reasoning_content = "r" },
    },
};
const turn_probe_tools =
    \\[{"type":"function","function":{"name":"__sushi_forced_call_probe__","description":"d","parameters":{"type":"object","properties":{"a":{"type":"string"}}}}}]
;

/// The template's renders around the last assistant turn of each `turn_probes` conversation, thought on and off, with
/// and without tools: the generation prompt and the rendered turn (from the first byte the conversation before it
/// does not share), and the text before them. A probe the template refuses adds nothing.
fn assistantTurnRenders(arena: std.mem.Allocator, chat_config: *const ChatConfig) !TurnRenders {
    var turns = std.ArrayList([]const u8).empty;
    var outside = std.ArrayList([]const u8).empty;
    const tpl = &chat_config.compiled.?.main;
    for ([_]bool{ true, false }) |thinking| {
        const settings = try templateSettings(arena, chat_config, thinking, null);
        for ([_]?[]const u8{ turn_probe_tools, null }) |tools| for (turn_probes) |msgs| {
            const head_ctx = RenderContext{ .messages = msgs[0 .. msgs.len - 1], .tools = tools, .settings = &settings };
            const full_ctx = RenderContext{ .messages = msgs, .tools = tools, .settings = &settings };
            var failure: EngineFailure = .{};
            const head = (try renderEngine(arena, tpl, &head_ctx, false, &failure)) orelse continue;
            const prompt = (try renderEngine(arena, tpl, &head_ctx, true, &failure)) orelse continue;
            const full = (try renderEngine(arena, tpl, &full_ctx, false, &failure)) orelse continue;
            const turn_at = std.mem.indexOfDiff(u8, head.bytes, full.bytes) orelse continue;
            if (std.mem.indexOfDiff(u8, head.bytes, prompt.bytes)) |gen_at| {
                try turns.append(arena, prompt.bytes[gen_at..]);
            }
            try turns.append(arena, full.bytes[turn_at..]);
            try outside.append(arena, full.bytes[0..turn_at]);
        };
    }
    return .{ .turns = turns.items, .outside = outside.items };
}

/// What a forced tool_choice commits once the thought is closed, spelled the
/// way the template renders a call after a closed think block.
pub const ForcedCall = struct {
    /// Whitespace between the think closer and the call.
    sep: []u8,
    /// The call up to the model's first free choice: through the function name
    /// and its closing delimiter when one is named and one delimiter closes it,
    /// else up to the name.
    call: []u8,
    /// What may close a name: the delimiter and the whitespace after it, or,
    /// where the template follows the name with a tag, each tag it may write.
    name_tails: []const []const u8,

    pub fn deinit(self: *ForcedCall, allocator: std.mem.Allocator) void {
        allocator.free(self.sep);
        allocator.free(self.call);
        for (self.name_tails) |t| allocator.free(t);
        allocator.free(self.name_tails);
    }
};

/// Read the forced call from the template's own rendering of an assistant tool
/// call. Null when the template renders no think closer before the call to
/// anchor on, or nothing after the function name to close it.
const probe_name = "__sushi_forced_call_probe__";

/// The template's rendering of a turn whose assistant calls `probe_name` after a closed thought.
fn renderProbeCall(allocator: std.mem.Allocator, chat_config: *const ChatConfig, probe: Probe) !?[]u8 {
    const settings = try templateSettings(allocator, chat_config, true, null);
    var own: ?*Compiled = null;
    defer if (own) |c| c.deinit(allocator);
    return templateProbeRender(allocator, &(try templatesOf(allocator, chat_config, &own)).main, probe, &settings);
}

/// Where the probe's call markup sits: `between` runs from the think closer to the name.
const ProbeCall = struct { between: []const u8, head: []const u8, after: []const u8 };

fn locateProbeCall(rendered: []const u8) ?ProbeCall {
    const name_at = std.mem.indexOf(u8, rendered, probe_name) orelse return null;
    const closer = reply_tags.lastRenderedCloseBefore(rendered, name_at) orelse return null;
    const between = rendered[closer.pos + closer.len .. name_at];
    const head = std.mem.trimStart(u8, between, " \t\r\n");
    if (head.len == 0) return null;
    return .{ .between = between, .head = head, .after = rendered[name_at + probe_name.len ..] };
}

/// What the template writes between a thought's closer and the answer after it (`\n\n` on Qwen, none on GLM), or null
/// when it writes no closer before an answer. The caller frees it.
pub fn answerSeparator(allocator: std.mem.Allocator, chat_config: *const ChatConfig) !?[]u8 {
    const rendered = (try renderProbeCall(allocator, chat_config, .answer)) orelse return null;
    defer allocator.free(rendered);
    const at = std.mem.indexOf(u8, rendered, Probe.answer_marker) orelse return null;
    const closer = reply_tags.lastRenderedCloseBefore(rendered, at) orelse return null;
    return try allocator.dupe(u8, rendered[closer.pos + closer.len .. at]);
}

/// The `<tag>` or `[TAG]` the template opens every tool call with (`<tool_call>`, `[TOOL_CALLS]`), or null when its
/// call markup does not start with one.
pub fn callOpener(allocator: std.mem.Allocator, chat_config: *const ChatConfig) !?[]u8 {
    const rendered = (try renderProbeCall(allocator, chat_config, .call)) orelse return null;
    defer allocator.free(rendered);
    const head = (locateProbeCall(rendered) orelse return null).head;
    const close_ch: u8 = switch (head[0]) {
        '<' => '>',
        '[' => ']',
        else => return null,
    };
    const end = std.mem.indexOfScalar(u8, head, close_ch) orelse return null;
    return try allocator.dupe(u8, head[0 .. end + 1]);
}

/// The call dialect the template teaches; null when it is none of the parser's families. A config a load compiled
/// answers from that compile: no request renders the template to ask.
pub fn callDialect(allocator: std.mem.Allocator, chat_config: *const ChatConfig) !?tool_syntax.Dialect {
    if (chat_config.compiled) |c| if (c.compiledFrom(chat_config.chat_template)) if (c.dialect) |known| return known;
    return probeCallDialect(allocator, chat_config);
}

/// The dialect read from the template's own rendering of a call.
fn probeCallDialect(allocator: std.mem.Allocator, chat_config: *const ChatConfig) !?tool_syntax.Dialect {
    const rendered = (try renderProbeCall(allocator, chat_config, .call)) orelse return null;
    defer allocator.free(rendered);
    const name_at = std.mem.indexOf(u8, rendered, probe_name) orelse return null;
    const before = rendered[name_at -| 48..name_at];
    if (std.mem.indexOf(u8, before, "<function=") != null) return .function_tag;
    if (std.mem.indexOf(u8, before, "DSML") != null) return .dsml;
    if (std.mem.indexOf(u8, before, tool_syntax.MISTRAL_CALL_OPEN) != null) return .mistral;
    const after = rendered[name_at + probe_name.len ..];
    // Some templates spell `arg_key` tags with an `:opensource` suffix (`<arg_key:opensource>`).
    if (std.mem.startsWith(u8, after, "<arg_key>") or std.mem.startsWith(u8, after, "<arg_key:opensource>")) return .arg_key;
    return null;
}

/// What follows a function name in a render, up to the first byte the model chooses: a delimiter of one to four
/// bytes with the whitespace after it (`>\n`), or, where a tag follows the name, that tag (`<arg_key>`, `[CALL_ID]`).
fn nameClose(after: []const u8) ?[]const u8 {
    var delim: usize = 0;
    while (delim < after.len and delim < 4 and !nameByte(after[delim]) and !std.ascii.isWhitespace(after[delim]) and after[delim] != '<' and after[delim] != '[') delim += 1;
    var at = delim;
    while (at < after.len and std.ascii.isWhitespace(after[at])) at += 1;
    if (delim > 0) return after[0..at];
    if (at >= after.len) return null;
    const close_ch: u8 = switch (after[at]) {
        '<' => '>',
        '[' => ']',
        else => return null,
    };
    const end = std.mem.indexOfScalar(u8, after[at..], close_ch) orelse return null;
    return after[0 .. at + end + 1];
}

pub fn forcedCallText(allocator: std.mem.Allocator, chat_config: *const ChatConfig, name: ?[]const u8) !?ForcedCall {
    const rendered = (try renderProbeCall(allocator, chat_config, .call)) orelse return null;
    defer allocator.free(rendered);
    const at = locateProbeCall(rendered) orelse return null;
    const head = at.head;
    const sep = at.between[0 .. at.between.len - head.len];
    const first = nameClose(at.after) orelse return null;

    var tails = std.ArrayList([]const u8).empty;
    errdefer {
        for (tails.items) |t| allocator.free(t);
        tails.deinit(allocator);
    }
    try tails.ensureTotalCapacity(allocator, 2);
    tails.appendAssumeCapacity(try allocator.dupe(u8, first));
    // A tag after the name differs with the arguments: a call with none closes there instead.
    const first_trimmed = std.mem.trimStart(u8, first, " \t\r\n");
    if (std.mem.eql(u8, first, tool_syntax.MISTRAL_CALL_ID)) {
        // Tekken v15 can omit the ID and start the arguments immediately.
        tails.appendAssumeCapacity(try allocator.dupe(u8, tool_syntax.MISTRAL_ARGS_OPEN));
    } else if (first_trimmed.len > 0 and (first_trimmed[0] == '<' or first_trimmed[0] == '[')) {
        if (try renderProbeCall(allocator, chat_config, .call_empty)) |bare| {
            defer allocator.free(bare);
            const closes = if (locateProbeCall(bare)) |b| nameClose(b.after) else null;
            if (closes) |c| if (!std.mem.eql(u8, c, first)) tails.appendAssumeCapacity(try allocator.dupe(u8, c));
        }
    }

    const owned_sep = try allocator.dupe(u8, sep);
    errdefer allocator.free(owned_sep);
    const one = tails.items.len == 1;
    const call = try std.mem.concat(allocator, u8, &.{ head, if (one) name orelse "" else "", if (one and name != null) tails.items[0] else "" });
    errdefer allocator.free(call);
    return .{ .sep = owned_sep, .call = call, .name_tails = try tails.toOwnedSlice(allocator) };
}

fn nameByte(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.';
}

/// `messages` with `text` closing the conversation: appended to a trailing user
/// turn, else a user turn of its own. Every byte before the last message is
/// unchanged, so the prefix cache still matches.
fn appendTurnInstruction(arena: std.mem.Allocator, messages: []const Message, text: []const u8) ![]const Message {
    // It names the client's function: the client's text.
    const instruction: template_engine.Str = .{ .bytes = text, .origin = .input };
    const out = try arena.alloc(Message, messages.len + 1);
    @memcpy(out[0..messages.len], messages);
    if (messages.len > 0 and std.mem.eql(u8, messages[messages.len - 1].role, "user")) {
        const last = &out[messages.len - 1];
        last.* = try last.derive(arena, "user", &.{}, if (last.content.len == 0) &.{instruction} else &.{ server("\n\n"), instruction });
        return out[0..messages.len];
    }
    out[messages.len] = try synthesized(arena, "user", &.{instruction});
    return out;
}

/// Whether `forced` is `plain` with bytes put in at one place: every byte of `plain` stays, in order.
fn keepsEveryByte(plain: []const u8, forced: []const u8) bool {
    if (forced.len < plain.len) return false;
    const at = std.mem.indexOfDiff(u8, plain, forced) orelse return true;
    return std.mem.endsWith(u8, forced, plain[at..]);
}

/// True if any message has `role: "tool"` or an assistant message with tool_calls.
fn messagesHaveToolContent(messages: []const Message) bool {
    for (messages) |m| {
        if (std.mem.eql(u8, m.role, "tool")) return true;
        if (m.tool_calls != null) return true;
    }
    return false;
}

/// Synthesize a messages array suitable for templates that have no tool/role support.
/// - inject_tool_prompt: prepend (or merge into) a system message with the tool prompt
/// - rewrite_tool_role: rewrite role:"tool" messages to role:"user" with <tool_response> wrapping
/// - rewrite_tool_calls: rewrite assistant messages that carry tool_calls into plain
///   content emitting <tool_call>...</tool_call> blocks (matches what we instruct the
///   model to produce, so multi-turn context stays consistent).
pub fn synthesizeToolFallbackMessages(
    arena: std.mem.Allocator,
    messages: []const Message,
    tools_json: ?[]const u8,
    tool_choice_instruction: ?[]const u8,
    inject_tool_prompt: bool,
    rewrite_tool_role: bool,
    rewrite_tool_calls: bool,
) ![]Message {
    var out = std.ArrayList(Message).empty;

    var tool_prompt: ?template_engine.Str = null;
    if (inject_tool_prompt and tools_json != null) {
        var b: template_engine.Builder = .{};
        try appendToolPrompt(arena, &b, tools_json.?, tool_choice_instruction);
        tool_prompt = b.str();
    }

    var injected = false;
    if (tool_prompt) |tp| {
        if (messages.len == 0 or !std.mem.eql(u8, messages[0].role, "system")) {
            try out.append(arena, try synthesized(arena, "system", &.{tp}));
            injected = true;
        }
    }

    for (messages, 0..) |msg, i| {
        if (tool_prompt) |tp| {
            if (!injected and i == 0 and std.mem.eql(u8, msg.role, "system")) {
                try out.append(arena, try msg.derive(arena, "system", &.{}, if (msg.content.len > 0) &.{ server("\n\n"), tp } else &.{tp}));
                injected = true;
                continue;
            }
        }

        if (rewrite_tool_role and std.mem.eql(u8, msg.role, "tool")) {
            try out.append(arena, try msg.derive(arena, "user", &.{server("<tool_response>\n")}, &.{server("\n</tool_response>")}));
            continue;
        }

        if (rewrite_tool_calls and std.mem.eql(u8, msg.role, "assistant") and msg.tool_calls != null) {
            var b: template_engine.Builder = .{};
            for (msg.tool_calls.?, 0..) |tc, n| {
                const esc_name = try json_text.innerAlloc(arena, tc.name);
                const args_text = (try Arguments.of(arena, try utf8Text(arena, tc.arguments), .assistant)).text;
                for ([_]template_engine.Str{
                    server(if (n > 0 or msg.content.len > 0) "\n<tool_call>\n{\"name\": \"" else "<tool_call>\n{\"name\": \""),
                    .{ .bytes = esc_name, .origin = .assistant },
                    server("\", \"arguments\": "),
                    .{ .bytes = args_text, .origin = .assistant },
                    server("}\n</tool_call>"),
                }) |p| try b.append(arena, p);
            }
            // The calls are inlined as text, so the turn carries them no more.
            var rewritten = try msg.derive(arena, "assistant", &.{}, &.{b.str()});
            rewritten.tool_calls = null;
            try out.append(arena, rewritten);
            continue;
        }

        try out.append(arena, msg);
    }

    return out.toOwnedSlice(arena);
}

/// A message the server writes, its content the pieces in order, each byte with who wrote it.
fn synthesized(arena: std.mem.Allocator, role: []const u8, pieces: []const template_engine.Str) !Message {
    var b: template_engine.Builder = .{};
    for (pieces) |p| try b.append(arena, p);
    return .{ .role = role, .content = b.bytes.items, .content_origins = b.runs.items };
}

/// Append tool definitions as a system prompt section.
pub fn appendToolSystemPrompt(allocator: std.mem.Allocator, result_buf: *std.ArrayList(u8), tools_json: []const u8, tool_choice_instruction: ?[]const u8) !void {
    try result_buf.appendSlice(allocator,
        \\You are a helpful assistant with access to the following functions. To call a function, respond with a JSON object in the following format:
        \\<tool_call>
        \\{"name": "function_name", "arguments": {"arg1": "value1"}}
        \\</tool_call>
        \\
        \\Available functions:
        \\
    );
    try result_buf.appendSlice(allocator, tools_json);
    if (tool_choice_instruction) |instr| {
        try result_buf.appendSlice(allocator, instr);
    }
}

/// The tool prompt of the fallbacks: the server's instructions before the client's tool list, then the tool_choice
/// instruction, which names the client's function and so is the client's text.
fn appendToolPrompt(allocator: std.mem.Allocator, b: *template_engine.Builder, tools_json: []const u8, instruction: ?[]const u8) !void {
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);
    try appendToolSystemPrompt(allocator, &buf, tools_json, instruction);
    const tail = if (instruction) |t| t.len else 0;
    const head = buf.items.len - tools_json.len - tail;
    try b.appendBytes(allocator, buf.items[0..head], .template);
    try b.appendBytes(allocator, buf.items[head .. head + tools_json.len], .input);
    try b.appendBytes(allocator, buf.items[head + tools_json.len ..], .input);
}

/// A call's text as the model writes it: the template's markup around a function name the client chose, which is
/// text whatever it spells.
pub fn encodeCallText(allocator: std.mem.Allocator, tok: *const Tokenizer, head: []const u8, name: []const u8, tail: []const u8) ![]u32 {
    var b: template_engine.Builder = .{};
    defer b.deinit(allocator);
    try b.appendBytes(allocator, head, .template);
    try b.appendBytes(allocator, name, .input);
    try b.appendBytes(allocator, tail, .template);
    return tok.encodeSpans(allocator, b.str());
}

/// Deepest `{`/`[` nesting a JSON request may carry: the recursive consumers (echo, schema, template) have no cap of their own.
pub const max_json_nesting: usize = 256;

pub fn jsonNestingExceeds(body: []const u8, limit: usize) bool {
    const first = std.mem.indexOfNone(u8, body, " \t\r\n") orelse return false;
    if (body[first] != '{' and body[first] != '[') return false;
    const V16 = @Vector(16, u8);
    const v_quote: V16 = @splat('"');
    const v_bs: V16 = @splat('\\');
    const v_case: V16 = @splat(0x20);
    const v_open: V16 = @splat('{'); // '[' | 0x20 == '{' and '{' | 0x20 == '{' (exact)
    const v_close: V16 = @splat('}'); // ']' | 0x20 == '}' and '}' | 0x20 == '}' (exact)

    const s = body[first..];
    var i: usize = 0;
    var depth: usize = 0;
    var in_string = false;
    while (i < s.len) {
        if (in_string) {
            while (i + 16 <= s.len) {
                const v: V16 = s[i..][0..16].*;
                const hit = (v == v_quote) | (v == v_bs);
                const raw: u16 = @bitCast(hit);
                const mask = if (comptime builtin.cpu.arch.endian() == .big) @bitReverse(raw) else raw;
                if (mask == 0) {
                    i += 16;
                    continue;
                }
                i += @ctz(mask);
                if (s[i] == '"') {
                    in_string = false;
                    i += 1;
                    break;
                }
                i += 2;
            } else {
                while (i < s.len) {
                    const c = s[i];
                    if (c == '"') {
                        in_string = false;
                        i += 1;
                        break;
                    }
                    if (c == '\\') {
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
            }
            continue;
        }
        while (i + 16 <= s.len) {
            const v: V16 = s[i..][0..16].*;
            const folded = v | v_case;
            const hit = (v == v_quote) | (folded == v_open) | (folded == v_close);
            const raw: u16 = @bitCast(hit);
            const mask = if (comptime builtin.cpu.arch.endian() == .big) @bitReverse(raw) else raw;
            if (mask == 0) {
                i += 16;
                continue;
            }
            i += @ctz(mask);
            const c = s[i];
            i += 1;
            switch (c) {
                '"' => {
                    in_string = true;
                    break;
                },
                '{', '[' => {
                    depth += 1;
                    if (depth > limit) return true;
                },
                '}', ']' => depth -|= 1,
                else => unreachable,
            }
        } else {
            while (i < s.len) {
                const c = s[i];
                i += 1;
                switch (c) {
                    '"' => {
                        in_string = true;
                        break;
                    },
                    '{', '[' => {
                        depth += 1;
                        if (depth > limit) return true;
                    },
                    '}', ']' => depth -|= 1,
                    else => {},
                }
            }
        }
    }
    return false;
}

/// A message as a template reads it, its keys in the order a chat template's JSON has them. `content` is null when
/// there is none, never absent; an absent optional is an absent key.
const TemplateMessage = struct {
    role: []const u8,
    content: Content,
    tool_calls: ?[]const TemplateCall = null,
    tool_call_id: ?[]const u8 = null,
    /// Reasoning a client round-trips on an assistant turn; absent, not null, when there is none: templates gate on
    /// `message.reasoning_content is string`, and a null would still pass an `is defined` check.
    reasoning_content: ?[]const u8 = null,
    /// DeepSeek-V4.1's quick instruction; absent, not null, unless the client set it (the template gates on
    /// `m['task'] is defined and m['task'] is not none`).
    task: ?[]const u8 = null,

    const Content = union(enum) { text: template_engine.Str, parts: []const Part, none };
    /// A vision template's part list: text pieces, and a placeholder where each image or video sits.
    const Part = union(enum) { text: struct { type: []const u8 = "text", text: template_engine.Str }, media: struct { type: []const u8 } };
};

const TemplateCall = struct {
    type: []const u8 = "function",
    /// A template that names a tool RESULT by matching `message.tool_call_id` against the call's `id` needs it.
    id: ?[]const u8 = null,
    function: struct { name: []const u8, arguments: Arguments },
};

/// A call's arguments: the JSON object the client sent, kept as text beside the value the engine read from it.
/// Templates iterate `arguments|items`, so anything but an object (empty, null, an array, a scalar, malformed or
/// over-nested text) is `{}`; a repeated key is read as `json.loads` reads it, its last value winning.
const Arguments = struct {
    text: []const u8,
    value: template_engine.Value,

    pub fn templateValue(self: Arguments) template_engine.Value {
        return self.value;
    }

    pub fn templateText(self: Arguments) []const u8 {
        return self.text;
    }

    fn of(arena: std.mem.Allocator, text: []const u8, origin: template_engine.Origin) error{OutOfMemory}!Arguments {
        if (!jsonNestingExceeds(text, max_json_nesting)) if (template_engine.fromJson(arena, text, origin)) |v| {
            if (v == .dict) return .{ .text = text, .value = v };
        } else |e| if (e == error.OutOfMemory) return error.OutOfMemory;
        const empty = try arena.create(template_engine.Dict);
        empty.* = .{};
        return .{ .text = "{}", .value = .{ .dict = empty } };
    }
};

/// `s`, or where it holds ill-formed UTF-8 a copy with U+FFFD for each bad sequence: the engine reads only valid
/// UTF-8 (a JSON string never held anything else).
fn utf8Text(arena: std.mem.Allocator, s: []const u8) error{OutOfMemory}![]const u8 {
    const I32 = @Vector(32, i8);
    const v_zero: I32 = @splat(0);
    var i: usize = 0;
    while (i < s.len) {
        if (i + 32 <= s.len) {
            const v: I32 = @bitCast(s[i..][0..32].*);
            if (!@reduce(.Or, v < v_zero)) {
                i += 32;
                continue;
            }
            const raw: u32 = @bitCast(v < v_zero);
            const mask = if (comptime builtin.cpu.arch.endian() == .big) @bitReverse(raw) else raw;
            i += @ctz(mask);
        } else if (s[i] < 0x80) {
            i += 1;
            continue;
        }
        const seq = utf8_seq.utf8Next(s, i);
        if (!seq.valid) break;
        i = seq.end;
    } else return s;

    var out = try std.ArrayList(u8).initCapacity(arena, s.len + 2);
    out.appendSliceAssumeCapacity(s[0..i]);
    while (i < s.len) {
        const ascii_start = i;
        while (i + 32 <= s.len) {
            const v: I32 = @bitCast(s[i..][0..32].*);
            if (!@reduce(.Or, v < v_zero)) {
                i += 32;
                continue;
            }
            const raw: u32 = @bitCast(v < v_zero);
            const mask = if (comptime builtin.cpu.arch.endian() == .big) @bitReverse(raw) else raw;
            i += @ctz(mask);
            break;
        } else {
            while (i < s.len and s[i] < 0x80) : (i += 1) {}
        }
        if (i > ascii_start) try out.appendSlice(arena, s[ascii_start..i]);
        if (i >= s.len) break;
        const seq = utf8_seq.utf8Next(s, i);
        try out.appendSlice(arena, if (seq.valid) s[i..seq.end] else "\u{FFFD}");
        i = seq.end;
    }
    return out.items;
}

/// Who wrote a message's text: an assistant turn is the model's earlier output, any other the client's.
fn messageOrigin(role: []const u8) template_engine.Origin {
    return if (std.mem.eql(u8, role, "assistant")) .assistant else .input;
}

/// `messages` as a template reads them; an image becomes `image_atom` where it sits when the template takes
/// `content` as one string (DeepSeek-V4.1).
fn templateMessages(arena: std.mem.Allocator, messages: []const Message, image_atom: ?[]const u8) error{OutOfMemory}![]const TemplateMessage {
    const out = try arena.alloc(TemplateMessage, messages.len);
    for (messages, out) |msg, *t| {
        t.* = .{
            .role = try utf8Text(arena, msg.role),
            .content = try templateContent(arena, msg, image_atom),
            .tool_call_id = if (msg.tool_call_id) |id| try utf8Text(arena, id) else null,
            .reasoning_content = if (msg.reasoning_content) |rc| try utf8Text(arena, rc) else null,
            .task = if (msg.task) |task| try utf8Text(arena, task) else null,
        };
        if (msg.tool_calls) |tcs| {
            const calls = try arena.alloc(TemplateCall, tcs.len);
            for (tcs, calls) |tc, *c| c.* = .{
                .id = if (tc.id.len > 0) try utf8Text(arena, tc.id) else null,
                .function = .{ .name = try utf8Text(arena, tc.name), .arguments = try Arguments.of(arena, tc.arguments, messageOrigin(msg.role)) },
            };
            t.tool_calls = calls;
        }
    }
    return out;
}

fn templateContent(arena: std.mem.Allocator, msg: Message, image_atom: ?[]const u8) error{OutOfMemory}!TemplateMessage.Content {
    if (msg.media_parts) |parts| if (parts.len > 0) {
        if (image_atom) |atom| return .{ .text = try atomContent(arena, msg, parts, atom) };
        return .{ .parts = try contentParts(arena, msg, parts) };
    };
    return if (msg.content.len > 0) .{ .text = try contentText(arena, msg, 0, msg.content.len) } else .none;
}

/// `msg`'s content with who wrote each byte: the role, or as the server recorded it (`Message.content_origins`).
fn contentSpans(msg: Message) template_engine.Str {
    const runs = msg.content_origins orelse return .{ .bytes = msg.content, .origin = messageOrigin(msg.role) };
    var origin: template_engine.Origin = .template;
    for (runs) |r| origin = origin.strictest(r.origin);
    return .{ .bytes = msg.content, .origin = origin, .runs = runs };
}

/// Bytes `from..to` of `msg`'s content as a template reads them (`utf8Text`), each with who wrote it. A piece the
/// server put together is mended run by run: its own text is ASCII, so a bad sequence never crosses a run.
fn contentText(arena: std.mem.Allocator, msg: Message, from: usize, to: usize) error{OutOfMemory}!template_engine.Str {
    const piece = try contentSpans(msg).slice(arena, from, to);
    const text = try utf8Text(arena, piece.bytes);
    if (text.ptr == piece.bytes.ptr) return piece;
    if (piece.runs.len == 0) return piece.derive(text);
    var mended: template_engine.Builder = .{};
    var start: usize = 0;
    for (piece.runs) |run| {
        try mended.appendBytes(arena, try utf8Text(arena, piece.bytes[start..run.end]), run.origin);
        start = run.end;
    }
    return mended.str();
}

/// `content` as the typed part list vision templates render, each media part a `{"type":"image"|"video"}`
/// placeholder at its offset.
fn contentParts(arena: std.mem.Allocator, msg: Message, parts: []const MediaPart) error{OutOfMemory}![]const TemplateMessage.Part {
    const content = msg.content;
    var out = std.ArrayList(TemplateMessage.Part).empty;
    var from: usize = 0;
    for (parts) |p| {
        const at = @max(from, @min(p.at, content.len));
        if (at > from) {
            try out.append(arena, .{ .text = .{ .text = try contentText(arena, msg, from, at) } });
            from = at;
        }
        try out.append(arena, .{ .media = .{ .type = @tagName(p.kind) } });
    }
    if (from < content.len) try out.append(arena, .{ .text = .{ .text = try contentText(arena, msg, from, content.len) } });
    return out.items;
}

/// `content` as one string for a template that has no part list: an `atom` for each image at its offset, the
/// text around them, all joined by blank lines. Video has no atom there and is dropped. The atom and the blank lines
/// are the server's.
fn atomContent(arena: std.mem.Allocator, msg: Message, parts: []const MediaPart, atom: []const u8) error{OutOfMemory}!template_engine.Str {
    const content = msg.content;
    const safe_atom = try utf8Text(arena, atom);
    var text: template_engine.Builder = .{};
    var from: usize = 0;
    for (parts) |p| {
        const at = @max(from, @min(p.at, content.len));
        if (p.kind != .image) continue;
        if (at > from) try appendJoined(arena, &text, try contentText(arena, msg, from, at));
        try appendJoined(arena, &text, .{ .bytes = safe_atom });
        from = at;
    }
    if (from < content.len) try appendJoined(arena, &text, try contentText(arena, msg, from, content.len));
    return text.str();
}

fn appendJoined(allocator: std.mem.Allocator, text: *template_engine.Builder, piece: template_engine.Str) error{OutOfMemory}!void {
    if (text.bytes.items.len > 0) try text.appendBytes(allocator, "\n\n", .template);
    try text.append(allocator, piece);
}

/// What a template reads besides its messages and tools, in the order a chat template's context has them: the turn
/// tokens, the thinking switch, and the effort key of the template's dialect (`templateSettings`).
const Settings = struct {
    bos_token: ?[]const u8 = null,
    eos_token: ?[]const u8 = null,
    enable_thinking: bool,
    reasoning_effort: Effort,
    thinking_mode: ?[]const u8 = null,
    preserve_thinking: ?bool = null,
    /// Alternate spelling of `preserve_thinking`; set only for a template that reads that name.
    preserved_thinking: ?bool = null,

    const Effort = union(enum) { word: []const u8, budget: i64 };

    /// Every field, unambiguously: the probe memo's key.
    fn key(self: *const Settings, allocator: std.mem.Allocator) ![]u8 {
        var buf = std.ArrayList(u8).empty;
        errdefer buf.deinit(allocator);
        for ([_]?[]const u8{ self.bos_token, self.eos_token, self.thinking_mode }) |t| {
            if (t) |x| try buf.print(allocator, "{d}:{s}", .{ x.len, x }) else try buf.append(allocator, '-');
        }
        const keep: u8 = if (self.preserve_thinking) |k| @intFromBool(k) else 2;
        const kept: u8 = if (self.preserved_thinking) |k| @intFromBool(k) else 2;
        try buf.print(allocator, "{d}{d}{d}", .{ @intFromBool(self.enable_thinking), keep, kept });
        switch (self.reasoning_effort) {
            .word => |w| try buf.print(allocator, "{d}:{s}", .{ w.len, w }),
            .budget => |n| try buf.print(allocator, "#{d};", .{n}),
        }
        return buf.toOwnedSlice(allocator);
    }
};

/// A render's context (`template.Context`): built in the render's arena for each render, so a template that changes
/// a list changes only its own copy. It references `messages` and `tools`, which outlive the render.
const RenderContext = struct {
    messages: []const Message,
    image_atom: ?[]const u8 = null,
    /// The request's tool list as JSON text; null or empty, the template gets no `tools`.
    tools: ?[]const u8 = null,
    settings: *const Settings,
    /// The facts of the template rendering this context: `renderEngine` sets them.
    facts: *const Facts = &no_facts,

    fn context(self: *const RenderContext) template_engine.Context {
        return .{ .ptr = self, .build = build };
    }

    fn build(ptr: *const anyopaque, arena: std.mem.Allocator, diag: *template_engine.Diagnostic) template_engine.Error!template_engine.Vars {
        const self: *const RenderContext = @ptrCast(@alignCast(ptr));
        // `templateMessages` validates/mends every string field via `utf8Text`, so `fromStructAssumeUtf8` avoids a
        // redundant second full-prompt UTF-8 pass while keeping strict validation on `settings` below.
        const typed = try templateMessages(arena, self.messages, self.image_atom);
        const list = try arena.alloc(template_engine.Value, typed.len);
        for (typed, self.messages, list) |t, m, *v| v.* = try template_engine.fromStructAssumeUtf8(arena, t, messageOrigin(m.role));
        const messages = try template_engine.fromStructAssumeUtf8(arena, @as([]const template_engine.Value, list), .template);
        var tools: ?template_engine.Value = null;
        if (self.tools) |t| if (t.len > 0) {
            tools = try template_engine.readJson(arena, t, "tools", .input, diag);
            _ = try fillToolDefKeys(arena, tools.?, self.facts);
        };
        // The turn tokens are the pack's; the effort word is what the client sent, or a word derived from it.
        const extra = try template_engine.fromInput(arena, self.settings.*, .template, "extra context", diag);
        for (extra.dict.entries.items) |*e| if (std.mem.eql(u8, e.key.str().?, "reasoning_effort")) {
            if (e.value == .string) e.value.string.origin = .input;
        };
        return .{ .messages = messages, .tools = tools, .extra = extra };
    }
};

/// Fill the OPTIONAL tool-definition keys a template reads by name (`facts`), in the parsed tool list.
///
/// `description` is optional in OpenAI's function schema and a no-arg tool needs no `parameters`, but a template that
/// renders `fn.description | tojson` hits `tojson` on Undefined, a jinja RAISE. A template that never reads the key
/// (one that dumps `tool | tojson` whole) gets the client's tool as sent, as transformers renders it. Whether a key
/// was added. The defaults are the empty ones: `""` says the client gave no description, and an empty-properties
/// object is what a no-argument tool means.
fn fillToolDefKeys(arena: std.mem.Allocator, tools: template_engine.Value, facts: *const Facts) error{OutOfMemory}!bool {
    if (tools != .list) return false;
    var changed = false;
    for (tools.list.items.items) |tool| {
        if (tool != .dict) continue;
        const function = dictField(tool.dict, "function") orelse continue;
        if (function != .dict) continue;
        const d = function.dict;
        if (facts.readsAttribute("description") and dictField(d, "description") == null) {
            try d.entries.append(arena, .{ .key = .plain("description"), .value = .plain("") });
            changed = true;
        }
        if (facts.readsAttribute("parameters") and dictField(d, "parameters") == null) {
            try d.entries.append(arena, .{ .key = .plain("parameters"), .value = try emptyParameters(arena) });
            changed = true;
        }
    }
    return changed;
}

/// `{"type": "object", "properties": {}}`: what a no-argument tool means.
fn emptyParameters(arena: std.mem.Allocator) error{OutOfMemory}!template_engine.Value {
    const properties = try arena.create(template_engine.Dict);
    properties.* = .{};
    const d = try arena.create(template_engine.Dict);
    d.* = .{};
    try d.entries.appendSlice(arena, &.{
        .{ .key = .plain("type"), .value = .plain("object") },
        .{ .key = .plain("properties"), .value = .{ .dict = properties } },
    });
    return .{ .dict = d };
}

fn dictField(d: *const template_engine.Dict, name: []const u8) ?template_engine.Value {
    for (d.entries.items) |e| if (e.key == .string and std.mem.eql(u8, e.key.string.bytes, name)) return e.value;
    return null;
}

/// Whether the template READS `reasoning_effort` — i.e. the word is a
/// BEHAVIORAL lever on this checkpoint (DeepSeek's preamble, Qwen3.8's and
/// GLM's effort arms) rather than a string we hand over and it ignores.
/// Where it is, the server must NOT also derive a token budget from the same
/// word: the budget only truncates what the client is shown, so the two
/// levers fight — pi asking for `medium` on Qwen3.8 got the model's default
/// (unguided, long) thinking AND a 2048-token display cut, then 25.9k tokens
/// of invisible generation (live 2026-08-14). An explicit
/// `reasoning_budget_tokens` or an effort table's cap is someone asking for a
/// cap on purpose and still applies.
///
/// Read on the KEY, so a family reading a different one is untouched.
pub fn templateConsumesEffort(chat_config: *const ChatConfig) bool {
    return chat_config.profile().reads_effort;
}

/// The model can produce reasoning_content: its template reads `enable_thinking` or prints a think opener (`<think>`).
pub fn templateSupportsThinking(chat_config: *const ChatConfig) bool {
    return chat_config.profile().supports_reasoning;
}

/// The one spelling of think opener the template prints. Null when it prints none, or a dynamic or conflicting one:
/// a generated tag needs one unambiguous literal spelling, else the unsupported-format fallback stays.
pub fn templateThinkOpener(chat_config: *const ChatConfig) ?[]const u8 {
    return chat_config.profile().think_opener;
}

/// OpenAI's effort vocabulary -> the scale dialect, the JSON value a `thinking_mode` encoder takes (DeepSeek-V4.1):
/// its words (low 50, high 75, max 100, default high) or a 1-100 budget for the steps between them.
fn scaleEffortFor(effort: ?[]const u8) []const u8 {
    const e = effort orelse return "\"high\"";
    // A table's value on the 1-100 scale; the encoder's own three steps go as its words.
    if (std.fmt.parseInt(u8, e, 10)) |n| {
        if (e[0] != '+' and n >= 1 and n <= 100) return switch (n) {
            50 => "\"low\"",
            75 => "\"high\"",
            100 => "\"max\"",
            else => effort_mod.scaleText(n),
        };
    } else |_| {}
    if (std.mem.eql(u8, e, "none") or std.mem.eql(u8, e, "minimal") or std.mem.eql(u8, e, "low")) return "\"low\"";
    if (std.mem.eql(u8, e, "medium")) return "62";
    if (std.mem.eql(u8, e, "xhigh")) return "87";
    if (std.mem.eql(u8, e, "max") or std.mem.eql(u8, e, "ultra")) return "\"max\"";
    return "\"high\"";
}

/// OpenAI's effort vocabulary -> the ladder dialect, xhigh|medium|low (Qwen3.8). The template
/// raise_exception's on any other string and its own default is xhigh, so an
/// absent or unrecognized effort keeps the checkpoint default. The template
/// never reads the key on its thinking-off arm, so the value is inert there.
fn ladderEffortFor(effort: ?[]const u8, enable_thinking: bool) []const u8 {
    if (!enable_thinking) return "low";
    // An ABSENT effort takes OUR default, not the checkpoint's. The template
    // defaults to xhigh, whose preamble asks the model to validate assumptions
    // and consider alternatives, and nothing bounds the result: a pi agent turn
    // that sent no effort ran 16803 reasoning tokens before the client gave up
    // (live 2026-08-14). The server-side `reasoning_effort` budget is NOT the
    // answer to that — it truncates rather than shortens, and on exhaustion the
    // model is still inside its block, so the rest of the thought streams as
    // CONTENT. Low is the only lever that makes the model itself stop early
    // ("keep your thinking brief and focused, moving directly to the
    // conclusion"). A client that wants the checkpoint default still gets it by
    // asking for it; only silence changed meaning.
    const e = effort orelse return "low";
    if (std.mem.eql(u8, e, "medium")) return "medium";
    if (std.mem.eql(u8, e, "low") or std.mem.eql(u8, e, "minimal") or std.mem.eql(u8, e, "none")) return "low";
    return "xhigh";
}

fn offLadderEffortFor(effort: ?[]const u8, enable_thinking: bool) []const u8 {
    if (!enable_thinking) return "off";
    const e = effort orelse return "high";
    if (std.mem.eql(u8, e, "low") or std.mem.eql(u8, e, "minimal")) return "low";
    if (std.mem.eql(u8, e, "xhigh") or std.mem.eql(u8, e, "max")) return "xhigh";
    return "high";
}

/// `effort` is the client's raw `reasoning_effort` string (null when the
/// request didn't send one). The scale, ladder and word dialects each map it into their template; any other
/// template keeps a fixed vocabulary.
fn templateSettings(allocator: std.mem.Allocator, chat_config: *const ChatConfig, enable_thinking: bool, effort: ?[]const u8) !Settings {
    var own: ?*Compiled = null;
    defer if (own) |c| c.deinit(allocator);
    const p = &(try templatesOf(allocator, chat_config, &own)).profile;
    // Templates that ignore `reasoning_effort` get high/no_think. The families
    // that read it each have their own vocabulary (GLM's free word, Qwen3.8's
    // xhigh|medium|low, DeepSeek's low|high|max) and raise on any other string:
    // a raise swaps in fallbackFormatChat (wrong-family tags), so every one is
    // mapped below instead of sent the default.
    const reasoning_effort: Settings.Effort = switch (p.effort_dialect) {
        // Sushi defaults to high; depth is a prompt instruction, never a token cap.
        .effort_words => .{ .word = effort orelse "high" },
        // V4.1 renders a numeric budget for every thinking turn, on its own ladder.
        .scale_style => scaleEffort(scaleEffortFor(effort)),
        // Qwen4's vocabulary (`xhigh|high|low|off`): `enable_thinking=false` requires `off`, and default thinking is `high`.
        .effort_off_ladder => .{ .word = offLadderEffortFor(effort, enable_thinking) },
        // Qwen3.8's vocabulary, keyed on the literal 'xhigh': every 3.8 template raises on OpenAI's "high".
        .effort_ladder => .{ .word = ladderEffortFor(effort, enable_thinking) },
        // no_think|high|max templates: the arm's word as the effort table sends it (xhigh and max send max).
        .no_think_word => .{ .word = if (enable_thinking) effort orelse "high" else "no_think" },
        // Both templates take the effort word directly and have no thinking-off switch.
        .reasoning_header, .model_settings_effort => .{ .word = effort orelse "high" },
        .default => .{ .word = if (enable_thinking) "high" else "no_think" },
    };
    return .{
        .bos_token = chat_config.bos_token,
        .eos_token = chat_config.eos_token,
        .enable_thinking = enable_thinking,
        .reasoning_effort = reasoning_effort,
        // DeepSeek-V4.1's template switches on `thinking_mode` ("chat"|"thinking", the reference encoder's own
        // vocabulary). Only set when the template reads it — other families never see the key.
        .thinking_mode = if (p.scale_style) (if (enable_thinking) "thinking" else "chat") else null,
        .preserve_thinking = if (p.reads_preserve_thinking) chat_config.preserve_thinking else null,
        .preserved_thinking = if (p.reads_preserved_thinking) chat_config.preserve_thinking else null,
    };
}

/// A scale value as `scaleEffortFor` spells it in JSON: a quoted word or a budget.
fn scaleEffort(text: []const u8) Settings.Effort {
    if (text[0] == '"') return .{ .word = text[1 .. text.len - 1] };
    return .{ .budget = std.fmt.parseInt(i64, text, 10) catch unreachable };
}

/// What Qwen's template raises for a conversation with no user turn to answer (a system-only or assistant-only chat).
const NO_USER_QUERY_RAISE = "No user query found in messages.";
comptime {
    // Matched whole against the diagnostic, which keeps the first `buf.len` bytes of a raise.
    std.debug.assert(NO_USER_QUERY_RAISE.len <= @typeInfo(@FieldType(template_engine.Diagnostic, "buf")).array.len);
}

pub const RefusalTls = struct {
    template_buf: [160]u8 = undefined,
    template_len: usize = 0,
    role_buf: [32]u8 = undefined,
    role_len: usize = 0,
    task_buf: [192]u8 = undefined,
    task_len: usize = 0,
};
pub const refusal_tls = shared_cell.SharedThreadLocalOwned(.engine, RefusalTls, "chat_refusal_tls", .{});
inline fn refusalTls() *RefusalTls {
    return refusal_tls.get();
}

/// Why the last render on this thread was refused; the HTTP error names it.
pub fn templateRefusal() []const u8 {
    const t = refusalTls();
    return t.template_buf[0..t.template_len];
}

/// The start of the role the last refused render on this thread named (`ChatRoleUnknown`).
pub fn roleRefusal() []const u8 {
    const t = refusalTls();
    return t.role_buf[0..t.role_len];
}

fn refuseRole(role: []const u8) error{ChatRoleUnknown} {
    const t = refusalTls();
    t.role_len = @min(role.len, t.role_buf.len);
    @memcpy(t.role_buf[0..t.role_len], role[0..t.role_len]);
    return error.ChatRoleUnknown;
}

/// Why the last refused render on this thread refused a message's `task` (`ChatTaskUnsupported`): the field an arch
/// without one does not render, or a role the encoder never reads it on.
pub fn taskRefusal() []const u8 {
    const t = refusalTls();
    return t.task_buf[0..t.task_len];
}

fn refuseTask(comptime fmt: []const u8, args: anytype) error{ChatTaskUnsupported} {
    const t = refusalTls();
    const s = std.fmt.bufPrint(&t.task_buf, fmt, args) catch blk: {
        const fixed = "a message task is not rendered by this model's chat template";
        @memcpy(t.task_buf[0..fixed.len], fixed);
        break :blk t.task_buf[0..fixed.len];
    };
    t.task_len = s.len;
    return error.ChatTaskUnsupported;
}

fn refuseTemplate(reason: []const u8) error{ChatTemplateUnusable} {
    const t = refusalTls();
    if (reason.len > t.template_buf.len) log.warn("[template] a refusal of {d} bytes is past its {d}-byte store: the client reads its start\n", .{ reason.len, t.template_buf.len });
    t.template_len = @min(reason.len, t.template_buf.len);
    @memcpy(t.template_buf[0..t.template_len], reason[0..t.template_len]);
    return error.ChatTemplateUnusable;
}

/// The fallback format is ChatML, so only a model whose turns end with `<|im_end|>` may use it.
fn fallbackIsChatMl(chat_config: *const ChatConfig) bool {
    const eos = chat_config.eos_token orelse return false;
    return std.mem.indexOf(u8, eos, "<|im_end|>") != null;
}

/// Fallback chat formatting (ChatML) for when Jinja rendering fails.
fn fallbackFormatChat(
    allocator: std.mem.Allocator,
    messages: []const Message,
    chat_config: *const ChatConfig,
    tools_json: ?[]const u8,
    tool_choice_instruction: ?[]const u8,
    enable_thinking: bool,
) !Spans {
    var result: template_engine.Builder = .{};
    errdefer result.deinit(allocator);
    // It writes the request's fields itself, so it mends them as the engine does what it reads.
    var mend = std.heap.ArenaAllocator.init(allocator);
    defer mend.deinit();
    const ma = mend.allocator();
    const t = struct {
        fn text(a: std.mem.Allocator, b: *template_engine.Builder, bytes: []const u8) !void {
            try b.appendBytes(a, bytes, .template);
        }
    }.text;

    const has_system = messages.len > 0 and std.mem.eql(u8, messages[0].role, "system");

    if (tools_json != null and !has_system) {
        try t(allocator, &result, "<|im_start|>system\n");
        try appendToolPrompt(allocator, &result, tools_json.?, tool_choice_instruction);
        try t(allocator, &result, "<|im_end|>\n");
    }

    for (messages) |msg| {
        if (std.mem.eql(u8, msg.role, "system") and tools_json != null) {
            try t(allocator, &result, "<|im_start|>system\n");
            try result.append(allocator, try contentText(ma, msg, 0, msg.content.len));
            try t(allocator, &result, "\n\n");
            try appendToolPrompt(allocator, &result, tools_json.?, tool_choice_instruction);
            try t(allocator, &result, "<|im_end|>\n");
        } else if (std.mem.eql(u8, msg.role, "assistant") and msg.tool_calls != null) {
            try t(allocator, &result, "<|im_start|>assistant\n");
            if (msg.content.len > 0) {
                try result.append(allocator, try contentText(ma, msg, 0, msg.content.len));
                try t(allocator, &result, "\n");
            }
            for (msg.tool_calls.?) |tc| {
                const esc_name = try json_text.innerAlloc(ma, tc.name);
                const args_text = (try Arguments.of(ma, try utf8Text(ma, tc.arguments), .assistant)).text;
                try t(allocator, &result, "<tool_call>\n");
                try t(allocator, &result, "{\"name\": \"");
                try result.appendBytes(allocator, esc_name, .assistant);
                try t(allocator, &result, "\", \"arguments\": ");
                try result.appendBytes(allocator, args_text, .assistant);
                try t(allocator, &result, "}\n</tool_call>");
            }
            try t(allocator, &result, "<|im_end|>\n");
        } else if (std.mem.eql(u8, msg.role, "tool")) {
            try t(allocator, &result, "<|im_start|>user\n");
            try t(allocator, &result, "<tool_response>\n");
            try result.append(allocator, try contentText(ma, msg, 0, msg.content.len));
            try t(allocator, &result, "\n</tool_response>");
            try t(allocator, &result, "<|im_end|>\n");
        } else {
            try t(allocator, &result, "<|im_start|>");
            try result.appendBytes(allocator, try utf8Text(ma, msg.role), messageOrigin(msg.role));
            try t(allocator, &result, "\n");
            try result.append(allocator, try contentText(ma, msg, 0, msg.content.len));
            try t(allocator, &result, "<|im_end|>\n");
        }
    }
    try t(allocator, &result, "<|im_start|>assistant\n");
    var own: ?*Compiled = null;
    defer if (own) |c| c.deinit(allocator);
    if ((try templatesOf(allocator, chat_config, &own)).profile.reads_enable_thinking) {
        if (enable_thinking) {
            try t(allocator, &result, "<think>\n");
        } else {
            try t(allocator, &result, "<think>\n\n</think>\n\n");
        }
    }

    return ownBuilt(allocator, &result);
}

const self_mod = @This();

pub const test_hooks = if (builtin.is_test) struct {
    pub const Tpl = self_mod.Tpl;
    pub const Probe = self_mod.Probe;
    pub const ProbeMemo = self_mod.ProbeMemo;
    pub const Settings = self_mod.Settings;
    pub const chatTemplateFromValue = self_mod.chatTemplateFromValue;
    pub const collapseDoubledThinkTags = self_mod.collapseDoubledThinkTags;
    pub const templateProbeRender = self_mod.templateProbeRender;
    pub const renderProbeFresh = self_mod.renderProbeFresh;
    pub const extraJsonForTest = self_mod.extraJsonForTest;
    pub const keepsEveryByte = self_mod.keepsEveryByte;
    pub const messagesHaveToolContent = self_mod.messagesHaveToolContent;
    pub const fillToolDefKeys = self_mod.fillToolDefKeys;
    pub const scaleEffortFor = self_mod.scaleEffortFor;
    pub const templateSettings = self_mod.templateSettings;
    pub const utf8Text = self_mod.utf8Text;
    pub const fallbackFormatChat = self_mod.fallbackFormatChat;
    pub const probe_memo_cap = self_mod.ProbeMemo.cap;
    pub fn tplInit(allocator: std.mem.Allocator, text: []const u8, at_load: bool) !self_mod.Tpl {
        return self_mod.Tpl.init(allocator, text, at_load);
    }
    pub fn tplDeinit(self: *self_mod.Tpl) void {
        self.deinit();
    }
    pub fn compiledInit(allocator: std.mem.Allocator, text: []const u8, at_load: bool, model_type: ?[]const u8) !*Compiled {
        return Compiled.init(allocator, text, at_load, model_type);
    }
    pub fn compiledDeinit(self: *Compiled, allocator: std.mem.Allocator) void {
        self.deinit(allocator);
    }
    pub fn probeMemoClear(self: *self_mod.ProbeMemo) void {
        self.clear();
    }
} else struct {};
