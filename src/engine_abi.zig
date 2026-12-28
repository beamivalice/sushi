//! Sushi's engine table, version 1: the extern layouts Sushi's
//! engine dylib (`engine_dylib.zig`) exports under `entry_symbol`. Pointers Sushi never reads are opaque; every
//! offset is pinned by the test below against the host's own pins. Std only.

const std = @import("std");

pub const version: u32 = 1;
/// The one symbol an engine exports: its `Engine` table.
pub const entry_symbol = "sushi_engine_v1";
pub const no_token: u32 = 0xffff_ffff;

pub fn Span(comptime T: type) type {
    return extern struct {
        ptr: ?[*]const T = null,
        len: usize = 0,

        pub fn of(s: []const T) @This() {
            return .{ .ptr = s.ptr, .len = s.len };
        }
        pub fn slice(self: @This()) []const T {
            return if (self.ptr) |p| p[0..self.len] else &.{};
        }
    };
}

/// UTF-8, never NUL-terminated.
pub const Str = Span(u8);

/// `why` is static text: the host reads it after the call returns.
pub const Verdict = extern struct {
    code: Code = .ok,
    why: Str = .{},

    pub const Code = enum(u8) { ok, unsupported, too_large, busy, failed };

    pub fn refuse(code: Code, comptime why: []const u8) Verdict {
        return .{ .code = code, .why = Str.of(why) };
    }
};

pub const Caps = packed struct(u64) {
    penalties: bool = false,
    logit_bias: bool = false,
    logprobs: bool = false,
    grammar: bool = false,
    think_budget: bool = false,
    tool_gate: bool = false,
    images: bool = false,
    video: bool = false,
    audio: bool = false,
    embed: bool = false,
    decide: bool = false,
    owns_tokenizer: bool = false,
    owns_template: bool = false,
    batches: bool = false,
    drafts: bool = false,
    prefix_cache: bool = false,
    distributed: bool = false,
    prompt_logprobs: bool = false,
    _: u46 = 0,
};

pub const Threading = enum(u8) { own_thread, host_gpu_thread };

pub const Host = extern struct {
    size: u32 = @sizeOf(Host),
    ctx: *anyopaque,
    log: *const fn (ctx: *anyopaque, level: u8, msg: Str) callconv(.c) void,
    wake: *const fn (ctx: *anyopaque) callconv(.c) void,
    progress: ?*const anyopaque = null,
};

pub const Open = extern struct {
    size: u32 = @sizeOf(Open),
    model_dir: Str,
    model_type: Str,
    config_json: Str,
    context: u32, // 0 = the engine's own
    max_concurrent: u32,
    memory_budget: u64,
    settings_json: Str,
    options_json: Str,
    host: *const Host,
};

pub const Info = extern struct {
    size: u32 = @sizeOf(Info),
    name: Str,
    version: Str,
    caps: Caps,
    threading: Threading,
    context_window: u32, // prompt + reply
    max_concurrent: u32,
    embedding_dims: u32,
    eos: Span(u32),
    startup: Str,
    vocab_size: u32 = 0,
};

pub const Bias = extern struct { token: u32, bias: f32 };

pub const Sampling = extern struct {
    temperature: f32 = 1,
    top_p: f32 = 1,
    top_k: u32 = 0,
    min_p: f32 = 0,
    seed: u64 = 0,
    seeded: bool = false,
    repeat_penalty: f32 = 1,
    frequency_penalty: f32 = 0,
    presence_penalty: f32 = 0,
    logit_bias: Span(Bias) = .{},
};

pub const MediaKind = enum(u8) { image, video_frame, audio };

pub const Media = extern struct {
    kind: MediaKind,
    at: u32, // the first token of its run in the prompt
    width: u32,
    height: u32,
    data: Span(u8), // an image: RGB8, row-major
    hash: u64,
};

pub const CacheHint = extern struct {
    history_len: u32 = 0,
    key: u64 = 0,
    keep: bool = true,
    cold: bool = false,
};

/// Valid only during `submit`.
pub const Request = extern struct {
    size: u32 = @sizeOf(Request),
    prompt: Span(u32),
    media: Span(Media) = .{},
    max_tokens: u32,
    sampling: Sampling = .{},
    eos: Span(u32) = .{}, // empty: the request ignores EOS
    logprobs: u8 = 0,
    grammar: ?*const anyopaque = null,
    think: ?*const anyopaque = null,
    tool_gate: ?*const anyopaque = null,
    cache: CacheHint = .{},
    background: bool = false,
    options_json: Str = .{},
    no_drafts: bool = false,
    prompt_logprobs: bool = false,
};

pub const Logprob = extern struct { token: u32, logprob: f32, top: Span(Bias) };

pub const Stats = extern struct {
    size: u32 = @sizeOf(Stats),
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    prefill_ns: u64 = 0,
    decode_ns: u64 = 0,
    spec_mode: Str = .{},
    telemetry_json: Str = .{},
};

pub const EventKind = enum(u8) { prefilled, tokens, finished, audio };
pub const Reason = enum(u8) { stop, length, cancelled, failed };

/// Per request: at most one `prefilled`, then `tokens`*, then exactly one `finished`, last.
pub const Event = extern struct {
    size: u32 = @sizeOf(Event),
    kind: EventKind,
    cached: u32 = 0,
    tokens: Span(u32) = .{},
    logprobs: Span(Logprob) = .{},
    reason: Reason = .stop,
    stats: ?*const Stats = null,
    verdict: Verdict = .{},
    prompt_tokens: u32 = 0,
    prompt_logprobs: Span(Logprob) = .{},
    constraint_at: u32 = std.math.maxInt(u32),
    constraint_offset: u32 = 0,
    finish_details: Str = .{},
    loop_trim_start: u64 = std.math.maxInt(u64),
    refused_needed: u64 = 0,
    refused_available: u64 = 0,
    codes: Span(u32) = .{},
    samples: Span(f32) = .{},
    sample_rate: u32 = 0,
};

/// `stop` ends the request as `finished(stop)` after this round.
pub const Action = enum(u8) { go, stop };

pub const Sink = extern struct {
    ctx: *anyopaque,
    event: *const fn (ctx: *anyopaque, id: u64, ev: *const Event) callconv(.c) Action,
};

pub const Status = extern struct { size: u32 = @sizeOf(Status), running: u32 = 0, waiting: u32 = 0, decode_tps: f64 = 0, prefill_tps: f64 = 0 };
pub const Memory = extern struct { size: u32 = @sizeOf(Memory), active: u64 = 0, cache: u64 = 0, peak: u64 = 0 };

pub const Engine = extern struct {
    size: u32 = @sizeOf(Engine),
    version: u32 = version,
    probe: *const fn (model_dir: Str, config_json: Str, out: *Verdict) callconv(.c) bool,
    load_bytes: *const fn (o: *const Open, bytes: *u64) callconv(.c) Verdict,
    open: *const fn (o: *const Open, info: *Info, out: *Verdict) callconv(.c) ?*anyopaque,
    close: *const fn (e: *anyopaque) callconv(.c) void,
    submit: *const fn (e: *anyopaque, id: u64, r: *const Request, sink: Sink) callconv(.c) Verdict,
    cancel: *const fn (e: *anyopaque, id: u64) callconv(.c) void,
    step: ?*const anyopaque = null,
    status: *const fn (e: *anyopaque, out: *Status) callconv(.c) void,
    memory: *const fn (e: *anyopaque, out: *Memory) callconv(.c) void,
    report_json: ?*const anyopaque = null,
    trim: ?*const anyopaque = null,
    /// The prompt tokens one media item takes in place of its placeholder; 0 = this model does not take it.
    media_rows: ?*const fn (e: *anyopaque, m: *const Media) callconv(.c) u32 = null,
    embed: ?*const anyopaque = null,
    decide: ?*const anyopaque = null,
    tokenize: ?*const anyopaque = null,
    token_bytes: ?*const anyopaque = null,
    chat_template: ?*const anyopaque = null,
    render: ?*const anyopaque = null,
    admission: ?*const anyopaque = null,
    context_for: ?*const anyopaque = null,
};

/// The capabilities `r` asks for; a field at its neutral value asks for nothing.
pub fn needs(r: *const Request) Caps {
    var c: Caps = .{
        .penalties = r.sampling.repeat_penalty != 1 or r.sampling.frequency_penalty != 0 or r.sampling.presence_penalty != 0,
        .logit_bias = r.sampling.logit_bias.len > 0,
        .logprobs = r.logprobs > 0,
        .grammar = r.grammar != null,
        .think_budget = r.think != null,
        .tool_gate = r.tool_gate != null,
        .prompt_logprobs = r.prompt_logprobs,
    };
    for (r.media.slice()) |m| switch (m.kind) {
        .image => c.images = true,
        .video_frame => c.video = true,
        .audio => c.audio = true,
    };
    return c;
}

/// The refusal naming the first capability `need` asks that `have` lacks; null when served.
pub fn refusal(have: Caps, need: Caps) ?Verdict {
    const info = @typeInfo(Caps).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        if (T == bool and @field(need, name) and !@field(have, name))
            return Verdict.refuse(.unsupported, "Caps." ++ name ++ " is not declared by this engine for this model");
    }
    return null;
}

const testing = std.testing;

fn expectLayout(comptime T: type, size: usize, offsets: anytype) !void {
    try testing.expectEqual(size, @sizeOf(T));
    inline for (@typeInfo(@TypeOf(offsets)).@"struct".field_names) |name| {
        try testing.expectEqual(@as(usize, @field(offsets, name)), @offsetOf(T, name));
    }
}

test "engine abi: every layout matches mlx-serve's version 1 pins" {
    try expectLayout(Str, 16, .{ .ptr = 0, .len = 8 });
    try expectLayout(Verdict, 24, .{ .code = 0, .why = 8 });
    try expectLayout(Host, 40, .{ .size = 0, .ctx = 8, .log = 16, .wake = 24, .progress = 32 });
    try expectLayout(Open, 112, .{ .size = 0, .model_dir = 8, .model_type = 24, .config_json = 40, .context = 56, .max_concurrent = 60, .memory_budget = 64, .settings_json = 72, .options_json = 88, .host = 104 });
    try expectLayout(Info, 104, .{ .size = 0, .name = 8, .version = 24, .caps = 40, .threading = 48, .context_window = 52, .max_concurrent = 56, .embedding_dims = 60, .eos = 64, .startup = 80, .vocab_size = 96 });
    try expectLayout(Sampling, 56, .{ .temperature = 0, .top_p = 4, .top_k = 8, .min_p = 12, .seed = 16, .seeded = 24, .repeat_penalty = 28, .frequency_penalty = 32, .presence_penalty = 36, .logit_bias = 40 });
    try expectLayout(Bias, 8, .{ .token = 0, .bias = 4 });
    try expectLayout(Media, 40, .{ .kind = 0, .at = 4, .width = 8, .height = 12, .data = 16, .hash = 32 });
    try expectLayout(CacheHint, 24, .{ .history_len = 0, .key = 8, .keep = 16, .cold = 17 });
    try expectLayout(Request, 208, .{ .size = 0, .prompt = 8, .media = 24, .max_tokens = 40, .sampling = 48, .eos = 104, .logprobs = 120, .grammar = 128, .think = 136, .tool_gate = 144, .cache = 152, .background = 176, .options_json = 184, .no_drafts = 200, .prompt_logprobs = 201 });
    try expectLayout(Logprob, 24, .{ .token = 0, .logprob = 4, .top = 8 });
    try expectLayout(Stats, 80, .{ .size = 0, .rounds = 8, .drafted = 16, .accepted = 24, .prefill_ns = 32, .decode_ns = 40, .spec_mode = 48, .telemetry_json = 64 });
    try expectLayout(Event, 200, .{ .size = 0, .kind = 4, .cached = 8, .tokens = 16, .logprobs = 32, .reason = 48, .stats = 56, .verdict = 64, .prompt_tokens = 88, .prompt_logprobs = 96, .constraint_at = 112, .constraint_offset = 116, .finish_details = 120, .loop_trim_start = 136, .refused_needed = 144, .refused_available = 152, .codes = 160, .samples = 176, .sample_rate = 192 });
    try expectLayout(Sink, 16, .{ .ctx = 0, .event = 8 });
    try expectLayout(Status, 32, .{ .size = 0, .running = 4, .waiting = 8, .decode_tps = 16, .prefill_tps = 24 });
    try expectLayout(Memory, 32, .{ .size = 0, .active = 8, .cache = 16, .peak = 24 });
    try expectLayout(Engine, 168, .{ .size = 0, .version = 4, .probe = 8, .load_bytes = 16, .open = 24, .close = 32, .submit = 40, .cancel = 48, .step = 56, .status = 64, .memory = 72, .report_json = 80, .trim = 88, .media_rows = 96, .embed = 104, .decide = 112, .tokenize = 120, .token_bytes = 128, .chat_template = 136, .render = 144, .admission = 152, .context_for = 160 });
}

test "engine abi: Caps bits, enum tags and the entry symbol are mlx-serve's" {
    const bits = .{ "penalties", "logit_bias", "logprobs", "grammar", "think_budget", "tool_gate", "images", "video", "audio", "embed", "decide", "owns_tokenizer", "owns_template", "batches", "drafts", "prefix_cache", "distributed", "prompt_logprobs" };
    inline for (bits, 0..) |name, i| try testing.expectEqual(@as(u16, i), @bitOffsetOf(Caps, name));
    try testing.expectEqual(@as(u8, 4), @intFromEnum(Verdict.Code.failed));
    try testing.expectEqual(@as(u8, 2), @intFromEnum(EventKind.finished));
    try testing.expectEqual(@as(u8, 3), @intFromEnum(Reason.failed));
    try testing.expectEqual(@as(u8, 1), @intFromEnum(Action.stop));
    try testing.expectEqualStrings("sushi_engine_v1", entry_symbol);
}

test "engine abi: a request is refused by the first capability it needs and the engine lacks" {
    const prompt = [_]u32{1};
    const plain: Request = .{ .prompt = .of(&prompt), .max_tokens = 1 };
    try testing.expect(refusal(.{}, needs(&plain)) == null);
    const media = [_]Media{.{ .kind = .image, .at = 0, .width = 1, .height = 1, .data = .{}, .hash = 0 }};
    const v = refusal(.{ .penalties = true }, needs(&.{ .prompt = .of(&prompt), .max_tokens = 1, .media = .of(&media), .logprobs = 2 })).?;
    try testing.expectEqual(Verdict.Code.unsupported, v.code);
    try testing.expectEqualStrings("Caps.logprobs is not declared by this engine for this model", v.why.slice());
}
