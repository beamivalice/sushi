//! Pure CLI flag/argument parsers, REPL option types, and prompt JSON body builders
//! extracted verbatim from `src/cli.zig` so `cli_dispatch.zig`, `cli_flags.zig`, and
//! `cli_serve.zig` (`host_http.o`) never import `src/cli.zig` (`host_cli_ops.o`).
const std = @import("std");
const flag_value = @import("flag_value.zig");
const model_settings = @import("model_settings.zig");
const effort_mod = @import("effort.zig");
const json_text = @import("text/json_text.zig");

/// Why a command-line argument was refused.
///
/// The old flag parser had no `else` branch: an unrecognized flag, a
/// misspelled flag, or the `--flag=value` shape it never accepted, was
/// dropped in silence. That is the worst possible outcome for a launcher: the
/// flag parses as far as the user can tell, `--help` documents it, and the
/// server boots clean while ignoring what was asked for. Rejecting loudly is
/// the whole point; the variants exist only to make the message actionable.
pub const ArgReject = enum {
    /// `--model=/path` — value welded to the flag name.
    equals_form,
    /// A flag in the LAST argv slot, so its value never arrived.
    missing_value,
    /// Not a flag we know.
    unknown,

    /// Trailing advice for the error message. Never empty.
    pub fn hint(self: ArgReject) []const u8 {
        return switch (self) {
            .equals_form => "flags take their value as a separate argument (--model <path>, not --model=<path>)",
            .missing_value => "this flag expects a value after it, or it is misspelled",
            .unknown => "see --help for the flag list",
        };
    }
};

/// Classify an argument the flag loop fell through on. `is_last` is true when
/// no value follows it (the final argv slot, or another flag next); `takes_value`
/// is true when the parser knows it as a value-taking flag — together the only
/// way a known flag reaches the else branch. An unknown flag in the last slot is
/// `.unknown`, not a flag "missing its value".
pub fn classifyUnparsedArg(arg: []const u8, is_last: bool, takes_value: bool) ArgReject {
    const is_flag = std.mem.startsWith(u8, arg, "-");
    if (is_flag and std.mem.indexOfScalar(u8, arg, '=') != null) return .equals_form;
    if (is_flag and is_last and takes_value) return .missing_value;
    return .unknown;
}

/// A launch flag's whole-number value at or above `min`; null when `text` is not one.
pub fn parseFlagInt(comptime T: type, text: []const u8, min: T) ?T {
    const n = flag_value.parseDigits(T, text) orelse return null;
    return if (n < min) null else n;
}

/// A launch flag's finite number; null when `text` is not one.
pub fn parseFlagFloat(text: []const u8) ?f32 {
    const v = std.fmt.parseFloat(f32, text) catch return null;
    return if (std.math.isFinite(v)) v else null;
}

pub const PullArgs = struct {
    model: []const u8,
    /// Explicit `--connections N` override (`1..16`); null = use persisted setting (default `2`).
    connections: ?u8 = null,
};

pub const PullArgError = error{
    MissingModel,
    UnexpectedArgument,
    MissingConnectionsValue,
    InvalidConnections,
};

/// Parses `sushi pull <model> [--connections <n>]` (flag allowed before or after `<model>`).
/// Rejects unknown flags, `--connections=N` equals form, out-of-range values, and extra positionals.
pub fn parsePullArgs(rest: []const []const u8) PullArgError!PullArgs {
    var model: ?[]const u8 = null;
    var connections: ?u8 = null;
    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        const arg = rest[i];
        if (std.mem.eql(u8, arg, "--connections")) {
            if (!flag_value.follows(rest, i)) return error.MissingConnectionsValue;
            i += 1;
            const n = flag_value.parseDigits(u8, rest[i]) orelse return error.InvalidConnections;
            if (n < model_settings.min_download_connections or n > model_settings.max_download_connections) {
                return error.InvalidConnections;
            }
            connections = n;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            return error.UnexpectedArgument;
        } else if (model == null) {
            model = arg;
        } else {
            return error.UnexpectedArgument;
        }
    }
    return .{
        .model = model orelse return error.MissingModel,
        .connections = connections,
    };
}

/// First unrecognized or extra token in `sushi pull` argv (for error reporting).
pub fn pullOffendingArg(rest: []const []const u8) []const u8 {
    var seen_model = false;
    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        const arg = rest[i];
        if (std.mem.eql(u8, arg, "--connections")) {
            if (flag_value.follows(rest, i)) i += 1;
            continue;
        }
        if (std.mem.startsWith(u8, arg, "-")) return arg;
        if (!seen_model) {
            seen_model = true;
            continue;
        }
        return arg;
    }
    return if (rest.len > 0) rest[0] else "";
}

/// The bad value passed to `--connections` (for error reporting).
pub fn pullBadConnectionsValue(rest: []const []const u8) []const u8 {
    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--connections") and flag_value.follows(rest, i)) {
            i += 1;
            const n = flag_value.parseDigits(u8, rest[i]);
            if (n == null or n.? < model_settings.min_download_connections or n.? > model_settings.max_download_connections) {
                return rest[i];
            }
        }
    }
    return "";
}

pub const ListOptions = struct {
    hf_cache: bool = false,
    include_fixtures: bool = false,
};

/// `sushi list [--hf-cache] [--include-fixtures]`
pub fn parseListArgs(rest: []const []const u8) error{UnexpectedArgument}!ListOptions {
    var opts: ListOptions = .{};
    for (rest) |arg| {
        if (std.mem.eql(u8, arg, "--hf-cache")) {
            opts.hf_cache = true;
        } else if (std.mem.eql(u8, arg, "--include-fixtures")) {
            opts.include_fixtures = true;
        } else {
            return error.UnexpectedArgument;
        }
    }
    return opts;
}

/// `~/.sushi/models/<org>/<repo>` — the single models root shared with
/// the app's DownloadManager.
pub fn modelDestPath(allocator: std.mem.Allocator, home: []const u8, repo: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}/.sushi/models/{s}", .{ home, repo });
}

pub fn modelsRootPath(allocator: std.mem.Allocator, home: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}/.sushi/models", .{home});
}

/// Inputs to "which models should this boot discover?" — see
/// `shouldDefaultModelsRoot`.
pub const RootDefaulting = struct {
    /// Invoked as `sushi serve` / `sushi run <model>` rather than flags.
    subcommand: bool,
    /// The process will serve HTTP (subcommand, or the `--serve` flag).
    serve_mode: bool,
    /// `--model <path>` (or `run <model>`) named a specific checkpoint.
    has_explicit_model: bool,
};

/// Should an unspecified `--model-dir` fall back to `~/.sushi/models`?
///
/// That path is already the single source of truth everywhere else — `pull`
/// writes there, `list` reads there, the app's DownloadManager and both
/// resolvers agree on it — so a server told to serve, but given neither a model
/// nor a directory, has exactly one sensible place to look. Without this a bare
/// `sushi --serve` discovered nothing and answered 503 to everything.
///
/// The one case that must NOT default: `--model <path> --serve`, which asked
/// for one specific model. Registering everything else on disk beside it is a
/// different server than the one requested.
pub fn shouldDefaultModelsRoot(in: RootDefaulting) bool {
    if (!in.serve_mode) return false;
    if (in.subcommand) return true; // `serve` / `run` always populate the picker
    return !in.has_explicit_model;
}

/// The absolute real path of `path` when it is a relative path naming an existing directory (resolved against the
/// cwd), else null. Everything downstream of launch takes absolute model paths only.
pub fn resolveRelativeDir(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ?[]u8 {
    if (path.len == 0 or std.fs.path.isAbsolute(path)) return null;
    var dir = std.Io.Dir.cwd().openDir(io, path, .{}) catch return null;
    defer dir.close(io);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = dir.realPath(io, &buf) catch return null;
    return allocator.dupe(u8, buf[0..n]) catch null;
}

pub const EnsureModelOptions = struct {
    /// null = follow `server.hf_cache` in model-settings.json (default off);
    /// true = `--hf-cache` flag; false = never consult HF cache.
    use_hf_cache: ?bool = null,
};

pub const Turn = struct {
    role: []const u8,
    /// Owned by the REPL history, like every field below.
    content: []const u8,
    /// Assistant turn: its OpenAI `tool_calls` array, as JSON.
    tool_calls_json: ?[]const u8 = null,
    /// Tool turn: the call it answers.
    tool_call_id: ?[]const u8 = null,
    /// data: URLs sent as image parts after the text.
    images: []const []const u8 = &.{},

    pub fn deinit(t: Turn, allocator: std.mem.Allocator) void {
        allocator.free(t.content);
        if (t.tool_calls_json) |j| allocator.free(j);
        if (t.tool_call_id) |id| allocator.free(id);
        for (t.images) |i| allocator.free(i);
        if (t.images.len > 0) allocator.free(t.images);
    }
};

/// The REPL's thinking request. `model_default` sends no thinking field.
pub const Think = union(enum) { model_default, on, effort: effort_mod.Effort };

pub const ReplOptions = struct {
    think: Think = .model_default,
    /// Client-side research tools (`repl_tools`); off unless asked for.
    tools: bool = false,
    /// `write_file` and `edit_file` inside the tools' folder; off unless asked for, and only ever
    /// offered together with `tools`.
    edit: bool = false,
    /// API key forwarded as `Authorization: Bearer` on local REPL requests (`--api-key` / `--api-key-env` / `SUSHI_API_KEY`).
    api_key: ?[]const u8 = null,
};

/// `on`/`off` for `--tool` and `/tool`.
pub fn parseToolSwitch(word: []const u8) ?bool {
    if (std.mem.eql(u8, word, "on")) return true;
    if (std.mem.eql(u8, word, "off")) return false;
    return null;
}

pub const ThinkFlag = struct { think: Think, consumed: bool };

/// `--think <effort>` requires an explicit effort word.
pub fn parseThinkFlag(next: ?[]const u8) error{Usage}!ThinkFlag {
    if (next) |w| if (effort_mod.parseEffort(w)) |e| return .{ .think = .{ .effort = e }, .consumed = true };
    return error.Usage;
}

pub fn writeEffortOptions(w: *std.Io.Writer, accepted: []const effort_mod.Effort) !void {
    const all = std.enums.values(effort_mod.Effort);
    const list = if (accepted.len > 0) accepted else all;
    for (list, 0..) |e, i| try w.print("{s}{s}", .{ if (i > 0) ", " else "", @tagName(e) });
}

/// Same text as the server's 400 (`request_policy.effortRefusal`).
pub fn writeEffortRefusal(w: *std.Io.Writer, word: []const u8, model_id: []const u8, accepted: []const effort_mod.Effort) !void {
    try w.print("reasoning effort '{s}' is not supported by {s}; use one of: ", .{ word, model_id });
    try writeEffortOptions(w, accepted);
}

pub const PromptSampling = struct { max_tokens: u32 = 100, temperature: f32 = 0, top_p: f32 = 1, top_k: u32 = 0 };

/// /v1/chat/completions request body for the REPL conversation so far;
/// `tools` is the OpenAI tools array to offer, null for none.
pub fn buildReplChatBody(allocator: std.mem.Allocator, history: []const Turn, think: Think, tools: ?[]const u8) ![]u8 {
    return buildChatBody(allocator, history, think, tools, null);
}

pub fn buildChatBody(allocator: std.mem.Allocator, history: []const Turn, think: Think, tools: ?[]const u8, sampling: ?PromptSampling) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"model\":\"sushi\",\"stream\":true,\"stream_options\":{\"include_usage\":true},");
    if (sampling) |v| try out.print(allocator, "\"max_tokens\":{d},\"temperature\":{d},\"top_p\":{d},\"top_k\":{d},\"repeat_penalty\":1,\"presence_penalty\":0,", .{ v.max_tokens, v.temperature, v.top_p, v.top_k });
    switch (think) {
        .model_default => {},
        .on => try out.appendSlice(allocator, "\"enable_thinking\":true,"),
        .effort => |e| try out.print(allocator, "\"reasoning_effort\":\"{s}\",", .{@tagName(e)}),
    }
    // With no tools offered, the server bans call markup, so earlier calls in the history cannot
    // lure the model into writing one as text.
    if (tools) |t| try out.print(allocator, "\"tools\":{s},", .{t}) else try out.appendSlice(allocator, "\"tool_choice\":\"none\",");
    try out.appendSlice(allocator, "\"messages\":[");
    for (history, 0..) |turn, i| {
        if (i > 0) try out.append(allocator, ',');
        try out.appendSlice(allocator, "{\"role\":");
        try json_text.appendJsonString(allocator, &out, turn.role);
        try out.appendSlice(allocator, ",\"content\":");
        if (turn.images.len == 0) {
            try json_text.appendJsonString(allocator, &out, turn.content);
        } else {
            try out.appendSlice(allocator, "[{\"type\":\"text\",\"text\":");
            try json_text.appendJsonString(allocator, &out, turn.content);
            try out.append(allocator, '}');
            for (turn.images) |url| {
                try out.appendSlice(allocator, ",{\"type\":\"image_url\",\"image_url\":{\"url\":");
                try json_text.appendJsonString(allocator, &out, url);
                try out.appendSlice(allocator, "}}");
            }
            try out.append(allocator, ']');
        }
        if (turn.tool_calls_json) |calls| try out.print(allocator, ",\"tool_calls\":{s}", .{calls});
        if (turn.tool_call_id) |id| {
            try out.appendSlice(allocator, ",\"tool_call_id\":");
            try json_text.appendJsonString(allocator, &out, id);
        }
        try out.append(allocator, '}');
    }
    try out.appendSlice(allocator, "]}");
    return out.toOwnedSlice(allocator);
}

pub fn isPromptFlag(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--prompt") or std.mem.eql(u8, arg, "-p");
}

pub fn buildPromptBody(allocator: std.mem.Allocator, prompt: []const u8, think: Think, sampling: PromptSampling) ![]u8 {
    return buildChatBody(allocator, &.{.{ .role = "user", .content = prompt }}, think, null, sampling);
}
