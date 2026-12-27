//! `sushi launch <agent>` — configure and launch a third-party coding
//! agent against the local server, ollama-style (issue #188).
//!
//! Configs normally use dedicated dirs or inline settings. OpenCode --persist
//! explicitly merges into the user config after backing up the original.
//!
//! Flow: probe the server; if it's down, print how to start one. Then read
//! `/v1/models`, derive each model's budget from its ADVERTISED context
//! (AgentBudget's formula: output = clamp(ctx/2, 1024, 65536) — never a
//! hardcoded window), write the agent's config, and exec it through a login
//! zsh so the user's PATH (nvm, Homebrew, ~/.local/bin) resolves.

const std = @import("std");
const io_util = @import("io_util.zig");
const test_note = @import("test_note.zig");
const log = @import("log.zig");
const model_settings = @import("model_settings.zig");
const effort_mod = @import("effort.zig");
const fx = @import("launch_fixtures_test.zig");
const flag_value = @import("flag_value.zig");
const json_text = @import("text/json_text.zig");
const cli = @import("cli.zig");
const server_state = @import("server_state.zig");
const host_http_call = @import("host_http_call.zig");
const expectError = @import("test_expect.zig").expectError;

pub const Budget = struct { context: u64, output: u64 };

/// Used when the server advertises no
/// context (older build, unloaded stub with no readable config).
pub const FALLBACK_BUDGET = Budget{ .context = 32768, .output = 8192 };

/// output = clamp(ctx/2, 1024, 65536).
pub fn budgetForContext(ctx: u64) Budget {
    if (ctx == 0) return FALLBACK_BUDGET;
    return .{ .context = ctx, .output = @min(65536, @max(1024, ctx / 2)) };
}

/// Room an agent keeps free before compacting, and what it keeps after: a
/// quarter of the window, capped where pi's own 20000-token defaults (sized
/// for 200k windows) take over.
pub fn compactionReserve(ctx: u64) u64 {
    return @min(20000, @max(1024, ctx / 4));
}

/// One chat-capable /v1/models row as declared to an agent CLI.
pub const Entry = struct {
    id: []const u8,
    budget: Budget,
    vision: bool,
    loaded: bool,
    /// The row's `reasoning_efforts`; null when the server lists none.
    efforts: ?[]const []const u8 = null,
    /// The row's `default_reasoning_effort`: the word a request naming none runs at.
    default_effort: ?[]const u8 = null,
};

/// pi's thinking levels, in its own order.
const pi_levels = [_][]const u8{ "off", "minimal", "low", "medium", "high", "xhigh" };
/// The server's effort vocabulary, in order; `on` ranks below every graded word.
const server_efforts = @typeInfo(effort_mod.Effort).@"enum".field_names;

fn listed(words: []const []const u8, w: []const u8) bool {
    for (words) |x| if (std.mem.eql(u8, x, w)) return true;
    return false;
}

/// The accepted word a pi level reaches the server as: the level itself, else the nearest
/// accepted word above it (minimal reads as low), else below, which on an on/off model is `on`.
/// A thinking level never lands on off; null = no accepted word, which pi's map reads as an
/// unsupported level.
pub fn piEffortFor(level: []const u8, accepted: []const []const u8) ?[]const u8 {
    if (std.mem.eql(u8, level, "off")) return if (listed(accepted, "off")) "off" else null;
    const want = if (std.mem.eql(u8, level, "minimal")) "low" else level;
    var rank: usize = 1;
    while (rank < server_efforts.len and !std.mem.eql(u8, server_efforts[rank], want)) rank += 1;
    if (rank == server_efforts.len) return null;
    for (server_efforts[rank..]) |w| if (listed(accepted, w)) return w;
    var i = rank;
    while (i > 1) {
        i -= 1;
        if (listed(accepted, server_efforts[i])) return server_efforts[i];
    }
    return null;
}

/// pi's `thinkingLevelMap` for one model: every level to a word the server accepts, which pi
/// sends as `reasoning_effort`. Without a listed vocabulary only off is spelled, as `none`.
fn writePiLevelMap(allocator: std.mem.Allocator, out: *std.ArrayList(u8), efforts: ?[]const []const u8) !void {
    const accepted = efforts orelse return out.appendSlice(allocator, "{\"off\": \"none\"}");
    try out.append(allocator, '{');
    for (pi_levels, 0..) |lvl, i| {
        if (i > 0) try out.appendSlice(allocator, ", ");
        if (piEffortFor(lvl, accepted)) |w| {
            try out.print(allocator, "\"{s}\": \"{s}\"", .{ lvl, w });
        } else {
            try out.print(allocator, "\"{s}\": null", .{lvl});
        }
    }
    try out.append(allocator, '}');
}

pub const AgentKind = enum {
    claude,
    pi,
    omp,
    opencode,
    dsh,
    codex,
    hermes,
    zcode,
    grok,
    agy,

    pub fn fromName(name: []const u8) ?AgentKind {
        // The codex rebrand: issue #188 asks for `sushi launch chatgpt`.
        if (std.mem.eql(u8, name, "chatgpt")) return .codex;
        inline for (@typeInfo(AgentKind).@"enum".field_names, 0..) |f, i| {
            if (std.mem.eql(u8, name, f)) return @fromBackingInt(@intCast(i));
        }
        return null;
    }

    pub const names = "claude, pi, omp, opencode, dsh, codex, hermes, zcode, grok, agy";
};

pub const zcodeConfigJson = @import("zcode_launch.zig").configJson;

/// The key an agent sends when nothing names one: a server without `--api-key` takes any.
pub const placeholder_key = "sushi";

/// The key every agent config and the `/v1/models` read carry, in the REPL's order (`cli.resolveReplApiKey`):
/// an explicit key, else this process's server key, else `SUSHI_API_KEY`, else the placeholder.
pub fn resolveLaunchKey(explicit: ?[]const u8, server_key: ?[]const u8, env_key: ?[]const u8) []const u8 {
    return cli.resolveReplApiKeyWithEnv(explicit, server_key, env_key) orelse placeholder_key;
}

fn launchKeyFromProcess() []const u8 {
    const env_key: ?[]const u8 = if (std.c.getenv("SUSHI_API_KEY")) |v| std.mem.span(v) else null;
    return resolveLaunchKey(null, server_state.shared().g_api_key, env_key);
}

/// Antigravity CLI (`agy`) session settings (`~/.sushi/agy/settings.json`), exposing every
/// served Sushi model under `customModelsConfig.customModels` without touching the user's
/// `~/.gemini/antigravity-cli/settings.json`.
pub fn agySettingsJson(allocator: std.mem.Allocator, selected_model: []const u8, entries: []const Entry) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator,
        \\{
        \\  "modelProvider": "gemini",
        \\  "customModelsConfig": {
        \\    "customModels": {
        \\
    );
    var seen = std.StringHashMap(void).init(allocator);
    defer seen.deinit();
    var count: usize = 0;

    for (entries) |e| {
        if (e.id.len == 0) continue;
        const gop = try seen.getOrPut(e.id);
        if (gop.found_existing) continue;
        if (count > 0) try out.appendSlice(allocator, ",\n");
        try appendAgyModelEntry(allocator, &out, e.id);
        count += 1;
    }
    if (selected_model.len > 0 and !seen.contains(selected_model)) {
        if (count > 0) try out.appendSlice(allocator, ",\n");
        try appendAgyModelEntry(allocator, &out, selected_model);
    }
    try out.appendSlice(allocator,
        \\
        \\    }
        \\  }
        \\}
        \\
    );
    return out.toOwnedSlice(allocator);
}

fn appendAgyModelEntry(allocator: std.mem.Allocator, out: *std.ArrayList(u8), id: []const u8) !void {
    const model_name = try std.fmt.allocPrint(allocator, "gemini-api://{s}", .{id});
    defer allocator.free(model_name);
    try out.print(allocator, "      {f}: {{ \"modelName\": {f}, \"label\": {f} }}", .{
        json_text.Str{ .s = id },
        json_text.Str{ .s = model_name },
        json_text.Str{ .s = id },
    });
}

// ── Config builders (pure — unit-tested below) ──────────────────────────

/// `{f}` writes a string's content escaped for a JSON, TOML basic or YAML double-quoted
/// string; the caller supplies the quotes.
const Esc = struct {
    s: []const u8,

    pub fn format(self: Esc, w: *std.Io.Writer) std.Io.Writer.Error!void {
        for (self.s) |c| switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            0...9, 11...31, 127 => try w.print("\\u{x:0>4}", .{c}),
            else => try w.writeByte(c),
        };
    }
};

fn esc(s: []const u8) Esc {
    return .{ .s = s };
}

/// pi `models.json`, with every chat-capable model in the array so
/// in-session `/model` can switch (a launch-time snapshot).
pub fn piModelsJson(allocator: std.mem.Allocator, base_url: []const u8, api_key: []const u8, entries: []const Entry) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\{{
        \\  "providers": {{
        \\    "sushi": {{
        \\      "baseUrl": "{f}/v1",
        \\      "api": "openai-completions",
        \\      "apiKey": "{f}",
        \\      "compat": {{
        \\        "supportsDeveloperRole": false,
        \\        "supportsReasoningEffort": true,
        \\        "maxTokensField": "max_tokens"
        \\      }},
        \\      "models": [
    , .{ esc(base_url), esc(api_key) });
    for (entries, 0..) |e, i| {
        try out.print(allocator,
            \\{s}
            \\        {{"id": "{f}", "name": "{f} (sushi)", "input": [{s}],
            \\         "contextWindow": {d}, "maxTokens": {d}, "reasoning": true, "thinkingLevelMap":
        , .{
            if (i == 0) "" else ",",
            esc(e.id),
            esc(e.id),
            if (e.vision) "\"text\", \"image\"" else "\"text\"",
            e.budget.context,
            e.budget.output,
        });
        try writePiLevelMap(allocator, &out, e.efforts);
        try out.append(allocator, '}');
    }
    try out.appendSlice(allocator,
        \\
        \\      ]
        \\    }
        \\  }
        \\}
    );
    return out.toOwnedSlice(allocator);
}

/// oh-my-pi `models.yml` — static chat-capable list, deliberately not omp's
/// openai-models-list discovery (it would put every media model in the
/// coding picker at omp's 128k default).
pub fn ompModelsYml(allocator: std.mem.Allocator, base_url: []const u8, api_key: []const u8, entries: []const Entry) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\# written by sushi — custom `sushi` provider for oh-my-pi (omp).
        \\# Regenerated at each launch; edits here are overwritten.
        \\providers:
        \\  sushi:
        \\    baseUrl: "{f}/v1"
        \\    api: openai-completions
        \\    apiKey: "{f}"
        \\    compat:
        \\      streamIdleTimeoutMs: 0
        \\      supportsDeveloperRole: false
        \\      supportsReasoningEffort: true
        \\      maxTokensField: max_tokens
        \\      thinkingFormat: qwen
        \\      qwenTemplateReasoningEffort: false
        \\      whenThinking:
        \\        thinkingFormat: openai
        \\    models:
        \\
    , .{ esc(base_url), esc(api_key) });
    for (entries) |e| {
        try out.print(allocator,
            \\      - id: "{f}"
            \\        name: "{f} (sushi)"
            \\        reasoning: true
            \\
        , .{ esc(e.id), esc(e.id) });
        if (e.efforts) |accepted| try writeOmpThinking(allocator, &out, accepted);
        try out.print(allocator,
            \\        input: [{s}]
            \\        cost:
            \\          input: 0
            \\          output: 0
            \\          cacheRead: 0
            \\          cacheWrite: 0
            \\        contextWindow: {d}
            \\        maxTokens: {d}
            \\
        , .{ if (e.vision) "text, image" else "text", e.budget.context, e.budget.output });
    }
    return out.toOwnedSlice(allocator);
}

/// omp's thinking levels past off; off rides the provider's qwen dialect (`enable_thinking:
/// false`), every other level `whenThinking`'s openai `reasoning_effort`.
const omp_levels = [_][]const u8{ "minimal", "low", "medium", "high", "xhigh", "max" };

/// One model's `thinking` block: the levels that land on an accepted word, remapped where they
/// differ. `requiresEffort: false` keeps omp from clamping off to the lowest effort.
fn writeOmpThinking(allocator: std.mem.Allocator, out: *std.ArrayList(u8), accepted: []const []const u8) !void {
    // omp refuses an empty `efforts`; a model that accepts no thinking word keeps omp's defaults.
    if (piEffortFor("max", accepted) == null) return;
    try out.appendSlice(allocator, "        thinking:\n          mode: effort\n          requiresEffort: false\n          efforts: [");
    var n: usize = 0;
    for (omp_levels) |lvl| if (piEffortFor(lvl, accepted) != null) {
        try out.print(allocator, "{s}{s}", .{ if (n > 0) ", " else "", lvl });
        n += 1;
    };
    try out.appendSlice(allocator, "]\n          effortMap: {");
    n = 0;
    for (omp_levels) |lvl| if (piEffortFor(lvl, accepted)) |w| if (!std.mem.eql(u8, w, lvl)) {
        try out.print(allocator, "{s}{s}: {s}", .{ if (n > 0) ", " else "", lvl, w });
        n += 1;
    };
    try out.appendSlice(allocator, "}\n");
}

/// The npm scope of dsh and its plugins.
const dsh_scope = "@deepseek-ai/dsh";

/// `dsh` (Harness) patch layer for `dsh --patch`: the sushi provider with every
/// chat-capable model, and the default model. The user's own `cordis.patch.yml` is never touched.
pub fn dshPatchYaml(allocator: std.mem.Allocator, base_url: []const u8, model: []const u8, api_key: []const u8, entries: []const Entry) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\# written by sushi: the sushi provider for dsh.
        \\# Regenerated at each launch and passed with `dsh --patch`; your own patch layer is untouched.
        \\- id: agent-default-model
        \\  name: "{s}-agent-default-model"
        \\  config:
        \\    provider: sushi
        \\    model: "{f}"
        \\- id: llm-pi-ai
        \\  name: "{s}-llm-pi-ai"
        \\  config:
        \\    providers:
        \\      sushi:
        \\        displayName: sushi
        \\        api: openai-completions
        \\        baseURL: "{f}/v1"
        \\        headers:
        \\          Authorization: "Bearer {f}"
        \\        compat:
        \\          supportsDeveloperRole: false
        \\          supportsReasoningEffort: true
        \\          maxTokensField: max_tokens
        \\
    , .{ dsh_scope, esc(model), dsh_scope, esc(base_url), esc(api_key) });
    for (entries) |e| if (std.mem.eql(u8, e.id, model)) {
        if (e.default_effort) |w| if (dshLevel(w)) |lvl| try out.print(allocator, "        reasoning: {s}\n", .{lvl});
    };
    try out.appendSlice(allocator, "        models:\n");
    for (entries) |e| {
        try out.print(allocator,
            \\          - id: "{f}"
            \\            name: "{f} (sushi)"
            \\            contextWindow: {d}
            \\            maxTokens: {d}
            \\            input: [{s}]
            \\
        , .{ esc(e.id), esc(e.id), e.budget.context, dshMaxTokens(e.budget), if (e.vision) "text, image" else "text" });
        var n: usize = 0;
        for (e.efforts orelse &.{}) |w| if (dshLevel(w)) |lvl| {
            if (n == 0) try out.appendSlice(allocator, "            reasoningEfforts:\n");
            try out.print(allocator, "              \"{s}\": \"{s}\"\n", .{ lvl, w });
            n += 1;
        };
    }
    return out.toOwnedSlice(allocator);
}

/// dsh's thinking level for a server effort word: itself, or high for `on` (an on/off model).
fn dshLevel(word: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, word, "on")) return "high";
    for ([_][]const u8{ "off", "minimal", "low", "medium", "high", "xhigh", "max" }) |lvl| {
        if (std.mem.eql(u8, word, lvl)) return lvl;
    }
    return null;
}

/// The row's output cap for dsh: half the window, up to the 256000 the largest model omits `max_tokens` at.
/// `/v1/models` carries no output limit of its own.
pub fn dshMaxTokens(budget: Budget) u64 {
    return @min(256000, @max(1024, budget.context / 2));
}

/// opencode config — carried inline via OPENCODE_CONFIG_CONTENT (merges over
/// the user's own config, no file writes).
/// `limit.output` is the room opencode keeps free before compacting (it
/// never sends max_tokens), so it carries the reserve, not the response cap.
/// opencode 2.x has no `--model` on its default command, so the model rides `model`. A row
/// listing efforts is a reasoning model: its graded words become the `variants` opencode sends
/// as `reasoning_effort`, and its `reasoning_content` is carried back.
pub fn opencodeJson(allocator: std.mem.Allocator, base_url: []const u8, api_key: []const u8, model: []const u8, entries: []const Entry) ![]u8 {
    return opencodeJsonWithEffort(allocator, base_url, api_key, model, entries, null);
}

/// Verify an explicit `--think <word>` against the chosen model's advertised `/v1/models`
/// `reasoning_efforts` list (omission is always accepted).
pub fn validateRequestedEffort(chosen: Entry, requested_effort: ?[]const u8) error{UnsupportedReasoningEffort}!void {
    const effort = requested_effort orelse return;
    const words = chosen.efforts orelse return error.UnsupportedReasoningEffort;
    if (!listed(words, effort)) return error.UnsupportedReasoningEffort;
}

/// An explicit launch preference applies only to the selected model.
/// With no preference, retain the server/client default behavior.
pub fn opencodeJsonWithEffort(allocator: std.mem.Allocator, base_url: []const u8, api_key: []const u8, model: []const u8, entries: []const Entry, requested_effort: ?[]const u8) ![]u8 {
    if (requested_effort) |effort| {
        var found: ?Entry = null;
        for (entries) |e| {
            if (std.mem.eql(u8, e.id, model)) {
                found = e;
                break;
            }
        }
        const entry = found orelse return error.UnsupportedReasoningEffort;
        try validateRequestedEffort(entry, effort);
    }
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator, "{{\"$schema\": \"https://opencode.ai/config.json\", \"model\": \"sushi/{f}\", ", .{esc(model)});
    // A long prefill plus a buffered tool call outlasts opencode's 5-minute request and chunk defaults.
    try out.print(allocator,
        \\"provider": {{"sushi": {{"npm": "@ai-sdk/openai-compatible", "name": "sushi (local)", "options": {{"baseURL": "{f}/v1", "apiKey": "{f}", "timeout": 3600000, "chunkTimeout": 3600000}}, "models": {{
    , .{ esc(base_url), esc(api_key) });
    for (entries, 0..) |e, i| {
        try out.print(allocator, "{s}\"{f}\": {{\"name\": \"{f} (sushi)\", \"tool_call\": true,{s} \"limit\": {{\"context\": {d}, \"output\": {d}}}", .{
            if (i == 0) "" else ", ",
            esc(e.id),
            esc(e.id),
            if (e.vision) " \"attachment\": true," else "",
            e.budget.context,
            compactionReserve(e.budget.context),
        });
        if (e.efforts) |words| try writeOpencodeReasoning(allocator, &out, words);
        if (std.mem.eql(u8, e.id, model)) {
            if (requested_effort) |effort| {
                try out.print(allocator, ", \"options\": {{\"reasoningEffort\": \"{f}\"}}", .{esc(effort)});
            }
        }
        try out.append(allocator, '}');
    }
    try out.appendSlice(allocator, "}}}}");
    return out.toOwnedSlice(allocator);
}

fn writeOpencodeReasoning(allocator: std.mem.Allocator, out: *std.ArrayList(u8), words: []const []const u8) !void {
    try out.appendSlice(allocator, ", \"reasoning\": true, \"interleaved\": {\"field\": \"reasoning_content\"}");
    var has_multi_effort = false;
    for (words) |w| {
        if (w.len != 0 and !std.mem.eql(u8, w, "on") and !std.mem.eql(u8, w, "off")) {
            has_multi_effort = true;
            break;
        }
    }
    if (!has_multi_effort) return;
    var n: usize = 0;
    for (words) |w| {
        if (w.len == 0 or std.mem.eql(u8, w, "on")) continue;
        try out.print(allocator, "{s}\"{f}\": {{\"reasoningEffort\": \"{f}\"}}", .{ if (n == 0) ", \"variants\": {" else ", ", esc(w), esc(w) });
        n += 1;
    }
    if (n > 0) try out.append(allocator, '}');
}

/// OpenCode 2 needs --standalone to receive this process's inline config.
/// OpenCode 1 has no such flag. Probe CLI support instead of assuming a version.
/// Several installs can share PATH (npm, ~/.opencode, Homebrew): the newest wins, not the first.
fn appendOpencodeInvocation(out: *std.ArrayList(u8), allocator: std.mem.Allocator, extras: []const []const u8) !void {
    try out.appendSlice(allocator,
        \\autoload -Uz is-at-least
        \\typeset -A sushi_seen
        \\sushi_opencode_bin= sushi_opencode_ver=
        \\for b in $(whence -ap opencode); do
        \\  (( ${+sushi_seen[${b:A}]} )) && continue
        \\  sushi_seen[${b:A}]=1
        \\  [[ $("$b" --version 2>&1) =~ '[0-9]+\.[0-9]+\.[0-9]+' ]] && v=$MATCH || v=0
        \\  if [[ -z $sushi_opencode_bin ]] || ! is-at-least $v $sushi_opencode_ver; then
        \\    sushi_opencode_bin=$b sushi_opencode_ver=$v
        \\  fi
        \\done
        \\if [[ -z $sushi_opencode_bin ]]; then echo "opencode is not installed" >&2; exit 127; fi
        \\sushi_opencode_flags=()
        \\if "$sushi_opencode_bin" --help 2>&1 | grep -q -- '--standalone'; then
        \\  sushi_opencode_flags=(--standalone)
        \\fi
        \\"$sushi_opencode_bin"
    );
    if (extras.len > 0 and extras[0].len > 0 and extras[0][0] != '-') {
        try out.append(allocator, ' ');
        try appendQuoted(out, allocator, extras[0]);
        try out.appendSlice(allocator, " \"${sushi_opencode_flags[@]}\"");
        return appendExtras(out, allocator, extras[1..]);
    }
    try out.appendSlice(allocator, " \"${sushi_opencode_flags[@]}\"");
    try appendExtras(out, allocator, extras);
}

/// grok's `[session] auto_compact_threshold_percent` is its only compaction knob: the share of the
/// window used before it compacts, which leaves `compactionReserve` free.
pub fn grokCompactPercent(ctx: u64) u64 {
    if (ctx == 0) return 90;
    const reserve = compactionReserve(ctx);
    if (ctx <= reserve) return 50;
    return @max(50, @as(u64, @intCast(@as(u128, ctx - reserve) * 100 / ctx)));
}

fn appendTomlString(out: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |c| switch (c) {
        '"' => try out.appendSlice(allocator, "\\\""),
        '\\' => try out.appendSlice(allocator, "\\\\"),
        '\n' => try out.appendSlice(allocator, "\\n"),
        0...9, 11...31, 127 => try out.print(allocator, "\\u{x:0>4}", .{c}),
        else => try out.append(allocator, c),
    };
    try out.append(allocator, '"');
}

/// grok `config.toml` under its own GROK_HOME: one `[model.*]` per chat row on the chat
/// completions wire, the launch key (`resolveLaunchKey`; grok sends it as the bearer), the row's advertised context
/// and output budget, and its reasoning words as the effort picker.
pub fn grokConfigToml(allocator: std.mem.Allocator, base_url: []const u8, api_key: []const u8, model: []const u8, budget: Budget, entries: []const Entry) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "# written by sushi, regenerated at each launch.\n[cli]\nauto_update = false\n\n[features]\ntelemetry = false\nfeedback = false\n\n[models]\ndefault = ");
    try appendTomlString(&out, allocator, model);
    try out.print(allocator, "\n\n[session]\nauto_compact_threshold_percent = {d}\n", .{grokCompactPercent(budget.context)});
    for (entries) |e| {
        try out.appendSlice(allocator, "\n[model.");
        try appendTomlString(&out, allocator, e.id);
        try out.appendSlice(allocator, "]\nmodel = ");
        try appendTomlString(&out, allocator, e.id);
        try out.print(allocator, "\nbase_url = \"{f}/v1\"\nname = ", .{esc(base_url)});
        const label = try std.fmt.allocPrint(allocator, "{s} (sushi)", .{e.id});
        defer allocator.free(label);
        try appendTomlString(&out, allocator, label);
        try out.print(allocator,
            \\
            \\api_backend = "chat_completions"
            \\api_key = "{f}"
            \\context_window = {d}
            \\max_completion_tokens = {d}
            \\
        , .{ esc(api_key), e.budget.context, e.budget.output });
        const words = e.efforts orelse continue;
        if (words.len == 0) continue;
        const default = if (e.default_effort) |d| (if (listed(words, d)) d else words[0]) else words[0];
        try out.appendSlice(allocator, "supports_reasoning_effort = true\nreasoning_effort = ");
        try appendTomlString(&out, allocator, default);
        try out.append(allocator, '\n');
        for (words) |w| {
            try out.appendSlice(allocator, "\n[[model.");
            try appendTomlString(&out, allocator, e.id);
            try out.appendSlice(allocator, ".reasoning_efforts]]\nid = ");
            try appendTomlString(&out, allocator, w);
            try out.appendSlice(allocator, "\nvalue = ");
            try appendTomlString(&out, allocator, w);
            try out.appendSlice(allocator, "\nlabel = ");
            try appendTomlString(&out, allocator, w);
            try out.print(allocator, "\ndefault = {s}\n", .{if (std.mem.eql(u8, w, default)) "true" else "false"});
        }
    }
    return out.toOwnedSlice(allocator);
}

/// pi `settings.json`: compaction numbers scaled to the window, everything
/// else (theme, packages, the user's own `enabled`) kept. pi compacts when
/// context exceeds window - reserveTokens and keeps keepRecentTokens; its
/// defaults (16384 / 20000) never compact a 24k window while max_tokens
/// shrinks to 1.
pub fn mergePiSettingsJson(allocator: std.mem.Allocator, existing: []const u8, ctx: u64) ![]u8 {
    const trimmed = std.mem.trim(u8, existing, " \t\r\n");
    const body = if (trimmed.len == 0) "{}" else existing;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidPiSettings;
    const a = parsed.arena.allocator();

    var compaction: std.json.ObjectMap = .empty;
    if (parsed.value.object.get("compaction")) |c| {
        if (c == .object) compaction = c.object;
    }
    const reserve = compactionReserve(ctx);
    try compaction.put(a, "reserveTokens", .{ .integer = @intCast(@min(16384, reserve + 4096)) });
    try compaction.put(a, "keepRecentTokens", .{ .integer = @intCast(reserve) });

    var obj = parsed.value.object;
    try obj.put(a, "compaction", .{ .object = compaction });
    parsed.value = .{ .object = obj };
    return try std.json.Stringify.valueAlloc(allocator, parsed.value, .{});
}

/// Replaces codex's fallback base instructions, which name tools it no longer declares.
pub const codex_instructions = @embedFile("assets/codex_model_instructions.md");

/// codex `config.toml` — Responses wire API only (codex-rs `WireApi` has one
/// variant), pointing at our /v1/responses. Keyless: no `env_key` and
/// `requires_openai_auth` unset means codex skips login; the loopback server
/// ignores keys anyway. `web_search = "disabled"` keeps the hosted web_search tool out of its
/// requests, which the server refuses.
pub fn codexConfigToml(allocator: std.mem.Allocator, base_url: []const u8, model: []const u8, budget: Budget, instructions_path: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator,
        \\# written by sushi — dedicated CODEX_HOME, regenerated at each launch.
        \\model = "{f}"
        \\model_provider = "sushi"
        \\model_context_window = {d}
        \\model_instructions_file = "{f}"
        \\web_search = "disabled"
        \\
        \\[model_providers.sushi]
        \\name = "sushi (local)"
        \\base_url = "{f}/v1"
        \\wire_api = "responses"
        \\
    , .{ esc(model), budget.context, esc(instructions_path), esc(base_url) });
}

/// hermes `config.yaml` — mirrors what `hermes setup`'s custom-endpoint flow
/// saves (verified against hermes_cli source).
pub fn hermesConfigYaml(allocator: std.mem.Allocator, base_url: []const u8, api_key: []const u8, model: []const u8, entries: []const Entry) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\# written by sushi — regenerated at each launch. Mirrors what
        \\# `hermes setup`'s custom-endpoint flow saves, so the first run starts
        \\# configured instead of launching the wizard.
        \\model:
        \\  default: "{f}"
        \\  provider: custom
        \\  base_url: "{f}/v1"
        \\  api_key: "{f}"
        \\  api_mode: chat_completions
        \\custom_providers:
        \\  - name: sushi
        \\    base_url: "{f}/v1"
        \\    api_key: "{f}"
        \\    model: "{f}"
        \\    api_mode: chat_completions
        \\    models:
        \\
    , .{ esc(model), esc(base_url), esc(api_key), esc(base_url), esc(api_key), esc(model) });
    for (entries) |e| {
        try out.print(allocator, "      \"{f}\":\n        context_length: {d}\n", .{ esc(e.id), e.budget.context });
    }
    return out.toOwnedSlice(allocator);
}

/// hermes `.env` — the first-run wizard kill switch: OPENAI_BASE_URL alone
/// marks a provider as configured. Lives under HERMES_HOME like config.yaml.
pub fn hermesEnvFile(allocator: std.mem.Allocator, base_url: []const u8, api_key: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator,
        \\# written by sushi — OPENAI_BASE_URL marks a provider as configured,
        \\# which is what keeps the first-run setup wizard out of the session.
        \\OPENAI_BASE_URL={s}/v1
        \\OPENAI_API_KEY="{f}"
        \\
    , .{ base_url, esc(api_key) });
}

// ── Launch script assembly ──────────────────────────────────────────────

/// Shell-quote one extra passthrough arg (single quotes, '\'' escape).
fn appendQuoted(out: *std.ArrayList(u8), allocator: std.mem.Allocator, arg: []const u8) !void {
    try out.append(allocator, '\'');
    for (arg) |c| {
        if (c == '\'') try out.appendSlice(allocator, "'\\''") else try out.append(allocator, c);
    }
    try out.append(allocator, '\'');
}

/// One shell word: `prefix` + `arg` + `suffix`, single-quoted as a whole.
fn quotedAlloc(allocator: std.mem.Allocator, prefix: []const u8, arg: []const u8, suffix: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const word = try std.mem.concat(allocator, u8, &.{ prefix, arg, suffix });
    defer allocator.free(word);
    try appendQuoted(&out, allocator, word);
    return out.toOwnedSlice(allocator);
}

fn appendExtras(out: *std.ArrayList(u8), allocator: std.mem.Allocator, extras: []const []const u8) !void {
    for (extras) |a| {
        try out.append(allocator, ' ');
        try appendQuoted(out, allocator, a);
    }
}

/// The script body run through `/bin/zsh -l <private-script>` (login shell =
/// the user's real PATH, via a self-unlinking 0600 file so API keys stay out of `ps`).
/// Configs are written by `writeConfigs` BEFORE this runs; the script only
/// exports env and execs the agent.
/// Below this the agent's own fixed prompt leaves every turn compacting or
/// truncated: Claude Code sends 40-70k before the first word (tool + MCP
/// schemas, skills catalogue), opencode ~8k, pi ~2k.
pub fn contextFloor(kind: AgentKind) u64 {
    return switch (kind) {
        .claude => 65536,
        .opencode => 32768,
        else => 16384,
    };
}

/// The launch script with the placeholder key (a server without `--api-key`).
pub fn scriptFor(allocator: std.mem.Allocator, kind: AgentKind, base_url: []const u8, model: []const u8, budget: Budget, opencode_config: ?[]const u8, extras: []const []const u8) ![]u8 {
    return scriptForWithThink(allocator, kind, base_url, placeholder_key, model, budget, opencode_config, null, extras);
}

pub fn scriptForWithThink(allocator: std.mem.Allocator, kind: AgentKind, base_url: []const u8, api_key: []const u8, model: []const u8, budget: Budget, opencode_config: ?[]const u8, think: ?[]const u8, extras: []const []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    if (budget.context > 0 and budget.context < contextFloor(kind)) {
        try out.print(allocator, "echo 'sushi: the model advertises a {d}-token context; {s} needs {d}+ to work well (raise --ctx-size or Settings > Server > Context size).' >&2\n", .{ budget.context, @tagName(kind), contextFloor(kind) });
    }
    const q_base = try quotedAlloc(allocator, "", base_url, "");
    defer allocator.free(q_base);
    const q_model = try quotedAlloc(allocator, "", model, "");
    defer allocator.free(q_model);
    const q_sushi_model = try quotedAlloc(allocator, "sushi/", model, "");
    defer allocator.free(q_sushi_model);
    const q_config = try quotedAlloc(allocator, "", opencode_config orelse "", "");
    defer allocator.free(q_config);
    const q_key = try quotedAlloc(allocator, "", api_key, "");
    defer allocator.free(q_key);
    switch (kind) {
        .claude => {
            try out.print(allocator,
                \\export ANTHROPIC_BASE_URL={s}
                \\export ANTHROPIC_API_KEY=
                \\export ANTHROPIC_AUTH_TOKEN={s}
                \\export CLAUDE_CODE_ATTRIBUTION_HEADER=0
                \\export ANTHROPIC_DEFAULT_OPUS_MODEL={s}
                \\export ANTHROPIC_DEFAULT_SONNET_MODEL={s}
                \\export ANTHROPIC_DEFAULT_HAIKU_MODEL={s}
                \\export CLAUDE_CODE_SUBAGENT_MODEL={s}
                \\export CLAUDE_CODE_MAX_OUTPUT_TOKENS={d}
                \\export CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK=1
                \\export API_TIMEOUT_MS=3600000
                \\export CLAUDE_STREAM_FIRST_BYTE_TIMEOUT_MS=1800000
                \\export CLAUDE_STREAM_IDLE_TIMEOUT_MS=1800000
                \\export CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS=1800000
                \\
            , .{ q_base, q_key, q_model, q_model, q_model, q_model, budget.output });
            // A long prefill and a long think on a local model outlast Claude Code's stream watchdogs; a fallback
            // re-sends the whole prompt as a non-stream request, which then times out and retries.
            // Claude Code assumes 200k for a model outside its catalog; declare the advertised context verbatim.
            if (budget.context > 0) {
                try out.print(allocator, "export CLAUDE_CODE_MAX_CONTEXT_TOKENS={d}\n", .{budget.context});
            }
            try out.print(allocator, "claude --model {s}", .{q_model});
        },
        .pi => {
            try out.print(allocator,
                \\export PI_CODING_AGENT_DIR="$HOME/.sushi/pi"
                \\pi --provider sushi --model {s}
            , .{q_model});
        },
        .omp => {
            // omp still reads pi's env spelling (measured on v17 — the OMP_
            // rename reached only its help text); export both.
            try out.print(allocator,
                \\export PI_CODING_AGENT_DIR="$HOME/.sushi/omp"
                \\export OMP_CODING_AGENT_DIR="$HOME/.sushi/omp"
                \\omp --model {s}
            , .{q_sushi_model});
        },
        .opencode => {
            try out.print(allocator, "export OPENCODE_CONFIG_CONTENT={s}\n", .{q_config});
            try appendOpencodeInvocation(&out, allocator, extras);
            try out.append(allocator, '\n');
            return out.toOwnedSlice(allocator);
        },
        .dsh => {
            // The user's dsh when installed, else the published npx package; `--profile web` is the
            // interactive default and the layer rides after it, past the user's own patch layer.
            try out.print(allocator,
                \\if command -v dsh >/dev/null 2>&1; then sushi_dsh=(dsh)
                \\elif command -v npx >/dev/null 2>&1; then sushi_dsh=(npx --yes {s})
                \\else echo "dsh is not installed: install Node.js, then npx {s} web" >&2; exit 127; fi
                \\"${{sushi_dsh[@]}}" --profile web --patch "$HOME/.sushi/dsh/patch.yml"
            , .{ dsh_scope, dsh_scope });
        },
        .grok => {
            try out.appendSlice(allocator,
                \\export GROK_HOME="$HOME/.sushi/grok"
                \\if ! command -v grok >/dev/null 2>&1; then echo "grok is not installed" >&2; exit 127; fi
                \\grok --model
            );
            try out.append(allocator, ' ');
            try out.appendSlice(allocator, q_model);
        },
        .codex => {
            // PATH first, then the CLI the desktop app bundles (codex's
            // rebranded app installs as ChatGPT.app or Codex.app, bundle id
            // com.openai.codex, CLI at Contents/Resources/codex) — a
            // desktop-app-only user has no codex on PATH.
            try out.appendSlice(allocator,
                \\export CODEX_HOME="$HOME/.sushi/codex"
                \\CODEX_BIN="$(command -v codex)"
                \\if [ -z "$CODEX_BIN" ]; then
                \\  for app in "/Applications/ChatGPT.app" "/Applications/Codex.app" "$HOME/Applications/ChatGPT.app" "$HOME/Applications/Codex.app"; do
                \\    if [ -x "$app/Contents/Resources/codex" ]; then CODEX_BIN="$app/Contents/Resources/codex"; break; fi
                \\  done
                \\fi
                \\if [ -z "$CODEX_BIN" ]; then echo "codex is not installed: npm install -g @openai/codex, or install the ChatGPT app"; exit 127; fi
                \\"$CODEX_BIN"
            );
        },
        .hermes => {
            try out.appendSlice(allocator,
                \\export HERMES_HOME="$HOME/.sushi/hermes"
                \\hermes
            );
        },
        .zcode => {
            try out.appendSlice(allocator,
                \\export ZCODE_DATA_BASE_DIR="$HOME/.sushi/zcode"
                \\export ZCODE_STORAGE_DIR="$HOME/.sushi/zcode/storage"
                \\export ZCODE_PERSONAL_PROVIDER_CONFIG_FILE="$HOME/.sushi/zcode/provider_config.json"
                \\if ! command -v zcode >/dev/null 2>&1; then echo "zcode is not installed: build or install ZCode (https://github.com/zai-org/ZCode)" >&2; exit 127; fi
                \\zcode
            );
        },
        .agy => {
            try out.print(allocator,
                \\export GEMINI_API_KEY={s}
                \\export GOOGLE_GEMINI_BASE_URL={s}
                \\if ! command -v agy >/dev/null 2>&1; then echo "agy is not installed: install Antigravity CLI" >&2; exit 127; fi
                \\agy --settings "$HOME/.sushi/agy/settings.json" --model {s}
            , .{ q_key, q_base, q_model });
            if (think) |effort| {
                const q_effort = try quotedAlloc(allocator, "", effort, "");
                defer allocator.free(q_effort);
                try out.print(allocator, " --effort {s}", .{q_effort});
            }
        },
    }
    try appendExtras(&out, allocator, extras);
    try out.append(allocator, '\n');
    return out.toOwnedSlice(allocator);
}

// ── Server discovery / model pick ───────────────────────────────────────

fn curlGet(allocator: std.mem.Allocator, io: std.Io, url: []const u8) ![]u8 {
    // Plain fetch, no HF token header — this talks to OUR server, never HF.
    const result = std.process.run(allocator, io, .{
        .argv = &.{ "curl", "-fsS", "-m", "5", url },
        .stdout_limit = .limited(16 * 1024 * 1024),
    }) catch return error.FetchFailed;
    defer allocator.free(result.stderr);
    errdefer allocator.free(result.stdout);
    switch (result.term) {
        .exited => |code| if (code != 0) return error.FetchFailed,
        else => return error.FetchFailed,
    }
    return result.stdout;
}

fn serverUp(allocator: std.mem.Allocator, io: std.Io, base_url: []const u8) bool {
    const url = std.fmt.allocPrint(allocator, "{s}/health", .{base_url}) catch return false;
    defer allocator.free(url);
    const body = curlGet(allocator, io, url) catch return false;
    allocator.free(body);
    return true;
}

const Models = struct {
    arena: std.heap.ArenaAllocator,
    entries: []Entry,

    fn deinit(self: *Models) void {
        self.arena.deinit();
    }
};

/// Parse /v1/models into the chat-capable entries (media/embedding models
/// never enter a coding agent's picker). Context comes from meta.context_length,
/// falling back to the top-level twin. The read carries the agents' key, so a server under
/// `--api-key-strict` answers it; a 401 is `error.Unauthorized`.
fn fetchChatEntries(allocator: std.mem.Allocator, io: std.Io, base_url: []const u8, api_key: []const u8) !Models {
    if (std.mem.indexOfAny(u8, api_key, "\r\n") != null) return error.FetchFailed;
    const url = try std.fmt.allocPrint(allocator, "{s}/v1/models", .{base_url});
    defer allocator.free(url);
    const auth = try std.fmt.allocPrint(allocator, "Bearer {s}", .{api_key});
    defer allocator.free(auth);
    // In process, not curl: a key in argv shows in `ps`.
    const res = host_http_call.http_fetch(allocator, io, .{
        .method = .GET,
        .url = url,
        .authorization = auth,
        .unhandled_redirects = true,
    }) catch return error.FetchFailed;
    defer res.deinit(allocator);
    if (res.status == 401) return error.Unauthorized;
    if (res.status != 200) return error.FetchFailed;
    return parseChatEntries(allocator, res.body);
}

fn parseChatEntries(allocator: std.mem.Allocator, body: []const u8) !Models {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, body, .{}) catch return error.BadModelsJson;
    const data = switch (parsed) {
        .object => |o| o.get("data") orelse return error.BadModelsJson,
        else => return error.BadModelsJson,
    };
    if (data != .array) return error.BadModelsJson;

    var list = std.ArrayList(Entry).empty;
    for (data.array.items) |row| {
        if (row != .object) continue;
        const obj = row.object;
        const id_val = obj.get("id") orelse continue;
        if (id_val != .string or id_val.string.len == 0) continue;

        // Chat-capable only; a row with no capabilities key is an old build
        // that serves chat.
        var chat = true;
        var vision = false;
        if (obj.get("capabilities")) |caps| {
            if (caps == .array) {
                chat = caps.array.items.len == 0;
                for (caps.array.items) |c| {
                    if (c != .string) continue;
                    if (std.mem.eql(u8, c.string, "chat")) chat = true;
                    if (std.mem.eql(u8, c.string, "vision")) vision = true;
                    if (std.mem.eql(u8, c.string, "embeddings")) chat = false;
                }
            }
        }
        if (!chat) continue;

        var ctx: u64 = 0;
        if (obj.get("meta")) |meta| {
            if (meta == .object) {
                if (meta.object.get("context_length")) |v| {
                    if (v == .integer and v.integer > 0) ctx = @intCast(v.integer);
                }
            }
        }
        if (ctx == 0) {
            if (obj.get("context_length")) |v| {
                if (v == .integer and v.integer > 0) ctx = @intCast(v.integer);
            }
        }
        var loaded = false;
        if (obj.get("loaded")) |v| loaded = v == .bool and v.bool;
        var efforts: ?[]const []const u8 = null;
        if (obj.get("reasoning_efforts")) |v| if (v == .array) {
            var words = std.ArrayList([]const u8).empty;
            for (v.array.items) |w| if (w == .string) try words.append(a, try a.dupe(u8, w.string));
            efforts = try words.toOwnedSlice(a);
        };

        try list.append(a, .{
            .id = try a.dupe(u8, id_val.string),
            .budget = budgetForContext(ctx),
            .vision = vision,
            .loaded = loaded,
            .efforts = efforts,
            .default_effort = if (obj.get("default_reasoning_effort")) |v| (if (v == .string) try a.dupe(u8, v.string) else null) else null,
        });
    }
    const entries = try list.toOwnedSlice(a);
    return .{ .arena = arena, .entries = entries };
}

// ── Config writes ───────────────────────────────────────────────────────

fn writeAgentFile(allocator: std.mem.Allocator, io: std.Io, subdir: []const u8, name: []const u8, content: []const u8) !void {
    const home = try io_util.requireHomeDir();
    const dir_path = try std.fmt.allocPrint(allocator, "{s}/.sushi/{s}", .{ home, subdir });
    defer allocator.free(dir_path);
    try io_util.makeDirPath(io, dir_path);
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
    defer dir.close(io);
    const f = try dir.createFile(io, name, .{ .truncate = true, .permissions = .fromMode(0o600) });
    defer f.close(io);
    try f.setPermissions(io, .fromMode(0o600));
    try f.writeStreamingAll(io, content);
}

fn writePrivateLaunchScript(allocator: std.mem.Allocator, io: std.Io, kind: AgentKind, script: []const u8) ![]u8 {
    const home = try io_util.requireHomeDir();
    const dir_path = try std.fmt.allocPrint(allocator, "{s}/.sushi/{s}", .{ home, @tagName(kind) });
    defer allocator.free(dir_path);
    try io_util.makeDirPath(io, dir_path);
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
    defer dir.close(io);
    const pid = std.c.getpid();
    var rand_bytes: [8]u8 = undefined;
    io.random(&rand_bytes);
    const suffix = std.fmt.bytesToHex(rand_bytes, .lower);
    const name = try std.fmt.allocPrint(allocator, ".launch-{d}-{s}.sh", .{ pid, suffix });
    defer allocator.free(name);
    const full_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, name });
    errdefer allocator.free(full_path);
    const f = try dir.createFile(io, name, .{ .exclusive = true, .permissions = .fromMode(0o600) });
    errdefer dir.deleteFile(io, name) catch {};
    defer f.close(io);
    try f.setPermissions(io, .fromMode(0o600));
    // Self-unlink immediately so zsh keeps its open fd while the secret file disappears before the agent runs
    // (even on Ctrl-C / SIGINT or terminal close).
    var rm_buf: std.ArrayList(u8) = .empty;
    defer rm_buf.deinit(allocator);
    try rm_buf.appendSlice(allocator, "rm -f -- ");
    try appendQuoted(&rm_buf, allocator, full_path);
    try rm_buf.append(allocator, '\n');
    try f.writeStreamingAll(io, rm_buf.items);
    try f.writeStreamingAll(io, script);
    return full_path;
}

/// Write the agent's config files. opencode
/// carries its config inline and writes nothing.
fn writeConfigs(allocator: std.mem.Allocator, io: std.Io, kind: AgentKind, base_url: []const u8, api_key: []const u8, model: []const u8, budget: Budget, entries: []const Entry) !void {
    switch (kind) {
        .claude, .opencode => {},
        .dsh => {
            const yml = try dshPatchYaml(allocator, base_url, model, api_key, entries);
            defer allocator.free(yml);
            try writeAgentFile(allocator, io, "dsh", "patch.yml", yml);
        },
        .grok => {
            const toml = try grokConfigToml(allocator, base_url, api_key, model, budget, entries);
            defer allocator.free(toml);
            try writeAgentFile(allocator, io, "grok", "config.toml", toml);
        },
        .pi => {
            const json = try piModelsJson(allocator, base_url, api_key, entries);
            defer allocator.free(json);
            try writeAgentFile(allocator, io, "pi", "models.json", json);
            const home = try io_util.requireHomeDir();
            const settings_path = try std.fmt.allocPrint(allocator, "{s}/.sushi/pi/settings.json", .{home});
            defer allocator.free(settings_path);
            const existing = std.Io.Dir.cwd().readFileAlloc(io, settings_path, allocator, .limited(1 << 20)) catch |err| switch (err) {
                error.FileNotFound => try allocator.dupe(u8, "{}"),
                else => return err,
            };
            defer allocator.free(existing);
            const settings = try mergePiSettingsJson(allocator, existing, budget.context);
            defer allocator.free(settings);
            try writeAgentFile(allocator, io, "pi", "settings.json", settings);
        },
        .omp => {
            const yml = try ompModelsYml(allocator, base_url, api_key, entries);
            defer allocator.free(yml);
            try writeAgentFile(allocator, io, "omp", "models.yml", yml);
        },
        .codex => {
            const home = try io_util.requireHomeDir();
            const instr_path = try std.fmt.allocPrint(allocator, "{s}/.sushi/codex/model-instructions.md", .{home});
            defer allocator.free(instr_path);
            const toml = try codexConfigToml(allocator, base_url, model, budget, instr_path);
            defer allocator.free(toml);
            try writeAgentFile(allocator, io, "codex", "model-instructions.md", codex_instructions);
            try writeAgentFile(allocator, io, "codex", "config.toml", toml);
        },
        .hermes => {
            const yaml = try hermesConfigYaml(allocator, base_url, api_key, model, entries);
            defer allocator.free(yaml);
            try writeAgentFile(allocator, io, "hermes", "config.yaml", yaml);
            const env = try hermesEnvFile(allocator, base_url, api_key);
            defer allocator.free(env);
            try writeAgentFile(allocator, io, "hermes", ".env", env);
        },
        .zcode => {
            const json = try zcodeConfigJson(allocator, base_url, api_key, model, entries);
            defer allocator.free(json);
            try writeAgentFile(allocator, io, "zcode", "provider_config.json", json);
        },
        .agy => {
            const json = try agySettingsJson(allocator, model, entries);
            defer allocator.free(json);
            try writeAgentFile(allocator, io, "agy", "settings.json", json);
        },
    }
}

// ── Command entry ───────────────────────────────────────────────────────

const LaunchArgs = struct {
    kind: AgentKind,
    model: ?[]const u8 = null,
    url: ?[]const u8 = null,
    /// null: the settings file's `server.port`, else 12345.
    port: ?u16 = null,
    print_only: bool = false,
    think: ?[]const u8 = null,
    persist: bool = false,
    extras: []const []const u8 = &.{},
};

fn parseLaunchArgs(args: []const []const u8) !LaunchArgs {
    if (args.len == 0) return error.Usage;
    if (flag_value.isHelp(args[0])) return error.Help;
    const kind = AgentKind.fromName(args[0]) orelse return error.UnknownAgent;
    var out = LaunchArgs{ .kind = kind };
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--")) {
            out.extras = args[i + 1 ..];
            break;
        } else if (std.mem.eql(u8, arg, "--model")) {
            i += 1;
            if (i >= args.len) return error.Usage;
            out.model = args[i];
        } else if (std.mem.eql(u8, arg, "--url")) {
            i += 1;
            if (i >= args.len) return error.Usage;
            out.url = std.mem.trimEnd(u8, args[i], "/");
        } else if (std.mem.eql(u8, arg, "--port")) {
            i += 1;
            if (i >= args.len) return error.Usage;
            out.port = flag_value.parsePort(args[i]) orelse return error.Usage;
        } else if (std.mem.eql(u8, arg, "--think")) {
            i += 1;
            if (i >= args.len) return error.Usage;
            out.think = args[i];
        } else if (std.mem.eql(u8, arg, "--persist")) {
            out.persist = true;
        } else if (std.mem.eql(u8, arg, "--print")) {
            out.print_only = true;
        } else if (flag_value.isHelp(arg)) {
            return error.Help;
        } else {
            return error.Usage;
        }
    }
    if (out.persist and out.kind != .opencode) return error.Usage;
    if (out.think != null and out.kind != .opencode and out.kind != .agy) return error.Usage;
    return out;
}

const launch_usage = std.fmt.comptimePrint(
    \\usage: sushi launch <agent> [options] [-- <extra agent args>]
    \\
    \\agents: {s}
    \\
    \\options:
    \\  --model <id>   Serve this model (default: the server's default model)
    \\  --url <base>   Server base URL (default: http://127.0.0.1:<port>)
    \\  --port <n>     Server port for the default URL (default: 12345, or
    \\                 `server.port` in ~/.sushi/model-settings.json)
    \\  --think <word> OpenCode / agy: explicitly request a reasoning effort
    \\                 (OpenCode: server-advertised word; agy: --effort <word>)
    \\  --persist      OpenCode only: back up and merge into the user config
    \\  --print        Write the config files and print the launch script
    \\                 instead of running the agent
    \\
    \\Anything after `--` is passed to the agent, e.g.:
    \\  sushi launch codex -- resume
    \\
, .{AgentKind.names});

pub fn cmdLaunch(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    const parsed = parseLaunchArgs(args) catch |err| {
        if (err == error.Help) {
            var stdout_buf: [2048]u8 = undefined;
            var stdout_w = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
            stdout_w.interface.writeAll(launch_usage) catch {};
            stdout_w.interface.flush() catch {};
            return;
        }
        switch (err) {
            error.UnknownAgent => log.err("unknown agent '{s}' — supported: {s}\n", .{ args[0], AgentKind.names }),
            else => {},
        }
        log.err("{s}", .{launch_usage});
        std.process.exit(1);
    };

    var url_buf: [64]u8 = undefined;
    const base_url = parsed.url orelse std.fmt.bufPrint(&url_buf, "http://127.0.0.1:{d}", .{parsed.port orelse model_settings.defaultPort(allocator, io)}) catch unreachable;

    if (!serverUp(allocator, io, base_url)) {
        log.err("no sushi server at {s}.\n", .{base_url});
        log.err("start one first:  sushi serve   (or: sushi run <model>), or point launch at another with --port <n> or --url <base>\n", .{});
        std.process.exit(1);
    }

    // The server may still be scanning/loading right after boot — poll until
    // a chat-capable model shows up (a stub is fine: the first request
    // hot-loads it).
    var models: Models = undefined;
    var polls: usize = 0;
    const api_key = launchKeyFromProcess();
    while (true) : (polls += 1) {
        models = fetchChatEntries(allocator, io, base_url, api_key) catch |err| {
            if (err == error.Unauthorized) {
                log.err("{s}/v1/models refused the key (401): the server runs with --api-key; export SUSHI_API_KEY=<its key> and launch again\n", .{base_url});
            } else {
                log.err("could not read {s}/v1/models: {s}\n", .{ base_url, @errorName(err) });
            }
            std.process.exit(1);
        };
        if (models.entries.len > 0) break;
        models.deinit();
        if (polls >= 30) {
            log.err("no chat-capable model on {s} — pull one first (sushi pull <model>)\n", .{base_url});
            std.process.exit(1);
        }
        std.Io.sleep(io, .fromMilliseconds(1000), .real) catch {};
    }
    defer models.deinit();

    // Pick: --model must exist on the server; default = first loaded chat
    // row (/v1/models sorts the default first), else the first chat row.
    var pick: ?Entry = null;
    if (parsed.model) |want| {
        for (models.entries) |e| {
            if (std.mem.eql(u8, e.id, want)) pick = e;
        }
        if (pick == null) {
            log.err("model '{s}' is not on {s} — available:\n", .{ want, base_url });
            for (models.entries) |e| log.err("  {s}\n", .{e.id});
            std.process.exit(1);
        }
    } else {
        for (models.entries) |e| {
            if (e.loaded) {
                pick = e;
                break;
            }
        }
        if (pick == null) pick = models.entries[0];
    }
    const chosen = pick.?;

    if (parsed.kind == .agy) {
        validateRequestedEffort(chosen, parsed.think) catch |err| {
            if (err != error.UnsupportedReasoningEffort) return err;
            var accepted: std.ArrayList(u8) = .empty;
            defer accepted.deinit(allocator);
            if (chosen.efforts) |words| {
                for (words) |word| try accepted.print(allocator, " {s}", .{word});
            }
            log.err("reasoning effort '{s}' is not supported by {s}; accepted:{s}\n", .{ parsed.think orelse "", chosen.id, accepted.items });
            std.process.exit(1);
        };
    }

    writeConfigs(allocator, io, parsed.kind, base_url, api_key, chosen.id, chosen.budget, models.entries) catch |err| {
        log.err("could not write the {s} config: {s}\n", .{ @tagName(parsed.kind), @errorName(err) });
        std.process.exit(1);
    };

    const oc_config: ?[]u8 = if (parsed.kind == .opencode)
        opencodeJsonWithEffort(allocator, base_url, api_key, chosen.id, models.entries, parsed.think) catch |err| {
            if (err != error.UnsupportedReasoningEffort) return err;
            var accepted: std.ArrayList(u8) = .empty;
            if (chosen.efforts) |words| {
                for (words) |word| try accepted.print(allocator, " {s}", .{word});
            }
            log.err("reasoning effort '{s}' is not supported by {s}; accepted:{s}\n", .{ parsed.think orelse "", chosen.id, accepted.items });
            std.process.exit(1);
        }
    else
        null;
    defer if (oc_config) |c| allocator.free(c);

    if (parsed.persist) {
        const config_root = if (std.c.getenv("XDG_CONFIG_HOME")) |v| std.mem.span(v) else null;
        if (config_root) |root| {
            if (!std.fs.path.isAbsolute(root)) return error.InvalidConfigDirectory;
        }
        const dir_path = if (config_root) |root|
            try std.fmt.allocPrint(allocator, "{s}/opencode", .{root})
        else
            try std.fmt.allocPrint(allocator, "{s}/.config/opencode", .{try io_util.requireHomeDir()});
        defer allocator.free(dir_path);
        const backup_path = @import("opencode_persist.zig").save(allocator, io, dir_path, oc_config.?, models.entries) catch |err| {
            log.err("could not persist OpenCode config: {s}\n", .{@errorName(err)});
            return err;
        };
        if (backup_path) |path| {
            defer allocator.free(path);
            log.info("backed up the previous OpenCode config to {s}\n", .{path});
        }
        log.info("saved OpenCode settings in {s}\n", .{dir_path});
    }

    const script = try scriptForWithThink(allocator, parsed.kind, base_url, api_key, chosen.id, chosen.budget, oc_config, parsed.think, parsed.extras);
    defer allocator.free(script);

    if (parsed.print_only) {
        var stdout_buf: [8192]u8 = undefined;
        var stdout_w = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
        stdout_w.interface.writeAll(script) catch {};
        stdout_w.interface.flush() catch {};
        return;
    }

    log.info("launching {s} with {s} ({d}K context) via {s}\n", .{
        @tagName(parsed.kind), chosen.id, chosen.budget.context / 1024, base_url,
    });
    // Pass the launch script via a 0600 file rather than `-c <script>` argv so exported API keys never appear in `ps`,
    // while keeping `stdin = .inherit` so interactive agents retain the controlling TTY.
    const script_path = try writePrivateLaunchScript(allocator, io, parsed.kind, script);
    defer {
        std.Io.Dir.deleteFileAbsolute(io, script_path) catch {};
        allocator.free(script_path);
    }
    var child = std.process.spawn(io, .{
        .argv = &.{ "/bin/zsh", "-l", script_path },
        .stdin = .inherit,
        .stdout = .inherit,
        .stderr = .inherit,
    }) catch {
        std.Io.Dir.deleteFileAbsolute(io, script_path) catch {};
        log.err("could not start /bin/zsh\n", .{});
        std.process.exit(1);
    };
    const term = child.wait(io) catch {
        std.Io.Dir.deleteFileAbsolute(io, script_path) catch {};
        std.process.exit(1);
    };
    std.Io.Dir.deleteFileAbsolute(io, script_path) catch {};
    switch (term) {
        .exited => |code| std.process.exit(code),
        else => std.process.exit(1),
    }
}

// ── Tests ───────────────────────────────────────────────────────────────

const t = std.testing;

test "budgetForContext mirrors AgentBudget: ctx/2 clamped to [1024, 65536], 0 = fallback" {
    // Thinking shares the response cap: a 24k window at ctx/4 gave pi 6144,
    // which one xhigh design turn on Qwen3.8 spent entirely on thinking.
    try t.expectEqual(FALLBACK_BUDGET, budgetForContext(0));
    try t.expectEqual(Budget{ .context = 4096, .output = 2048 }, budgetForContext(4096));
    try t.expectEqual(Budget{ .context = 2048, .output = 1024 }, budgetForContext(2048));
    try t.expectEqual(Budget{ .context = 24576, .output = 12288 }, budgetForContext(24576));
    try t.expectEqual(Budget{ .context = 90112, .output = 45056 }, budgetForContext(90112));
    try t.expectEqual(Budget{ .context = 1048576, .output = 65536 }, budgetForContext(1048576));
}

test "omp models.yml: static per-model entries, no discovery, pi-compat vocabulary" {
    const entries = [_]Entry{
        .{ .id = "m1", .budget = .{ .context = 4096, .output = 1024 }, .vision = false, .loaded = true },
        .{ .id = "m2", .budget = .{ .context = 262144, .output = 65536 }, .vision = true, .loaded = false },
    };
    const yml = try ompModelsYml(t.allocator, "http://127.0.0.1:12345", placeholder_key, &entries);
    defer t.allocator.free(yml);
    try t.expect(std.mem.indexOf(u8, yml, "discovery") == null);
    try t.expect(std.mem.indexOf(u8, yml, "baseUrl: \"http://127.0.0.1:12345/v1\"") != null);
    try t.expect(std.mem.indexOf(u8, yml, "contextWindow: 4096") != null);
    try t.expect(std.mem.indexOf(u8, yml, "contextWindow: 262144") != null);
    try t.expect(std.mem.indexOf(u8, yml, "input: [text, image]") != null);
    try t.expect(std.mem.indexOf(u8, yml, "thinkingFormat: qwen") != null);
}

test "omp models.yml: buffered tool calls have no provider progress deadline" {
    const entries = [_]Entry{.{ .id = "local", .budget = .{ .context = 131072, .output = 32768 }, .vision = false, .loaded = true }};
    const yml = try ompModelsYml(t.allocator, "http://127.0.0.1:12345", placeholder_key, &entries);
    defer t.allocator.free(yml);
    try t.expect(std.mem.indexOf(u8, yml, "    compat:\n      streamIdleTimeoutMs: 0\n") != null);
    const script = try scriptFor(t.allocator, .omp, "http://127.0.0.1:12345", "local", entries[0].budget, null, &.{});
    defer t.allocator.free(script);
    try t.expect(std.mem.indexOf(u8, script, "STREAM_IDLE_TIMEOUT") == null);
}

test "codex config: responses wire API, keyless, context at the root" {
    const toml = try codexConfigToml(t.allocator, "http://127.0.0.1:12345", "m1", .{ .context = 90112, .output = 22528 }, "/h/o\"me/.sushi/codex/model-instructions.md");
    defer t.allocator.free(toml);
    try t.expect(std.mem.indexOf(u8, toml, "wire_api = \"responses\"") != null);
    try t.expect(std.mem.indexOf(u8, toml, "model_context_window = 90112") != null);
    try t.expect(std.mem.indexOf(u8, toml, "base_url = \"http://127.0.0.1:12345/v1\"") != null);
    try t.expect(std.mem.indexOf(u8, toml, "env_key") == null);
    try t.expect(std.mem.indexOf(u8, toml, "\nmodel_instructions_file = \"/h/o\\\"me/.sushi/codex/model-instructions.md\"\n") != null);
}

test "codex config turns its hosted web search off, at the root where codex reads it" {
    const toml = try codexConfigToml(t.allocator, "http://127.0.0.1:12345", "m1", .{ .context = 90112, .output = 22528 }, "/x");
    defer t.allocator.free(toml);
    const key = std.mem.indexOf(u8, toml, "\nweb_search = \"disabled\"\n") orelse return error.WebSearchNotDisabled;
    try t.expect(key < std.mem.indexOf(u8, toml, "\n[model_providers.sushi]").?);
}

test "codex instructions file is the embedded asset and names no undeclared tool" {
    try t.expectEqualStrings(@embedFile("assets/codex_model_instructions.md"), codex_instructions);
    try t.expect(std.mem.indexOf(u8, codex_instructions, "apply_patch") == null);
}

test "pi models.json and opencode config parse as JSON and stay single-quote-free" {
    const entries = [_]Entry{
        .{ .id = "m1", .budget = .{ .context = 4096, .output = 1024 }, .vision = true, .loaded = true },
        .{ .id = "m2", .budget = .{ .context = 8192, .output = 2048 }, .vision = false, .loaded = false },
    };
    const pi_json = try piModelsJson(t.allocator, "http://127.0.0.1:12345", placeholder_key, &entries);
    defer t.allocator.free(pi_json);
    const oc_json = try opencodeJson(t.allocator, "http://127.0.0.1:12345", placeholder_key, "m1", &entries);
    defer t.allocator.free(oc_json);
    for ([_][]const u8{ pi_json, oc_json }) |json| {
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
        defer parsed.deinit();
        // opencode's config rides single-quoted inside the launch script.
        try t.expect(std.mem.indexOf(u8, json, "'") == null);
    }
}

test "piEffortFor: every pi level lands on a word the model accepts" {
    if (fx.qwen4Efforts().len == 0 or fx.dsv41Efforts().len == 0) return;
    const want_qwen = [_][]const u8{ "off", "low", "low", "medium", "xhigh", "xhigh" };
    const want_on_off = [_][]const u8{ "off", "on", "on", "on", "on", "on" };
    const want_dsv41 = [_][]const u8{ "off", "low", "low", "medium", "high", "xhigh" };
    for (pi_levels, want_qwen, want_on_off, want_dsv41) |lvl, q, m, d| {
        try t.expectEqualStrings(q, piEffortFor(lvl, fx.qwen4Efforts()).?);
        try t.expectEqualStrings(m, piEffortFor(lvl, &fx.on_off_efforts).?);
        try t.expectEqualStrings(d, piEffortFor(lvl, fx.dsv41Efforts()).?);
    }
    // Rounds up first, then down, and a thinking level never becomes off.
    const only_low = [_][]const u8{ "off", "low" };
    try t.expectEqualStrings("low", piEffortFor("xhigh", &only_low).?);
    try t.expect(piEffortFor("off", &[_][]const u8{"low"}) == null);
    try t.expect(piEffortFor("low", &[_][]const u8{"off"}) == null);
}

test "pi models.json sends each thinking level as reasoning_effort the model accepts" {
    try test_note.needArchs(&.{"qwen4"});
    // thinkingFormat "qwen" made pi send only enable_thinking, so low/medium never reached the server.
    const entries = [_]Entry{
        .{ .id = "qwen", .budget = .{ .context = 4096, .output = 1024 }, .vision = false, .loaded = true, .efforts = fx.qwen4Efforts() },
        .{ .id = "toggle", .budget = .{ .context = 4096, .output = 1024 }, .vision = false, .loaded = true, .efforts = &fx.on_off_efforts },
        .{ .id = "old", .budget = .{ .context = 4096, .output = 1024 }, .vision = false, .loaded = true },
    };
    const json = try piModelsJson(t.allocator, "http://127.0.0.1:12345", placeholder_key, &entries);
    defer t.allocator.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
    defer parsed.deinit();
    const p = parsed.value.object.get("providers").?.object.get("sushi").?.object;
    try t.expect(p.get("compat").?.object.get("thinkingFormat") == null);
    const models = p.get("models").?.array.items;
    for (models[0..2], [_][]const []const u8{ fx.qwen4Efforts(), &fx.on_off_efforts }) |m, accepted| {
        const map = m.object.get("thinkingLevelMap").?.object;
        for (pi_levels) |lvl| try t.expect(listed(accepted, map.get(lvl).?.string));
    }
    try t.expectEqualStrings("xhigh", models[0].object.get("thinkingLevelMap").?.object.get("high").?.string);
    // No listed vocabulary: pi's own words, with off spelled as the server's none.
    const old = models[2].object.get("thinkingLevelMap").?.object;
    try t.expectEqual(@as(usize, 1), old.count());
    try t.expectEqualStrings("none", old.get("off").?.string);
}

test "omp models.yml: off rides enable_thinking, every other level an accepted reasoning_effort" {
    try test_note.needArchs(&.{"qwen4"});
    // The shape verified against omp 18.3.0: the qwen dialect sends off as enable_thinking false,
    // `whenThinking` switches a thinking request to reasoning_effort, remapped per model.
    const entries = [_]Entry{
        .{ .id = "qwen", .budget = .{ .context = 4096, .output = 1024 }, .vision = false, .loaded = true, .efforts = fx.qwen4Efforts() },
        .{ .id = "toggle", .budget = .{ .context = 4096, .output = 1024 }, .vision = false, .loaded = true, .efforts = &fx.on_off_efforts },
        .{ .id = "old", .budget = .{ .context = 4096, .output = 1024 }, .vision = false, .loaded = true },
    };
    const yml = try ompModelsYml(t.allocator, "http://127.0.0.1:12345", placeholder_key, &entries);
    defer t.allocator.free(yml);
    try t.expect(std.mem.indexOf(u8, yml, "      qwenTemplateReasoningEffort: false\n      whenThinking:\n        thinkingFormat: openai\n") != null);
    const qwen_block = "      - id: \"qwen\"\n        name: \"qwen (sushi)\"\n        reasoning: true\n        thinking:\n" ++
        "          mode: effort\n          requiresEffort: false\n          efforts: [minimal, low, medium, high, xhigh, max]\n" ++
        "          effortMap: {minimal: low, high: xhigh, max: xhigh}\n        input: [text]\n";
    try t.expect(std.mem.indexOf(u8, yml, qwen_block) != null);
    const toggle_block = "      - id: \"toggle\"\n        name: \"toggle (sushi)\"\n        reasoning: true\n        thinking:\n" ++
        "          mode: effort\n          requiresEffort: false\n          efforts: [minimal, low, medium, high, xhigh, max]\n" ++
        "          effortMap: {minimal: on, low: on, medium: on, high: on, xhigh: on, max: on}\n        input: [text]\n";
    try t.expect(std.mem.indexOf(u8, yml, toggle_block) != null);
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, yml, "thinking:\n"));
    try t.expect(std.mem.indexOf(u8, yml, "      - id: \"old\"\n        name: \"old (sushi)\"\n        reasoning: true\n        input: [text]\n") != null);
}

test "parseChatEntries reads each row's reasoning_efforts" {
    const body =
        \\{"data":[{"id":"q","capabilities":["chat"],"context_length":8192,"reasoning_efforts":["off","low","medium","xhigh"]},
        \\ {"id":"old","context_length":8192}]}
    ;
    var models = try parseChatEntries(t.allocator, body);
    defer models.deinit();
    try t.expectEqual(@as(usize, 2), models.entries.len);
    try t.expectEqual(@as(usize, 4), models.entries[0].efforts.?.len);
    try t.expectEqualStrings("xhigh", models.entries[0].efforts.?[3]);
    try t.expect(models.entries[1].efforts == null);
}

test "compactionReserve: a quarter of the window, capped where the agents' own defaults take over" {
    // pi keeps 20000 recent tokens by default, sized for a 200k window: a 24k
    // window would never compact.
    try t.expectEqual(@as(u64, 6144), compactionReserve(24576));
    try t.expectEqual(@as(u64, 2048), compactionReserve(8192));
    try t.expectEqual(@as(u64, 1024), compactionReserve(2048));
    try t.expectEqual(@as(u64, 20000), compactionReserve(262144));
}

test "pi settings.json merge scales compaction to the window and keeps the rest" {
    const existing =
        \\{"theme":"dark","defaultProvider":"sushi","compaction":{"enabled":false,"reserveTokens":1}}
    ;
    const json = try mergePiSettingsJson(t.allocator, existing, 24576);
    defer t.allocator.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try t.expectEqualStrings("dark", obj.get("theme").?.string);
    const c = obj.get("compaction").?.object;
    // The user's own enabled flag survives; the numbers are ours.
    try t.expectEqual(false, c.get("enabled").?.bool);
    try t.expectEqual(@as(i64, 10240), c.get("reserveTokens").?.integer);
    try t.expectEqual(@as(i64, 6144), c.get("keepRecentTokens").?.integer);

    // A big window keeps pi's own defaults (16384 / 20000); an empty file is fine.
    const big = try mergePiSettingsJson(t.allocator, "", 262144);
    defer t.allocator.free(big);
    const bp = try std.json.parseFromSlice(std.json.Value, t.allocator, big, .{});
    defer bp.deinit();
    const bc = bp.value.object.get("compaction").?.object;
    try t.expectEqual(@as(i64, 16384), bc.get("reserveTokens").?.integer);
    try t.expectEqual(@as(i64, 20000), bc.get("keepRecentTokens").?.integer);

    // L-31: malformed or non-object settings.json must propagate an error instead of wiping user settings.
    try expectError(error.SyntaxError, mergePiSettingsJson(t.allocator, "{bad json", 24576));
    try expectError(error.InvalidPiSettings, mergePiSettingsJson(t.allocator, "[1, 2, 3]", 24576));
    try expectError(error.InvalidPiSettings, mergePiSettingsJson(t.allocator, "42", 24576));
}

test "H-04: opencode config escapes special characters in reasoning_efforts" {
    const efforts = [_][]const u8{ "low", "high\",\"injected\":true,\"x\":\"y", "med\\slash\nline", "" };
    const entries = [_]Entry{
        .{ .id = "m1", .budget = budgetForContext(24576), .vision = false, .loaded = true, .efforts = &efforts },
    };
    const json = try opencodeJson(t.allocator, "http://127.0.0.1:12345", placeholder_key, "m1", &entries);
    defer t.allocator.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
    defer parsed.deinit();
    const m1 = parsed.value.object.get("provider").?.object.get("sushi").?.object.get("models").?.object.get("m1").?.object;
    const variants = m1.get("variants").?.object;
    try t.expect(variants.get("injected") == null);
    try t.expectEqualStrings("low", variants.get("low").?.object.get("reasoningEffort").?.string);
    try t.expectEqualStrings("high\",\"injected\":true,\"x\":\"y", variants.get("high\",\"injected\":true,\"x\":\"y").?.object.get("reasoningEffort").?.string);
    try t.expectEqualStrings("med\\slash\nline", variants.get("med\\slash\nline").?.object.get("reasoningEffort").?.string);
    try t.expect(variants.get("") == null);
}

test "opencode config: limit.output is the compaction reserve" {
    // opencode never sends max_tokens; `limit.output` is only the room it
    // keeps free before compacting.
    const entries = [_]Entry{
        .{ .id = "m1", .budget = budgetForContext(24576), .vision = false, .loaded = true },
    };
    const v1 = try opencodeJson(t.allocator, "http://127.0.0.1:12345", placeholder_key, "m1", &entries);
    defer t.allocator.free(v1);
    const p1 = try std.json.parseFromSlice(std.json.Value, t.allocator, v1, .{});
    defer p1.deinit();
    const limit = p1.value.object.get("provider").?.object.get("sushi").?.object.get("models").?.object.get("m1").?.object.get("limit").?.object;
    try t.expectEqual(@as(i64, 6144), limit.get("output").?.integer);
    try t.expect(p1.value.object.get("compaction") == null);
    try t.expectEqualStrings("sushi/m1", p1.value.object.get("model").?.string);
}

test "launch args: passthrough after --, unknown agent named, url trailing slash trimmed" {
    const parsed = try parseLaunchArgs(&.{ "codex", "--url", "http://x:1/", "--print", "--", "resume", "-a" });
    try t.expectEqual(AgentKind.codex, parsed.kind);
    try t.expectEqualStrings("http://x:1", parsed.url.?);
    try t.expect(parsed.print_only);
    try t.expectEqual(@as(usize, 2), parsed.extras.len);
    try t.expectEqualStrings("resume", parsed.extras[0]);
    try expectError(error.UnknownAgent, parseLaunchArgs(&.{"cursor"}));
    // The rebrand alias from issue #188's own wording.
    try t.expectEqual(AgentKind.codex, (try parseLaunchArgs(&.{"chatgpt"})).kind);
}

test "launch args: the removed --no-start is a usage error" {
    try expectError(error.Usage, parseLaunchArgs(&.{ "codex", "--no-start" }));
}

test "launch args: no --port leaves the port to the settings file's server.port, which falls back to sushi's own 12345" {
    try t.expectEqual(@as(?u16, null), (try parseLaunchArgs(&.{"opencode"})).port);
    try t.expectEqual(@as(?u16, 8080), (try parseLaunchArgs(&.{ "opencode", "--port", "8080" })).port);
}

test "script assembly: extras are shell-quoted onto the invocation line" {
    const script = try scriptFor(t.allocator, .codex, "http://x:1", "m1", .{ .context = 4096, .output = 1024 }, null, &.{ "resume", "it's" });
    defer t.allocator.free(script);
    try t.expect(std.mem.indexOf(u8, script, "\"$CODEX_BIN\" 'resume' 'it'\\''s'") != null);
    try t.expect(std.mem.indexOf(u8, script, "export CODEX_HOME=\"$HOME/.sushi/codex\"") != null);
}

test "codex script falls back to the desktop app's bundled CLI (ChatGPT.app rebrand)" {
    const script = try scriptFor(t.allocator, .codex, "http://x:1", "m1", .{ .context = 4096, .output = 1024 }, null, &.{});
    defer t.allocator.free(script);
    try t.expect(std.mem.indexOf(u8, script, "/Applications/ChatGPT.app") != null);
    try t.expect(std.mem.indexOf(u8, script, "/Applications/Codex.app") != null);
    try t.expect(std.mem.indexOf(u8, script, "$HOME/Applications") != null);
    try t.expect(std.mem.indexOf(u8, script, "Contents/Resources/codex") != null);
    // Never exec an empty resolution — refuse with the install hint.
    try t.expect(std.mem.indexOf(u8, script, "exit 127") != null);
    try t.expect(std.mem.indexOf(u8, script, "\n\"$CODEX_BIN\"") != null);
}

test "claude script keeps a slow local turn on one streamed request" {
    const script = try scriptFor(t.allocator, .claude, "http://x:1", "m1", budgetForContext(786432), null, &.{});
    defer t.allocator.free(script);
    for ([_][]const u8{
        "export CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK=1\n",
        "export API_TIMEOUT_MS=3600000\n",
        "export CLAUDE_STREAM_FIRST_BYTE_TIMEOUT_MS=1800000\n",
        "export CLAUDE_STREAM_IDLE_TIMEOUT_MS=1800000\n",
        "export CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS=1800000\n",
    }) |line| try t.expect(std.mem.indexOf(u8, script, line) != null);
}

test "claude script declares the advertised context window (CLAUDE_CODE_MAX_CONTEXT_TOKENS)" {
    // Claude Code assumes 200k outside its catalog; CLAUDE_CODE_MAX_CONTEXT_TOKENS is the override.
    const script = try scriptFor(t.allocator, .claude, "http://x:1", "m1", budgetForContext(786432), null, &.{});
    defer t.allocator.free(script);
    try t.expect(std.mem.indexOf(u8, script, "export CLAUDE_CODE_MAX_CONTEXT_TOKENS=786432") != null);
    try t.expect(std.mem.indexOf(u8, script, "export CLAUDE_CODE_MAX_OUTPUT_TOKENS=65536") != null);
    try t.expect(std.mem.indexOf(u8, script, "\nclaude --model 'm1'") != null);

    // An unknown context is not a claim: omit the export rather than pin a
    // number the server never advertised.
    const unknown = try scriptFor(t.allocator, .claude, "http://x:1", "m1", .{ .context = 0, .output = 8192 }, null, &.{});
    defer t.allocator.free(unknown);
    try t.expect(std.mem.indexOf(u8, unknown, "CLAUDE_CODE_MAX_CONTEXT_TOKENS") == null);
    try t.expect(std.mem.indexOf(u8, unknown, "export CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192") != null);
}

test "zcode config escapes arbitrary model ids and declares server budgets and wire maps" {
    const entries = [_]Entry{
        .{ .id = "org/model\"quoted", .budget = .{ .context = 98304, .output = 49152 }, .vision = true, .loaded = false },
        .{ .id = "glm-native", .budget = FALLBACK_BUDGET, .vision = false, .loaded = true },
    };
    const json = try zcodeConfigJson(t.allocator, "http://127.0.0.1:12345", placeholder_key, entries[0].id, &entries);
    defer t.allocator.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
    defer parsed.deinit();
    const config = parsed.value.object.get("config").?.object;
    try t.expectEqualStrings(entries[0].id, config.get("defaultModelSelection").?.object.get("modelId").?.string);
    const rules = config.get("modelConfigRules").?.object.get("providerModelRules").?.array.items;
    try t.expectEqual(@as(usize, 2), rules.len);
    const m = rules[0].object.get("config").?.object;
    try t.expectEqual(@as(i64, 98304), m.get("properties").?.object.get("contextWindow").?.integer);
    try t.expectEqualStrings("{\"max_tokens\": maxOutputTokens}", m.get("optionSpecs").?.object.get("maxOutputTokens").?.object.get("map").?.string);
    const script = try scriptFor(t.allocator, .zcode, "http://127.0.0.1:12345", entries[0].id, entries[0].budget, null, &.{ "--prompt", "it's a prompt" });
    defer t.allocator.free(script);
    try t.expect(std.mem.indexOf(u8, script, "ZCODE_PERSONAL_PROVIDER_CONFIG_FILE") != null);
    try t.expect(std.mem.indexOf(u8, script, "zcode '--prompt' 'it'\\''s a prompt'") != null);
}

test "zcode starts an on/off model thinking, its own default" {
    const entries = [_]Entry{.{ .id = "toggle", .budget = FALLBACK_BUDGET, .vision = false, .loaded = true, .efforts = &fx.on_off_efforts }};
    const json = try zcodeConfigJson(t.allocator, "http://localhost:12345", placeholder_key, entries[0].id, &entries);
    defer t.allocator.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
    defer parsed.deinit();
    try t.expectEqualStrings("on", parsed.value.object.get("config").?.object.get("defaultModelSelection").?.object.get("options").?.object.get("reasoningLevel").?.string);
}

test "zcode exposes only a model's advertised reasoning efforts" {
    const entries = [_]Entry{.{ .id = "arbitrary-native", .budget = FALLBACK_BUDGET, .vision = false, .loaded = true, .efforts = &.{ "off", "max" } }};
    const json = try zcodeConfigJson(t.allocator, "http://localhost:12345", placeholder_key, entries[0].id, &entries);
    defer t.allocator.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
    defer parsed.deinit();
    const config = parsed.value.object.get("config").?.object;
    try t.expectEqualStrings("max", config.get("defaultModelSelection").?.object.get("options").?.object.get("reasoningLevel").?.string);
    const levels = config.get("modelConfigRules").?.object.get("providerModelRules").?.array.items[0].object.get("config").?.object.get("optionSpecs").?.object.get("reasoningLevel").?.object.get("values").?.array.items;
    try t.expectEqual(@as(usize, 2), levels.len);
    try t.expectEqualStrings("off", levels[0].string);
    try t.expectEqualStrings("max", levels[1].string);
}

test "opencode config for DeepSeek-V4.1: tool calls on, reasoning_content round-trips, variants are only the words accepted" {
    try test_note.needArchs(&.{"dsv41"});
    const entries = [_]Entry{fx.dsv41Entry()};
    const json = try opencodeJson(t.allocator, "http://127.0.0.1:12345", placeholder_key, entries[0].id, &entries);
    defer t.allocator.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try t.expectEqualStrings("sushi/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw", root.get("model").?.string);
    const sushi = root.get("provider").?.object.get("sushi").?.object;
    try t.expectEqual(@as(i64, 3600000), sushi.get("options").?.object.get("chunkTimeout").?.integer);
    const m = sushi.get("models").?.object.get(entries[0].id).?.object;
    try t.expectEqual(true, m.get("tool_call").?.bool);
    try t.expectEqual(true, m.get("reasoning").?.bool);
    try t.expectEqualStrings("reasoning_content", m.get("interleaved").?.object.get("field").?.string);
    try t.expectEqual(@as(i64, 1048576), m.get("limit").?.object.get("context").?.integer);
    const variants = m.get("variants").?.object;
    var expected_variants: usize = 0;
    for (fx.dsv41Efforts()) |w| {
        if (std.mem.eql(u8, w, "on")) {
            try t.expect(variants.get(w) == null);
            continue;
        }
        expected_variants += 1;
        try t.expectEqualStrings(w, variants.get(w).?.object.get("reasoningEffort").?.string);
    }
    try t.expectEqual(expected_variants, variants.count());
    try t.expect(m.get("options") == null);
}

test "opencode config: a row without efforts is not declared a reasoning model, on/off make no variants, multi-effort keeps off" {
    const plain = [_]Entry{.{ .id = "old", .budget = budgetForContext(65536), .vision = false, .loaded = true }};
    const a = try opencodeJson(t.allocator, "http://x:1", placeholder_key, "old", &plain);
    defer t.allocator.free(a);
    try t.expect(std.mem.indexOf(u8, a, "\"reasoning\"") == null);
    const toggle = [_]Entry{.{ .id = "toggle", .budget = budgetForContext(65536), .vision = false, .loaded = true, .efforts = &fx.on_off_efforts }};
    const b = try opencodeJson(t.allocator, "http://x:1", placeholder_key, "toggle", &toggle);
    defer t.allocator.free(b);
    try t.expect(std.mem.indexOf(u8, b, "\"reasoning\": true") != null);
    try t.expect(std.mem.indexOf(u8, b, "variants") == null);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, b, .{});
    parsed.deinit();

    // Multi-effort model (Hy4.1-Flash: off, low, medium, high, xhigh, max) preserves "off" as a selectable variant.
    const hy4_efforts = [_][]const u8{ "off", "low", "medium", "high", "xhigh", "max" };
    const multi = [_]Entry{.{ .id = "hy4", .budget = budgetForContext(262144), .vision = false, .loaded = true, .efforts = &hy4_efforts }};
    const c = try opencodeJson(t.allocator, "http://x:1", placeholder_key, "hy4", &multi);
    defer t.allocator.free(c);
    const parsed_multi = try std.json.parseFromSlice(std.json.Value, t.allocator, c, .{});
    defer parsed_multi.deinit();
    const variants = parsed_multi.value.object.get("provider").?.object.get("sushi").?.object.get("models").?.object.get("hy4").?.object.get("variants").?.object;
    try t.expectEqual(hy4_efforts.len, variants.count());
    for (hy4_efforts) |w| {
        try t.expectEqualStrings(w, variants.get(w).?.object.get("reasoningEffort").?.string);
    }
}

test "opencode script: optional --standalone follows the subcommand, the model rides the config" {
    // opencode 2.x connects to a background service that never sees this env, refuses --model on its
    // default command, and refuses a flag placed before a subcommand.
    const b = budgetForContext(1048576);
    const tui = try scriptFor(t.allocator, .opencode, "http://x:1", "m1", b, "{}", &.{});
    defer t.allocator.free(tui);
    try t.expect(std.mem.indexOf(u8, tui, "\n\"$sushi_opencode_bin\" \"${sushi_opencode_flags[@]}\"\n") != null);
    try t.expect(std.mem.indexOf(u8, tui, "--model") == null);
    const run = try scriptFor(t.allocator, .opencode, "http://x:1", "m1", b, "{}", &.{ "run", "read it's" });
    defer t.allocator.free(run);
    try t.expect(std.mem.indexOf(u8, run, "\n\"$sushi_opencode_bin\" 'run' \"${sushi_opencode_flags[@]}\" 'read it'\\''s'\n") != null);
    const flag = try scriptFor(t.allocator, .opencode, "http://x:1", "m1", b, "{}", &.{"--continue"});
    defer t.allocator.free(flag);
    try t.expect(std.mem.indexOf(u8, flag, "\n\"$sushi_opencode_bin\" \"${sushi_opencode_flags[@]}\" '--continue'\n") != null);
}

const OpencodeCase = struct {
    extras: []const []const u8 = &.{},
    specs: []const []const u8,
    exit_code: u8 = 0,
    logged: []const u8 = "",
};

/// Runs every case's opencode launch script in ONE `zsh -f`, each in a subshell with fake `opencode`s on PATH in
/// the order of its specs (`dir|--version output|--help output`), and checks what the chosen fake logged and the exit code.
fn expectOpencodeFakes(cases: []const OpencodeCase) !void {
    var full = std.ArrayList(u8).empty;
    defer full.deinit(t.allocator);
    var expected = std.ArrayList(u8).empty;
    defer expected.deinit(t.allocator);
    // macOS scans each new executable on its first run; hard links to one fake share that scan.
    try full.appendSlice(t.allocator,
        \\d0=$(mktemp -d); trap 'rm -rf $d0' EXIT
        \\print -r -- '#!/bin/sh
        \\d=${0%/*}
        \\case $1 in --version) cat $d/ver;; --help) cat $d/help;; *) echo "picked ${d##*/} $*" >> ${d%/*}/log;; esac' > $d0/fake
        \\chmod +x $d0/fake
        \\
    );
    for (cases, 0..) |c, i| {
        const script = try scriptFor(t.allocator, .opencode, "http://x:1", "m1", FALLBACK_BUDGET, "{}", c.extras);
        defer t.allocator.free(script);
        try full.print(t.allocator, "(d=$d0/{d}; mkdir $d; set --", .{i});
        for (c.specs) |spec| try full.print(t.allocator, " '{s}'", .{spec});
        try full.appendSlice(t.allocator,
            \\
            \\pdirs=()
            \\for spec in "$@"; do
            \\  f=("${(@s:|:)spec}")
            \\  mkdir $d/$f[1]; pdirs+=($d/$f[1])
            \\  ln $d0/fake $d/$f[1]/opencode
            \\  print -r -- $f[2] > $d/$f[1]/ver; print -r -- $f[3] > $d/$f[1]/help
            \\done
            \\PATH="${(j.:.)pdirs}:/usr/bin:/bin"
            \\
        );
        try full.appendSlice(t.allocator, script);
        try full.appendSlice(t.allocator, "\ncat $d/log\n)\nprint -r -- \"=== $?\"\n");
        try expected.print(t.allocator, "{s}=== {d}\n", .{ c.logged, c.exit_code });
    }
    const r = try std.process.run(t.allocator, t.io, .{ .argv = &.{ "/bin/zsh", "-f", "-c", full.items } });
    defer t.allocator.free(r.stderr);
    defer t.allocator.free(r.stdout);
    try t.expectEqualStrings(expected.items, r.stdout);
}

test "opencode script: the newest opencode on PATH launches whichever comes first, and none exits 127" {
    const old = "old|1.4.2|usage: opencode [options]";
    const new = "new|opencode v2.0.18|usage: opencode --standalone";
    try expectOpencodeFakes(&.{
        .{ .extras = &.{ "run", "hi" }, .specs = &.{ old, new }, .logged = "picked new run --standalone hi\n" },
        .{ .extras = &.{ "run", "hi" }, .specs = &.{ new, old }, .logged = "picked new run --standalone hi\n" },
        // Versions compare by number, not by text: 10.0.0 outranks 9.9.9.
        .{ .specs = &.{ "nine|9.9.9|", "ten|10.0.0|" }, .logged = "picked ten \n" },
        // An unreadable version still launches when it is the only opencode, and loses to a readable one.
        .{ .specs = &.{"odd|not a version|"}, .logged = "picked odd \n" },
        .{ .specs = &.{ "odd|not a version|", "old|1.4.2|" }, .logged = "picked old \n" },
        .{ .specs = &.{}, .exit_code = 127 },
    });
}

test "grok names" {
    try t.expectEqual(AgentKind.grok, AgentKind.fromName("grok").?);
    try t.expect(std.mem.indexOf(u8, AgentKind.names, "grok") != null);
}

test "aider is not a supported agent: launch refuses it by name and never lists it" {
    try t.expect(AgentKind.fromName("aider") == null);
    try t.expect(std.mem.indexOf(u8, AgentKind.names, "aider") == null);
    try expectError(error.UnknownAgent, parseLaunchArgs(&.{"aider"}));
}

test "grok compaction threshold leaves the compaction reserve free" {
    try t.expectEqual(@as(u64, 98), grokCompactPercent(1048576));
    try t.expectEqual(@as(u64, 75), grokCompactPercent(24576));
    try t.expectEqual(@as(u64, 50), grokCompactPercent(2048));
}

test "grok config.toml for DeepSeek-V4.1: chat completions at the server, advertised budgets, only accepted efforts" {
    try test_note.needArchs(&.{"dsv41"});
    const entries = [_]Entry{fx.dsv41Entry()};
    const toml = try grokConfigToml(t.allocator, "http://127.0.0.1:12345", placeholder_key, entries[0].id, entries[0].budget, &entries);
    defer t.allocator.free(toml);
    for ([_][]const u8{
        "[models]\ndefault = \"DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw\"\n",
        "[session]\nauto_compact_threshold_percent = 98\n",
        "[model.\"DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw\"]\n",
        "model = \"DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw\"\n",
        "base_url = \"http://127.0.0.1:12345/v1\"\n",
        "api_backend = \"chat_completions\"\n",
        "api_key = \"sushi\"\n",
        "context_window = 1048576\n",
        "max_completion_tokens = 65536\n",
        "supports_reasoning_effort = true\n",
        "reasoning_effort = \"high\"\n",
        "[[model.\"DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw\".reasoning_efforts]]\nid = \"max\"\nvalue = \"max\"\n",
    }) |needle| try t.expect(std.mem.indexOf(u8, toml, needle) != null);
    for (fx.dsv41Efforts()) |w| {
        var needle_buf: [64]u8 = undefined;
        const needle = try std.fmt.bufPrint(&needle_buf, "id = \"{s}\"\nvalue = \"{s}\"\n", .{ w, w });
        try t.expect(std.mem.indexOf(u8, toml, needle) != null);
    }
    try t.expect(std.mem.indexOf(u8, toml, "id = \"on\"") == null);
}

test "grok config.toml escapes ids, lists every row, and leaves effort off for a row without any" {
    const entries = [_]Entry{
        .{ .id = "org/m\"q", .budget = FALLBACK_BUDGET, .vision = false, .loaded = true },
        .{ .id = "second", .budget = budgetForContext(65536), .vision = false, .loaded = false, .efforts = &.{ "low", "xhigh" } },
    };
    const toml = try grokConfigToml(t.allocator, "http://h:1", placeholder_key, entries[0].id, entries[0].budget, &entries);
    defer t.allocator.free(toml);
    try t.expect(std.mem.indexOf(u8, toml, "[model.\"org/m\\\"q\"]\n") != null);
    const second = std.mem.indexOf(u8, toml, "[model.\"second\"]").?;
    try t.expect(std.mem.indexOf(u8, toml[0..second], "supports_reasoning_effort") == null);
    // No advertised default: the first listed word.
    try t.expect(std.mem.indexOf(u8, toml[second..], "reasoning_effort = \"low\"\n") != null);
}

test "grok script: its own GROK_HOME, the chosen model, extras quoted" {
    const e = fx.dsv41Entry();
    const script = try scriptFor(t.allocator, .grok, "http://x:1", e.id, e.budget, null, &.{ "-p", "read README.md" });
    defer t.allocator.free(script);
    try t.expect(std.mem.indexOf(u8, script, "export GROK_HOME=\"$HOME/.sushi/grok\"\n") != null);
    try t.expect(std.mem.indexOf(u8, script, "\ngrok --model 'DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw' '-p' 'read README.md'\n") != null);
}

test "parseChatEntries reads default_reasoning_effort" {
    var models = try parseChatEntries(t.allocator,
        \\{"data":[{"id":"glm","reasoning_efforts":["low","high","max"],"default_reasoning_effort":"high"},{"id":"old"}]}
    );
    defer models.deinit();
    try t.expectEqualStrings("high", models.entries[0].default_effort.?);
    try t.expect(models.entries[1].default_effort == null);
}

const hostile_id = "x'; touch PWNED #$(id)\"\\";
const hostile_quoted = "'x'\\''; touch PWNED #$(id)\"\\'";

test "script: a model id with spaces, quotes, ; and $() stays one shell word in every agent" {
    const b = budgetForContext(786432);
    const spaced = try scriptFor(t.allocator, .claude, "http://x:1", "My Model (copy)", b, null, &.{});
    defer t.allocator.free(spaced);
    try t.expect(std.mem.indexOf(u8, spaced, "\nclaude --model 'My Model (copy)'\n") != null);
    try t.expect(std.mem.indexOf(u8, spaced, "export ANTHROPIC_DEFAULT_OPUS_MODEL='My Model (copy)'\n") != null);

    const claude = try scriptFor(t.allocator, .claude, "http://x:1", hostile_id, b, null, &.{});
    defer t.allocator.free(claude);
    try t.expect(std.mem.indexOf(u8, claude, "export CLAUDE_CODE_SUBAGENT_MODEL=" ++ hostile_quoted ++ "\n") != null);
    try t.expect(std.mem.indexOf(u8, claude, "\nclaude --model " ++ hostile_quoted ++ "\n") != null);

    const pi = try scriptFor(t.allocator, .pi, "http://x:1", hostile_id, b, null, &.{});
    defer t.allocator.free(pi);
    try t.expect(std.mem.indexOf(u8, pi, "\npi --provider sushi --model " ++ hostile_quoted ++ "\n") != null);

    const omp = try scriptFor(t.allocator, .omp, "http://x:1", hostile_id, b, null, &.{});
    defer t.allocator.free(omp);
    try t.expect(std.mem.indexOf(u8, omp, "\nomp --model 'sushi/x'\\''; touch PWNED #$(id)\"\\'\n") != null);

    const claude_url = try scriptFor(t.allocator, .claude, "http://h'; touch PWNED #", "m1", b, null, &.{});
    defer t.allocator.free(claude_url);
    try t.expect(std.mem.indexOf(u8, claude_url, "export ANTHROPIC_BASE_URL='http://h'\\''; touch PWNED #'\n") != null);
}

test "script: the opencode config is single-quote escaped as one env value" {
    const script = try scriptFor(t.allocator, .opencode, "http://x:1", "m1", FALLBACK_BUDGET, "{\"model\": \"it's\"}", &.{});
    defer t.allocator.free(script);
    try t.expect(std.mem.indexOf(u8, script, "export OPENCODE_CONFIG_CONTENT='{\"model\": \"it'\\''s\"}'\n") != null);
}

test "config writers escape ids and urls so hostile ones stay data" {
    const id = "a\"b\\c'd";
    const entries = [_]Entry{.{ .id = id, .budget = FALLBACK_BUDGET, .vision = false, .loaded = true }};
    const oc = try opencodeJson(t.allocator, "http://h\"x:1", placeholder_key, id, &entries);
    defer t.allocator.free(oc);
    const oc_parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, oc, .{});
    defer oc_parsed.deinit();
    try t.expectEqualStrings("sushi/" ++ id, oc_parsed.value.object.get("model").?.string);
    try t.expect(oc_parsed.value.object.get("provider").?.object.get("sushi").?.object.get("models").?.object.get(id) != null);

    const pi = try piModelsJson(t.allocator, "http://h\"x:1", placeholder_key, &entries);
    defer t.allocator.free(pi);
    const pi_parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, pi, .{});
    defer pi_parsed.deinit();
    const pi_models = pi_parsed.value.object.get("providers").?.object.get("sushi").?.object.get("models").?.array.items;
    try t.expectEqualStrings(id, pi_models[0].object.get("id").?.string);

    const codex = try codexConfigToml(t.allocator, "http://h:1", id, FALLBACK_BUDGET, "/x");
    defer t.allocator.free(codex);
    try t.expect(std.mem.indexOf(u8, codex, "\nmodel = \"a\\\"b\\\\c'd\"\n") != null);

    const omp = try ompModelsYml(t.allocator, "http://h:1", placeholder_key, &entries);
    defer t.allocator.free(omp);
    try t.expect(std.mem.indexOf(u8, omp, "      - id: \"a\\\"b\\\\c'd\"\n") != null);

    const hermes = try hermesConfigYaml(t.allocator, "http://h:1", placeholder_key, id, &entries);
    defer t.allocator.free(hermes);
    try t.expect(std.mem.indexOf(u8, hermes, "  default: \"a\\\"b\\\\c'd\"\n") != null);
    try t.expect(std.mem.indexOf(u8, hermes, "      \"a\\\"b\\\\c'd\":\n") != null);
}

test "opencode --think applies only to selected model and uses SDK spelling" {
    try test_note.needArchs(&.{ "qwen4", "dsv41" });
    const entries = [_]Entry{
        .{ .id = "qwen", .budget = FALLBACK_BUDGET, .vision = false, .loaded = true, .efforts = fx.qwen4Efforts() },
        .{ .id = "dsv41", .budget = FALLBACK_BUDGET, .vision = false, .loaded = false, .efforts = fx.dsv41Efforts() },
    };
    for ([_][]const u8{ "off", "low", "medium", "xhigh" }) |effort| {
        const text = try opencodeJsonWithEffort(t.allocator, "http://localhost:12345", placeholder_key, "qwen", &entries, effort);
        defer t.allocator.free(text);
        const json = try std.json.parseFromSlice(std.json.Value, t.allocator, text, .{});
        defer json.deinit();
        const models = json.value.object.get("provider").?.object.get("sushi").?.object.get("models").?.object;
        const options = models.get("qwen").?.object.get("options").?.object;
        try t.expectEqualStrings(effort, options.get("reasoningEffort").?.string);
        try t.expect(options.get("reasoning_effort") == null);
        try t.expect(models.get("dsv41").?.object.get("options") == null);
    }
    try expectError(error.UnsupportedReasoningEffort, opencodeJsonWithEffort(t.allocator, "http://localhost:12345", placeholder_key, "qwen", &entries, "high"));
}

test "opencode --think rejects unadvertised or absent reasoning support" {
    const plain = [_]Entry{.{ .id = "plain", .budget = FALLBACK_BUDGET, .vision = false, .loaded = true }};
    try expectError(error.UnsupportedReasoningEffort, opencodeJsonWithEffort(t.allocator, "http://localhost:12345", placeholder_key, "plain", &plain, "xhigh"));
    const parsed = try parseLaunchArgs(&.{ "opencode", "--think", "xhigh", "--", "run", "hello" });
    try t.expectEqualStrings("xhigh", parsed.think.?);
    try t.expectEqualStrings("run", parsed.extras[0]);
    try expectError(error.Usage, parseLaunchArgs(&.{ "opencode", "--think" }));
    try expectError(error.Usage, parseLaunchArgs(&.{ "pi", "--think", "xhigh" }));
}

test "opencode persist flag is explicit and agent scoped" {
    try t.expect((try parseLaunchArgs(&.{ "opencode", "--persist", "--think", "xhigh" })).persist);
    try t.expect(!(try parseLaunchArgs(&.{"opencode"})).persist);
    try expectError(error.Usage, parseLaunchArgs(&.{ "pi", "--persist" }));
}

const dsh_rows = [_]Entry{
    .{
        .id = "big-1m",
        .budget = budgetForContext(1048576),
        .vision = true,
        .loaded = true,
        .efforts = &.{ "off", "low", "high", "max" },
        .default_effort = "high",
    },
    .{ .id = "plain", .budget = budgetForContext(24576), .vision = false, .loaded = false },
};

test "dsh patch: default model, provider wiring and the key header" {
    const yml = try dshPatchYaml(t.allocator, "http://127.0.0.1:12345", "big-1m", "sushi", &dsh_rows);
    defer t.allocator.free(yml);
    for ([_][]const u8{
        "- id: agent-default-model\n  name: \"@deepseek-ai/dsh-agent-default-model\"\n  config:\n    provider: sushi\n    model: \"big-1m\"\n",
        "- id: llm-pi-ai\n  name: \"@deepseek-ai/dsh-llm-pi-ai\"\n",
        "        api: openai-completions\n        baseURL: \"http://127.0.0.1:12345/v1\"\n",
        "        headers:\n          Authorization: \"Bearer sushi\"\n",
        "          supportsDeveloperRole: false\n          supportsReasoningEffort: true\n          maxTokensField: max_tokens\n",
        "        reasoning: high\n",
    }) |want| try t.expect(std.mem.indexOf(u8, yml, want) != null);
    try t.expect(std.mem.indexOf(u8, yml, "ui-settings-general") == null);
}

test "dsh patch: each row keeps its own window, output cap, input and efforts" {
    const yml = try dshPatchYaml(t.allocator, "http://h:1", "big-1m", "sushi", &dsh_rows);
    defer t.allocator.free(yml);
    const ds = "          - id: \"big-1m\"\n            name: \"big-1m (sushi)\"\n" ++
        "            contextWindow: 1048576\n            maxTokens: 256000\n            input: [text, image]\n" ++
        "            reasoningEfforts:\n              \"off\": \"off\"\n              \"low\": \"low\"\n" ++
        "              \"high\": \"high\"\n              \"max\": \"max\"\n";
    try t.expect(std.mem.indexOf(u8, yml, ds) != null);
    const plain = "          - id: \"plain\"\n            name: \"plain (sushi)\"\n" ++
        "            contextWindow: 24576\n            maxTokens: 12288\n            input: [text]\n";
    try t.expect(std.mem.indexOf(u8, yml, plain) != null);
    try t.expectEqual(@as(?usize, null), std.mem.indexOf(u8, yml[std.mem.indexOf(u8, yml, plain).?..], "reasoningEfforts"));
}

test "dsh patch: an on/off row maps on to high, a server-only word is dropped" {
    const rows = [_]Entry{.{ .id = "m", .budget = FALLBACK_BUDGET, .vision = false, .loaded = true, .efforts = &.{ "off", "on", "bogus" }, .default_effort = "on" }};
    const yml = try dshPatchYaml(t.allocator, "http://h:1", "m", "sushi", &rows);
    defer t.allocator.free(yml);
    try t.expect(std.mem.indexOf(u8, yml, "              \"off\": \"off\"\n              \"high\": \"on\"\n") != null);
    try t.expect(std.mem.indexOf(u8, yml, "bogus") == null);
    try t.expect(std.mem.indexOf(u8, yml, "        reasoning: high\n") != null);
}

test "dsh patch: a row without efforts declares none and sets no default level" {
    const rows = [_]Entry{.{ .id = "m", .budget = FALLBACK_BUDGET, .vision = false, .loaded = true }};
    const yml = try dshPatchYaml(t.allocator, "http://h:1", "m", "sushi", &rows);
    defer t.allocator.free(yml);
    try t.expect(std.mem.indexOf(u8, yml, "reasoning") == null);
}

test "dsh patch: ids, url and key are escaped as YAML double-quoted data" {
    const id = "a\"b\\c'd\ne";
    const rows = [_]Entry{.{ .id = id, .budget = FALLBACK_BUDGET, .vision = false, .loaded = true }};
    const yml = try dshPatchYaml(t.allocator, "http://h\"x:1", id, "k\"ey", &rows);
    defer t.allocator.free(yml);
    try t.expect(std.mem.indexOf(u8, yml, "model: \"a\\\"b\\\\c'd\\ne\"\n") != null);
    try t.expect(std.mem.indexOf(u8, yml, "- id: \"a\\\"b\\\\c'd\\ne\"\n") != null);
    try t.expect(std.mem.indexOf(u8, yml, "baseURL: \"http://h\\\"x:1/v1\"\n") != null);
    try t.expect(std.mem.indexOf(u8, yml, "Authorization: \"Bearer k\\\"ey\"\n") != null);
}

test "dsh output cap: half the window up to 256000, never below 1024" {
    try t.expectEqual(@as(u64, 256000), dshMaxTokens(budgetForContext(1048576)));
    try t.expectEqual(@as(u64, 131072), dshMaxTokens(budgetForContext(262144)));
    try t.expectEqual(@as(u64, 1024), dshMaxTokens(budgetForContext(1500)));
    try t.expectEqual(@as(u64, 16384), dshMaxTokens(budgetForContext(0)));
}

test "dsh script: the user's dsh when installed, else npx, with the generated layer after --patch" {
    const script = try scriptFor(t.allocator, .dsh, "http://x:1", "m1", FALLBACK_BUDGET, null, &.{ "--no-open", "a b" });
    defer t.allocator.free(script);
    try t.expect(std.mem.indexOf(u8, script, "--profile web --patch \"$HOME/.sushi/dsh/patch.yml\" '--no-open' 'a b'\n") != null);
    try t.expect(std.mem.indexOf(u8, script, "command -v dsh") != null);
    try t.expect(std.mem.indexOf(u8, script, "npx --yes " ++ dsh_scope) != null);
    try t.expect(std.mem.indexOf(u8, script, "exit 127") != null);
}

test "launch args: dsh is a named agent and takes no opencode-only flag" {
    try t.expectEqual(AgentKind.dsh, AgentKind.fromName("dsh").?);
    try t.expect(std.mem.indexOf(u8, AgentKind.names, "dsh") != null);
    try expectError(error.Usage, parseLaunchArgs(&.{ "dsh", "--think", "high" }));
}

test "launch args: -h anywhere before -- asks for usage, and a port is 1..65535" {
    try expectError(error.Help, parseLaunchArgs(&.{"-h"}));
    try expectError(error.Help, parseLaunchArgs(&.{"--help"}));
    try expectError(error.Help, parseLaunchArgs(&.{ "codex", "-h" }));
    try t.expectEqual(@as(usize, 2), (try parseLaunchArgs(&.{ "codex", "--", "-h", "--help" })).extras.len);
    try expectError(error.Usage, parseLaunchArgs(&.{ "codex", "--port", "0" }));
    try expectError(error.Usage, parseLaunchArgs(&.{ "codex", "--port", "70000" }));
}

test "launch args: agy is a named agent, accepts --think, and refuses --persist" {
    try t.expectEqual(AgentKind.agy, AgentKind.fromName("agy").?);
    try t.expect(std.mem.indexOf(u8, AgentKind.names, "agy") != null);
    const parsed = try parseLaunchArgs(&.{ "agy", "--model", "org/local-model", "--think", "low", "--print", "--", "--output-format", "json" });
    try t.expectEqual(AgentKind.agy, parsed.kind);
    try t.expectEqualStrings("org/local-model", parsed.model.?);
    try t.expectEqualStrings("low", parsed.think.?);
    try t.expect(parsed.print_only);
    try t.expectEqual(@as(usize, 2), parsed.extras.len);
    try expectError(error.Usage, parseLaunchArgs(&.{ "agy", "--persist" }));
    try expectError(error.Usage, parseLaunchArgs(&.{ "agy", "--think" }));
}

test "agy settings: writes gemini provider customModels for every entry, ensures selected model, and escapes special chars" {
    const rows = [_]Entry{
        .{ .id = "org/local-flash-stq-2.7bpw", .budget = FALLBACK_BUDGET, .vision = true, .loaded = true },
        .{ .id = "model\"with\\quote", .budget = FALLBACK_BUDGET, .vision = false, .loaded = false },
    };
    const json = try agySettingsJson(t.allocator, "org/local-flash-stq-2.7bpw", &rows);
    defer t.allocator.free(json);

    var doc = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
    defer doc.deinit();
    const root = doc.value.object;
    try t.expectEqualStrings("gemini", root.get("modelProvider").?.string);
    const models = root.get("customModelsConfig").?.object.get("customModels").?.object;
    try t.expectEqual(@as(usize, 2), models.count());
    const m1 = models.get("org/local-flash-stq-2.7bpw").?.object;
    try t.expectEqualStrings("gemini-api://org/local-flash-stq-2.7bpw", m1.get("modelName").?.string);
    try t.expectEqualStrings("org/local-flash-stq-2.7bpw", m1.get("label").?.string);
    const m2 = models.get("model\"with\\quote").?.object;
    try t.expectEqualStrings("gemini-api://model\"with\\quote", m2.get("modelName").?.string);

    // Fallback when entries is empty or omits the selected model.
    const solo = try agySettingsJson(t.allocator, "selected-only", &.{});
    defer t.allocator.free(solo);
    var solo_doc = try std.json.parseFromSlice(std.json.Value, t.allocator, solo, .{});
    defer solo_doc.deinit();
    const solo_models = solo_doc.value.object.get("customModelsConfig").?.object.get("customModels").?.object;
    try t.expectEqual(@as(usize, 1), solo_models.count());
    try t.expectEqualStrings("gemini-api://selected-only", solo_models.get("selected-only").?.object.get("modelName").?.string);
}

test "agy script: exports GEMINI_API_KEY and GOOGLE_GEMINI_BASE_URL without /v1, supports --think and extras" {
    const script = try scriptForWithThink(
        t.allocator,
        .agy,
        "http://127.0.0.1:12345",
        "k3y",
        "org/local-flash",
        FALLBACK_BUDGET,
        null,
        "low",
        &.{ "--output-format", "json" },
    );
    defer t.allocator.free(script);
    try t.expect(std.mem.indexOf(u8, script, "export GEMINI_API_KEY='k3y'\n") != null);
    try t.expect(std.mem.indexOf(u8, script, "export GOOGLE_GEMINI_BASE_URL='http://127.0.0.1:12345'\n") != null);
    try t.expect(std.mem.indexOf(u8, script, "/v1") == null);
    try t.expect(std.mem.indexOf(u8, script, "command -v agy") != null);
    try t.expect(std.mem.indexOf(u8, script, "exit 127") != null);
    try t.expect(std.mem.indexOf(u8, script, "agy --settings \"$HOME/.sushi/agy/settings.json\" --model 'org/local-flash' --effort 'low' '--output-format' 'json'\n") != null);

    // Without --think, no --effort flag is emitted; shell metacharacters in model id are safely quoted.
    const plain = try scriptFor(t.allocator, .agy, "http://127.0.0.1:8080", "bad'$(id)", FALLBACK_BUDGET, null, &.{});
    defer t.allocator.free(plain);
    try t.expect(std.mem.indexOf(u8, plain, "--effort") == null);
    try t.expect(std.mem.indexOf(u8, plain, "export GEMINI_API_KEY='sushi'\n") != null);
    try t.expect(std.mem.indexOf(u8, plain, "--model 'bad'\\''$(id)'\n") != null);
}

test "agy --think validates requested effort against model advertised efforts" {
    const with_efforts = Entry{
        .id = "qwen",
        .budget = FALLBACK_BUDGET,
        .vision = false,
        .loaded = true,
        .efforts = &.{ "off", "low", "medium", "xhigh" },
    };
    try validateRequestedEffort(with_efforts, null);
    try validateRequestedEffort(with_efforts, "off");
    try validateRequestedEffort(with_efforts, "low");
    try validateRequestedEffort(with_efforts, "xhigh");
    try expectError(error.UnsupportedReasoningEffort, validateRequestedEffort(with_efforts, "high"));
    try expectError(error.UnsupportedReasoningEffort, validateRequestedEffort(with_efforts, "bogus"));

    const without_efforts = Entry{
        .id = "plain",
        .budget = FALLBACK_BUDGET,
        .vision = false,
        .loaded = true,
    };
    try validateRequestedEffort(without_efforts, null);
    try expectError(error.UnsupportedReasoningEffort, validateRequestedEffort(without_efforts, "low"));
}

test "R3A-03: grokCompactPercent clamps small ctx below compactionReserve and avoids u64 overflow" {
    try t.expectEqual(@as(u64, 50), grokCompactPercent(512));
    try t.expectEqual(@as(u64, 50), grokCompactPercent(1024));
    try t.expectEqual(@as(u64, 90), grokCompactPercent(0));
    try t.expect(grokCompactPercent(std.math.maxInt(u64)) <= 100);

    const a = t.allocator;
    const entries = [_]Entry{.{
        .id = "tiny-ctx",
        .budget = budgetForContext(512),
        .vision = false,
        .loaded = true,
    }};
    const toml = try grokConfigToml(a, "http://127.0.0.1:8080/v1", placeholder_key, "tiny-ctx", budgetForContext(512), &entries);
    defer a.free(toml);
    try t.expect(std.mem.indexOf(u8, toml, "auto_compact_threshold_percent = 50") != null);
    try t.expect(std.mem.indexOf(u8, toml, "tiny-ctx") != null);
}

test "launch key: explicit, then server key, then SUSHI_API_KEY, then the placeholder" {
    try t.expectEqualStrings("e", resolveLaunchKey("e", "s", "v"));
    try t.expectEqualStrings("s", resolveLaunchKey(null, "s", "v"));
    try t.expectEqualStrings("s", resolveLaunchKey("", "s", "v"));
    try t.expectEqualStrings("v", resolveLaunchKey(null, null, "v"));
    try t.expectEqualStrings(placeholder_key, resolveLaunchKey(null, null, null));
    try t.expectEqualStrings(placeholder_key, resolveLaunchKey(null, "", ""));
}

test "launch key: a SUSHI_API_KEY reaches every agent's config and script" {
    const a = t.allocator;
    const key = resolveLaunchKey(null, null, "env-k\"ey");
    const entries = [_]Entry{.{ .id = "m1", .budget = .{ .context = 131072, .output = 32768 }, .vision = false, .loaded = true }};
    const base = "http://127.0.0.1:12345";

    const claude = try scriptForWithThink(a, .claude, base, key, "m1", entries[0].budget, null, null, &.{});
    defer a.free(claude);
    try t.expect(std.mem.indexOf(u8, claude, "export ANTHROPIC_AUTH_TOKEN='env-k\"ey'\n") != null);

    const grok = try grokConfigToml(a, base, key, "m1", entries[0].budget, &entries);
    defer a.free(grok);
    try t.expect(std.mem.indexOf(u8, grok, "api_key = \"env-k\\\"ey\"\n") != null);

    const oc = try opencodeJson(a, base, key, "m1", &entries);
    defer a.free(oc);
    var oc_doc = try std.json.parseFromSlice(std.json.Value, a, oc, .{});
    defer oc_doc.deinit();
    try t.expectEqualStrings("env-k\"ey", oc_doc.value.object.get("provider").?.object.get("sushi").?.object.get("options").?.object.get("apiKey").?.string);

    const pi = try piModelsJson(a, base, key, &entries);
    defer a.free(pi);
    var pi_doc = try std.json.parseFromSlice(std.json.Value, a, pi, .{});
    defer pi_doc.deinit();
    try t.expectEqualStrings("env-k\"ey", pi_doc.value.object.get("providers").?.object.get("sushi").?.object.get("apiKey").?.string);

    const dsh = try dshPatchYaml(a, base, "m1", key, &entries);
    defer a.free(dsh);
    try t.expect(std.mem.indexOf(u8, dsh, "Authorization: \"Bearer env-k\\\"ey\"\n") != null);

    const agy = try scriptForWithThink(a, .agy, base, key, "m1", entries[0].budget, null, null, &.{});
    defer a.free(agy);
    try t.expect(std.mem.indexOf(u8, agy, "export GEMINI_API_KEY='env-k\"ey'\n") != null);

    const omp = try ompModelsYml(a, base, key, &entries);
    defer a.free(omp);
    try t.expect(std.mem.indexOf(u8, omp, "apiKey: \"env-k\\\"ey\"\n") != null);

    const hermes = try hermesConfigYaml(a, base, key, "m1", &entries);
    defer a.free(hermes);
    try t.expect(std.mem.indexOf(u8, hermes, "  api_key: \"env-k\\\"ey\"\n") != null);

    const hermes_env = try hermesEnvFile(a, base, key);
    defer a.free(hermes_env);
    try t.expect(std.mem.indexOf(u8, hermes_env, "OPENAI_API_KEY=\"env-k\\\"ey\"\n") != null);

    const zcode = try zcodeConfigJson(a, base, key, "m1", &entries);
    defer a.free(zcode);
    try t.expect(std.mem.indexOf(u8, zcode, "\"apiKey\":\"env-k\\\"ey\"") != null);
}

test "launch: fetchChatEntries sends Authorization Bearer key and surfaces 401 as error.Unauthorized" {
    const a = t.allocator;
    const io = t.io;
    const fd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    defer _ = std.c.close(fd);
    var addr: std.c.sockaddr.in = .{ .port = 0, .addr = std.mem.nativeToBig(u32, 0x7f000001) };
    var len: std.c.socklen_t = @sizeOf(@TypeOf(addr));
    if (std.c.bind(fd, @ptrCast(&addr), len) != 0) return error.BindFailed;
    if (std.c.listen(fd, 4) != 0) return error.ListenFailed;
    if (std.c.getsockname(fd, @ptrCast(&addr), &len) != 0) return error.SocknameFailed;
    const port = std.mem.bigToNative(u16, addr.port);

    const Handler = struct {
        fd: c_int,
        fn run(self: *@This()) void {
            var n_handled: usize = 0;
            while (n_handled < 2) : (n_handled += 1) {
                const c = std.c.accept(self.fd, null, null);
                if (c < 0) return;
                defer _ = std.c.close(c);
                var buf: [4096]u8 = undefined;
                var total: usize = 0;
                while (total < buf.len) {
                    const r = std.c.read(c, buf[total..].ptr, buf.len - total);
                    if (r <= 0) break;
                    total += @intCast(r);
                    if (std.mem.indexOf(u8, buf[0..total], "\r\n\r\n") != null) break;
                }
                const ok_body = "{\"data\":[{\"id\":\"m1\",\"loaded\":true,\"context_length\":8192}]}";
                const err_body = "{\"error\":\"missing api key\"}";
                const ok = std.mem.indexOf(u8, buf[0..total], "Bearer secret-launch-key") != null;
                const resp = if (ok)
                    std.fmt.comptimePrint("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ ok_body.len, ok_body })
                else
                    std.fmt.comptimePrint("HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ err_body.len, err_body });
                var off: usize = 0;
                while (off < resp.len) {
                    const w = std.c.write(c, resp[off..].ptr, resp.len - off);
                    if (w <= 0) break;
                    off += @intCast(w);
                }
            }
        }
    };
    var handler: Handler = .{ .fd = fd };
    const th = try std.Thread.spawn(.{}, Handler.run, .{&handler});
    defer th.join();
    errdefer _ = std.c.shutdown(fd, std.c.SHUT.RDWR);

    const base_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(base_url);

    // Matching key succeeds and parses /v1/models.
    var models = try fetchChatEntries(a, io, base_url, "secret-launch-key");
    defer models.deinit();
    try t.expectEqual(@as(usize, 1), models.entries.len);
    try t.expectEqualStrings("m1", models.entries[0].id);

    // Wrong key returns error.Unauthorized so cmdLaunch tells the user to export SUSHI_API_KEY.
    try expectError(error.Unauthorized, fetchChatEntries(a, io, base_url, placeholder_key));
}

test "launch: agent configs and private launch scripts are written with 0600 permissions" {
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var home_buf: [std.fs.max_path_bytes]u8 = undefined;
    const home = home_buf[0..try tmp.dir.realPath(io, &home_buf)];

    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const home_z = try a.dupeSentinel(u8, home, 0);
    defer a.free(home_z);
    const prev_home = std.c.getenv("HOME");
    const prev_copy = if (prev_home) |p| try a.dupeSentinel(u8, std.mem.span(p), 0) else null;
    defer {
        if (prev_copy) |p| {
            _ = c_env.setenv("HOME", p.ptr, 1);
            a.free(p);
        } else {
            _ = c_env.unsetenv("HOME");
        }
    }
    _ = c_env.setenv("HOME", home_z.ptr, 1);

    const entries = [_]Entry{
        .{ .id = "m1", .budget = .{ .context = 8192, .output = 4096 }, .vision = false, .loaded = true },
    };
    // Pre-create a world-readable grok config to ensure overwriting tightens permissions back to 0600.
    try tmp.dir.createDirPath(io, ".sushi/grok");
    {
        const pre = try tmp.dir.createFile(io, ".sushi/grok/config.toml", .{ .truncate = true, .permissions = .fromMode(0o644) });
        defer pre.close(io);
        try pre.setPermissions(io, .fromMode(0o644));
        try pre.writeStreamingAll(io, "stale");
    }

    try writeConfigs(a, io, .grok, "http://127.0.0.1:12345", "secret-key", "m1", entries[0].budget, &entries);
    try writeConfigs(a, io, .hermes, "http://127.0.0.1:12345", "secret-key", "m1", entries[0].budget, &entries);
    try writeConfigs(a, io, .pi, "http://127.0.0.1:12345", "secret-key", "m1", entries[0].budget, &entries);
    try writeConfigs(a, io, .dsh, "http://127.0.0.1:12345", "secret-key", "m1", entries[0].budget, &entries);

    for ([_][]const u8{
        ".sushi/grok/config.toml",
        ".sushi/hermes/.env",
        ".sushi/hermes/config.yaml",
        ".sushi/pi/models.json",
        ".sushi/dsh/patch.yml",
    }) |rel| {
        const st = try tmp.dir.statFile(io, rel, .{});
        try t.expectEqual(@as(u32, 0o600), st.permissions.toMode() & 0o777);
    }

    const script_path = try writePrivateLaunchScript(a, io, .claude, "export ANTHROPIC_AUTH_TOKEN='secret-key'\n");
    defer {
        std.Io.Dir.deleteFileAbsolute(io, script_path) catch {};
        a.free(script_path);
    }
    const f = try std.Io.Dir.openFileAbsolute(io, script_path, .{});
    defer f.close(io);
    const st = try f.stat(io);
    try t.expectEqual(@as(u32, 0o600), st.permissions.toMode() & 0o777);
}
