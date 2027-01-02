//! Project-agnostic workspace tools, RO/RW tool policy gate, compact OpenAI tool schemas,
//! chat request builder, and uniform UTF-8-safe head+tail output clipping for native Sushi
//! MCP workers (MLX-free, host tier).
//!
//! Works identically across any project root (Python, JS/TS, Rust, Go, Swift, Zig, docs,
//! or non-git directories). All filesystem access goes through `src/workspace_fs.zig`.
const std = @import("std");
const builtin = @import("builtin");
pub const posix = std.posix;
const json_text = @import("../text/json_text.zig");
const workspace_fs = @import("../workspace_fs.zig");
const worker_types = @import("worker_types.zig");

const AccessMode = worker_types.AccessMode;
const DeliveryMode = worker_types.DeliveryMode;
const HistoryMsg = worker_types.HistoryMsg;
const SamplingParams = worker_types.SamplingParams;
const ToolExecResult = worker_types.ToolExecResult;

const truncateUtf8 = workspace_fs.truncateUtf8;
const trimLeadingUtf8Continuation = workspace_fs.trimLeadingUtf8Continuation;
const trimTrailingIncompleteUtf8 = workspace_fs.trimTrailingIncompleteUtf8;

// ── Uniform Tool Output Clipping & Limits ───────────────────────────────

pub const CLIP_HEAD_BYTES: usize = 12 * 1024;
pub const CLIP_TAIL_BYTES: usize = 12 * 1024;
pub const MAX_TOOL_OUTPUT_BYTES: usize = CLIP_HEAD_BYTES + CLIP_TAIL_BYTES;

pub const MAX_READ_LINES: usize = 300;
pub const MAX_READ_OUTPUT_BYTES: usize = MAX_TOOL_OUTPUT_BYTES;
pub const MAX_FILE_LOAD_BYTES: usize = 16 * 1024 * 1024;
pub const BASH_DEFAULT_TIMEOUT_MS: u64 = 60_000;
pub const BASH_MIN_TIMEOUT_MS: u64 = 1_000;
pub const BASH_MAX_TIMEOUT_MS: u64 = 300_000;
pub const BASH_HEAD_BYTES: usize = CLIP_HEAD_BYTES;
pub const BASH_TAIL_BYTES: usize = CLIP_TAIL_BYTES;

pub const GREP_MAX_PATTERN_BYTES: usize = 256;
pub const GREP_DEFAULT_MATCHES: usize = 50;
pub const GREP_MAX_MATCHES: usize = 200;
pub const GREP_MAX_FILE_BYTES: usize = 1024 * 1024;
pub const GREP_MAX_FILES: usize = 4000;
pub const GREP_MAX_DEPTH: usize = 16;
pub const GREP_MAX_OUTPUT_BYTES: usize = MAX_TOOL_OUTPUT_BYTES;
pub const GREP_MAX_LINE_BYTES: usize = 240;

/// Universally generated / VCS cache directories skipped during recursive `grep`.
const grep_skip_dirs = [_][]const u8{
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".next",
    ".zig-cache",
    "zig-out",
    ".mlx-build",
};

/// Returns a UTF-8-safe head+tail clipped copy of `text` bounded to `head_bytes + tail_bytes`
/// plus the truncation marker when `text.len > head_bytes + tail_bytes`.
pub fn clipHeadTail(
    allocator: std.mem.Allocator,
    text: []const u8,
    head_bytes: usize,
    tail_bytes: usize,
) error{OutOfMemory}![]u8 {
    if (text.len <= head_bytes +| tail_bytes) {
        return allocator.dupe(u8, text);
    }
    const head_clean = truncateUtf8(text, head_bytes);
    const rem_after_head = text.len - head_clean.len;
    const take_tail = @min(rem_after_head, tail_bytes);
    const tail_clean = trimLeadingUtf8Continuation(text[text.len - take_tail ..]);
    const omitted = text.len -| (head_clean.len + tail_clean.len);
    if (omitted == 0) {
        return allocator.dupe(u8, text);
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, head_clean);
    try out.print(allocator, "\n...[truncated {d} bytes]...\n", .{omitted});
    try out.appendSlice(allocator, tail_clean);
    return out.toOwnedSlice(allocator);
}

/// Uniform owned-buffer head+tail guard: zero-copy passthrough when `owned.len <= head_bytes + tail_bytes`,
/// otherwise replaces `owned` with its UTF-8-safe clipped form and frees the original buffer.
/// On `error.OutOfMemory`, `owned` is NOT freed and remains caller-owned (standard Zig contract;
/// callers must keep an `errdefer allocator.free(owned)` in scope).
pub fn clipOutputOwned(
    allocator: std.mem.Allocator,
    owned: []u8,
    head_bytes: usize,
    tail_bytes: usize,
) error{OutOfMemory}![]u8 {
    if (owned.len <= head_bytes +| tail_bytes) return owned;
    const clipped = try clipHeadTail(allocator, owned, head_bytes, tail_bytes);
    allocator.free(owned);
    return clipped;
}

/// Bounded O(24 KiB) streaming head+tail capture buffer for `bash` stdout+stderr.
pub const HeadTailCapture = struct {
    allocator: std.mem.Allocator,
    head: std.ArrayList(u8) = .empty,
    head_oom: bool = false,
    tail: [BASH_TAIL_BYTES]u8 = undefined,
    tail_bytes: usize = 0,
    total_bytes: usize = 0,

    pub fn deinit(self: *HeadTailCapture) void {
        self.head.deinit(self.allocator);
    }

    pub fn append(self: *HeadTailCapture, chunk: []const u8) void {
        for (chunk) |b| {
            if (!self.head_oom and self.head.items.len < BASH_HEAD_BYTES) {
                if (self.head.append(self.allocator, b)) {
                    self.total_bytes += 1;
                    continue;
                } else |_| {
                    self.head_oom = true;
                }
            }
            self.tail[self.tail_bytes % BASH_TAIL_BYTES] = b;
            self.tail_bytes += 1;
            self.total_bytes += 1;
        }
    }

    pub fn formatInto(self: *const HeadTailCapture, allocator: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
        if (self.tail_bytes <= BASH_TAIL_BYTES) {
            try out.appendSlice(allocator, self.head.items);
            if (self.tail_bytes != 0) try out.appendSlice(allocator, self.tail[0..self.tail_bytes]);
            return;
        }
        const head_clean = trimTrailingIncompleteUtf8(truncateUtf8(self.head.items, BASH_HEAD_BYTES));
        var tail_linear: [BASH_TAIL_BYTES]u8 = undefined;
        const start_idx = self.tail_bytes % BASH_TAIL_BYTES;
        const first_len = BASH_TAIL_BYTES - start_idx;
        @memcpy(tail_linear[0..first_len], self.tail[start_idx..]);
        @memcpy(tail_linear[first_len..], self.tail[0..start_idx]);
        const tail_clean = trimLeadingUtf8Continuation(&tail_linear);
        const omitted = self.total_bytes -| (head_clean.len + tail_clean.len);
        try out.appendSlice(allocator, head_clean);
        try out.print(allocator, "\n...[truncated {d} bytes]...\n", .{omitted});
        try out.appendSlice(allocator, tail_clean);
    }
};

// ── Workspace Confinement (Coding-Aware: Allows Non-Secret Dotfiles, Blocks Secrets & Escapes) ──

pub const Confined = union(enum) {
    ok: []u8,
    refused: []const u8,
};

const refuse_outside = "refused: path is outside workspace cwd";
const refuse_secret = "refused: path references a secret/credential file or directory";
const refuse_missing = "no such file or directory";
const refuse_symlink_write = "refused: cannot write through a symlink";
const refuse_not_a_file = "refused: path is a directory or invalid file name";

fn mapCodingConfined(c: workspace_fs.Confined) Confined {
    return switch (c) {
        .ok => |p| .{ .ok = p },
        .refused => |r| .{ .refused = switch (r) {
            .outside, .hidden => refuse_outside,
            .secret => refuse_secret,
            .missing, .missing_parent => refuse_missing,
            .symlink_write => refuse_symlink_write,
            .not_a_file => refuse_not_a_file,
        } },
    };
}

/// Resolves an existing file/directory path confined strictly inside `root` (a realpath).
/// Blocks `..`, outside escapes, symlinks resolving outside `root`, and `workspace_fs.isSecretName`
/// components while allowing non-secret repo dotfiles such as `.github/` and `.gitignore`.
pub fn confineCodingPath(allocator: std.mem.Allocator, io: std.Io, root: []const u8, user_path: []const u8) !Confined {
    return mapCodingConfined(try workspace_fs.confinePath(allocator, io, root, user_path, workspace_fs.coding_policy));
}

/// Resolves a write target confined strictly inside `root` (a realpath).
/// Rejects outside paths, `..`, secret names, directories, and BOTH existing and dangling symlinks.
/// Permits brand-new files (including inside new non-secret subdirectories under `root`).
pub fn confineCodingWriteTarget(allocator: std.mem.Allocator, io: std.Io, root: []const u8, user_path: []const u8) !Confined {
    return mapCodingConfined(try workspace_fs.confineWriteTarget(allocator, io, root, user_path, workspace_fs.coding_policy));
}

pub const openRegularFile = workspace_fs.openRegularFile;
pub const openRegularFileAt = workspace_fs.openRegularFileAt;

// ── Tool Allowlist, RO/RW Policy Gate & Compact OpenAI Schemas ──────────

pub const ToolAllowlist = struct {
    read_file: bool = true,
    edit_file: bool = true,
    bash: bool = true,
    grep: bool = true,
    board_post: bool = true,
    board_read: bool = true,

    pub fn parse(tools_opt: ?[]const u8, has_board: bool) ToolAllowlist {
        const raw = if (tools_opt) |s| std.mem.trim(u8, s, " \t\r\n") else "";
        if (raw.len == 0) {
            return .{
                .read_file = true,
                .edit_file = true,
                .bash = true,
                .grep = true,
                .board_post = has_board,
                .board_read = has_board,
            };
        }
        var out: ToolAllowlist = .{
            .read_file = false,
            .edit_file = false,
            .bash = false,
            .grep = false,
            .board_post = false,
            .board_read = false,
        };
        var it = std.mem.splitScalar(u8, raw, ',');
        while (it.next()) |tok| {
            const name = std.mem.trim(u8, tok, " \t\r\n");
            if (std.mem.eql(u8, name, "read_file") or std.mem.eql(u8, name, "read")) {
                out.read_file = true;
            } else if (std.mem.eql(u8, name, "edit_file") or std.mem.eql(u8, name, "edit")) {
                out.edit_file = true;
            } else if (std.mem.eql(u8, name, "bash")) {
                out.bash = true;
            } else if (std.mem.eql(u8, name, "grep") or std.mem.eql(u8, name, "search")) {
                out.grep = true;
            } else if (std.mem.eql(u8, name, "board_post")) {
                out.board_post = has_board;
            } else if (std.mem.eql(u8, name, "board_read")) {
                out.board_read = has_board;
            }
        }
        return out;
    }

    /// Server-side privilege gate: `.read_only` strictly strips `edit_file` and `bash`,
    /// leaving only `read_file`, `grep`, `board_post`, and `board_read`.
    pub fn enforceAccessMode(self: ToolAllowlist, access: AccessMode) ToolAllowlist {
        var gated = self;
        if (!access.allowsWriteTools()) {
            gated.edit_file = false;
            gated.bash = false;
        }
        return gated;
    }

    /// Parses an optional tool list and applies `enforceAccessMode(access)`.
    pub fn parseForAccess(tools_opt: ?[]const u8, has_board: bool, access: AccessMode) ToolAllowlist {
        return parse(tools_opt, has_board).enforceAccessMode(access);
    }

    pub fn isAllowed(self: ToolAllowlist, name: []const u8) bool {
        if (std.mem.eql(u8, name, "read_file")) return self.read_file;
        if (std.mem.eql(u8, name, "edit_file")) return self.edit_file;
        if (std.mem.eql(u8, name, "bash")) return self.bash;
        if (std.mem.eql(u8, name, "grep")) return self.grep;
        if (std.mem.eql(u8, name, "board_post")) return self.board_post;
        if (std.mem.eql(u8, name, "board_read")) return self.board_read;
        return false;
    }

    /// Defense-in-depth fail-closed runtime gate checked before dispatching any tool call.
    /// Under `.read_only`, ONLY `read_file`, `grep`, `board_post`, and `board_read` can ever pass.
    pub fn isPermitted(self: ToolAllowlist, access: AccessMode, name: []const u8) bool {
        if (!access.allowsWriteTools()) {
            const is_ro_tool = std.mem.eql(u8, name, "read_file") or
                std.mem.eql(u8, name, "grep") or
                std.mem.eql(u8, name, "board_post") or
                std.mem.eql(u8, name, "board_read");
            if (!is_ro_tool) return false;
        }
        return self.isAllowed(name);
    }

    pub fn anyEnabled(self: ToolAllowlist) bool {
        return self.read_file or self.edit_file or self.bash or self.grep or self.board_post or self.board_read;
    }
};

const schema_read_file =
    \\{"type":"function","function":{"name":"read_file","description":"Read a workspace file with 1-based line numbers (<=300 lines, <=24KB per call).","parameters":{"type":"object","required":["path"],"properties":{"path":{"type":"string","description":"Path relative to cwd."},"start_line":{"type":"integer","minimum":1,"description":"First 1-based line to show."},"end_line":{"type":"integer","minimum":1,"description":"Last 1-based line to show."}}}}}
;
const schema_edit_file =
    \\{"type":"function","function":{"name":"edit_file","description":"Edit an existing file by exact string replacement, or create a new file when old_string is empty.","parameters":{"type":"object","required":["path","old_string","new_string"],"properties":{"path":{"type":"string","description":"Path relative to cwd."},"old_string":{"type":"string","description":"Exact text to replace (empty to create a new file)."},"new_string":{"type":"string","description":"Replacement text (or full content for a new file)."},"replace_all":{"type":"boolean","description":"Replace every occurrence when true (default false requires unique match)."}}}}}
;
const schema_bash =
    \\{"type":"function","function":{"name":"bash","description":"Run a shell command via /bin/sh -c in cwd and return exit code and bounded output.","parameters":{"type":"object","required":["command"],"properties":{"command":{"type":"string","description":"Shell command to execute."},"timeout_ms":{"type":"integer","minimum":1000,"maximum":300000,"description":"Timeout in ms (default 60000)."}}}}}
;
const schema_grep =
    \\{"type":"function","function":{"name":"grep","description":"Read-only literal substring search confined to the workspace (no subprocess, no bash). Returns `<rel_path>:<line_no>: <trimmed_line>` for each match.","parameters":{"type":"object","required":["pattern"],"properties":{"pattern":{"type":"string","description":"Literal substring to search for (non-empty, <= 256 bytes)."},"path":{"type":"string","description":"Workspace-relative file or directory to search (default '.')."},"case_insensitive":{"type":"boolean","description":"Case-insensitive match (default false)."},"extension":{"type":"string","description":"Only search files with this extension, e.g. '.py' or 'ts'."},"max_matches":{"type":"integer","minimum":1,"maximum":200,"description":"Maximum matches to return (default 50)."}}}}}
;
const schema_board_post =
    \\{"type":"function","function":{"name":"board_post","description":"Post a message to the shared swarm board (use @name, @all, @only-actives (running workers only), or @only-idlers (idle workers only) to notify peers; set notify=false for silent summaries).","parameters":{"type":"object","required":["text"],"properties":{"text":{"type":"string","description":"Message text."},"delivery":{"type":"string","enum":["auto","steer","follow_up","none"],"description":"Notification mode for @mentions."},"notify":{"type":"boolean","description":"Set false to post silently without waking/steering peers."}}}}}
;
const schema_board_read =
    \\{"type":"function","function":{"name":"board_read","description":"Read recent messages from the shared swarm board with seq > since.","parameters":{"type":"object","properties":{"since":{"type":"integer","minimum":0,"description":"Return messages with seq > since (default 0)."},"limit":{"type":"integer","minimum":1,"maximum":100,"description":"Maximum messages to return (default 20)."}}}}}
;

pub fn appendToolsJson(allocator: std.mem.Allocator, out: *std.ArrayList(u8), allow: ToolAllowlist) !void {
    if (!allow.anyEnabled()) return;
    try out.appendSlice(allocator, ",\"tools\":[");
    var first = true;
    const entries = [_]struct { enabled: bool, schema: []const u8 }{
        .{ .enabled = allow.read_file, .schema = schema_read_file },
        .{ .enabled = allow.edit_file, .schema = schema_edit_file },
        .{ .enabled = allow.bash, .schema = schema_bash },
        .{ .enabled = allow.grep, .schema = schema_grep },
        .{ .enabled = allow.board_post, .schema = schema_board_post },
        .{ .enabled = allow.board_read, .schema = schema_board_read },
    };
    for (entries) |e| {
        if (!e.enabled) continue;
        if (!first) try out.append(allocator, ',');
        try out.appendSlice(allocator, e.schema);
        first = false;
    }
    try out.append(allocator, ']');
}

/// Builds the compact (~200-token) project-agnostic default system prompt, or applies caller overrides.
pub fn buildSystemPrompt(
    allocator: std.mem.Allocator,
    worker_name: []const u8,
    cwd: []const u8,
    allow: ToolAllowlist,
    system_prompt_override: ?[]const u8,
    append_system_prompt: ?[]const u8,
) ![]u8 {
    const has_override = system_prompt_override != null and system_prompt_override.?.len > 0;
    const has_append = append_system_prompt != null and append_system_prompt.?.len > 0;
    if (has_override) {
        if (has_append) {
            return std.fmt.allocPrint(allocator, "{s}\n\n{s}", .{ system_prompt_override.?, append_system_prompt.? });
        }
        return allocator.dupe(u8, system_prompt_override.?);
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.print(
        allocator,
        "You are @{s}, a focused coding agent operating in workspace `{s}`.\n",
        .{ worker_name, cwd },
    );
    if (allow.edit_file) {
        try out.appendSlice(
            allocator,
            "Be concise, inspect code before editing, keep changes minimal, and verify your work.\n",
        );
    } else {
        try out.appendSlice(
            allocator,
            "Be concise, inspect code carefully, and keep findings accurate and evidence-backed.\n",
        );
    }
    if (allow.read_file and allow.bash) {
        try out.appendSlice(
            allocator,
            "Reading files: prefer the `read_file` tool over bash readers (`cat`, `sed`, `head`, `tail`, `less`, `awk`) —\n" ++
                "it returns line-numbered, size-bounded output that will not truncate in the stream.\n",
        );
    }
    if (allow.grep and allow.bash) {
        try out.appendSlice(
            allocator,
            "Searching code: prefer the `grep` tool over bash `grep`/`rg` — it is read-only, workspace-confined, and spawns no subprocess.\n",
        );
    }
    if (allow.bash) {
        try out.print(
            allocator,
            "Bash already runs in the workspace (`{s}`): never prefix commands with `cd {s} &&`; use paths relative to cwd.\n",
            .{ cwd, cwd },
        );
    }
    if (allow.board_post) {
        try out.appendSlice(
            allocator,
            "Stay focused: pursue one concrete lead at a time, move to edits/answers early instead of long solo reading loops,\n" ++
                "and post concrete progress on the board promptly — avoid 20+ minute rabbit holes; escalate blockers to @coordinator.\n",
        );
    }
    try out.appendSlice(allocator, "Available tools:\n");
    if (allow.read_file) try out.appendSlice(allocator, "- `read_file`: read workspace files with line numbers <=300 lines, <=24 KiB; pass a path relative to cwd.\n");
    if (allow.edit_file) try out.appendSlice(allocator, "- `edit_file`: exact string replacement in existing files, or create new files with empty old_string.\n");
    if (allow.bash) try out.appendSlice(allocator, "- `bash`: run shell commands in cwd (searches, git, tests, builds).\n");
    if (allow.grep) try out.appendSlice(allocator, "- `grep`: read-only literal substring search over workspace files (`pattern` required; optional `path`, `case_insensitive`, `extension`, `max_matches`).\n");
    if (allow.board_post) try out.appendSlice(allocator, "- `board_post`: post updates to the shared board (`delivery`: auto/steer/follow_up/none; `notify: false` records silently; `@only-actives`/`@only-idlers` reach running/idle peers only).\n");
    if (allow.board_read) try out.appendSlice(allocator, "- `board_read`: read messages from the shared board since a sequence number.\n");
    if (allow.board_post or allow.board_read) {
        try out.appendSlice(
            allocator,
            "Team coordination (peer-first):\n" ++
                "- Call `board_read` at startup and post a crisp 1-line plan/claim within your first 3-5 turns so peers see your scope and interfaces.\n" ++
                "- Coordinate peer-to-peer directly: whenever your work touches a shared struct, API schema, or cross-module seam, `@mention` the owning `@peer` via `board_post` early to align contracts — do not wait for `@coordinator` to relay.\n" ++
                "- When notified of unread board traffic (`[board] N unread...`), call `board_read` on your next turn and answer any `@peer` question touching your area.\n" ++
                "- Share verified leads or cross-cutting risks as soon as you find them, escalate sequencing/conflict decisions to `@coordinator`, and set `notify: false` on final summaries that cite peers so you do not re-wake finished peers.\n",
        );
    }

    if (has_append) {
        try out.print(allocator, "\n{s}", .{append_system_prompt.?});
    }
    return out.toOwnedSlice(allocator);
}

pub fn buildChatRequestJson(
    allocator: std.mem.Allocator,
    model: []const u8,
    worker_id: []const u8,
    thinking: ?[]const u8,
    allow: ToolAllowlist,
    history: []const HistoryMsg,
    sampling: SamplingParams,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    try out.print(
        allocator,
        "{{\"model\":{f},\"stream\":true,\"stream_options\":{{\"include_usage\":true}},\"prompt_cache_key\":{f}",
        .{ json_text.Str{ .s = model }, json_text.Str{ .s = worker_id } },
    );
    if (thinking) |th| if (th.len > 0) {
        try out.print(allocator, ",\"reasoning_effort\":{f}", .{json_text.Str{ .s = th }});
    };
    try worker_types.appendSamplingJson(allocator, &out, sampling);
    try appendToolsJson(allocator, &out, allow);
    try out.appendSlice(allocator, ",\"messages\":[");
    for (history, 0..) |msg, idx| {
        if (idx > 0) try out.append(allocator, ',');
        switch (msg) {
            .system => |s| try out.print(allocator, "{{\"role\":\"system\",\"content\":{f}}}", .{json_text.Str{ .s = s }}),
            .user => |s| try out.print(allocator, "{{\"role\":\"user\",\"content\":{f}}}", .{json_text.Str{ .s = s }}),
            .assistant => |asst| {
                if (asst.tool_calls.len == 0) {
                    try out.print(allocator, "{{\"role\":\"assistant\",\"content\":{f}}}", .{
                        json_text.Str{ .s = asst.content orelse "" },
                    });
                } else {
                    try out.appendSlice(allocator, "{\"role\":\"assistant\",\"content\":");
                    if (asst.content) |c| {
                        try out.print(allocator, "{f}", .{json_text.Str{ .s = c }});
                    } else {
                        try out.appendSlice(allocator, "null");
                    }
                    try out.appendSlice(allocator, ",\"tool_calls\":[");
                    for (asst.tool_calls, 0..) |tc, ti| {
                        if (ti > 0) try out.append(allocator, ',');
                        try out.print(
                            allocator,
                            "{{\"id\":{f},\"type\":\"function\",\"function\":{{\"name\":{f},\"arguments\":{f}}}}}",
                            .{
                                json_text.Str{ .s = tc.id },
                                json_text.Str{ .s = tc.name },
                                json_text.Str{ .s = tc.arguments },
                            },
                        );
                    }
                    try out.appendSlice(allocator, "]}");
                }
            },
            .tool => |t| {
                try out.print(allocator, "{{\"role\":\"tool\",\"tool_call_id\":{f},\"content\":{f}}}", .{
                    json_text.Str{ .s = t.tool_call_id },
                    json_text.Str{ .s = t.content },
                });
            },
        }
    }
    try out.appendSlice(allocator, "]}");
    return out.toOwnedSlice(allocator);
}

// ── Argument Helpers ────────────────────────────────────────────────────

pub fn getOptString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

pub fn parseBoardDeliveryOptions(args: std.json.ObjectMap) error{ InvalidDeliveryMode, InvalidNotifyFlag }!DeliveryMode {
    var mode: DeliveryMode = .auto;
    if (args.get("delivery")) |dv| {
        switch (dv) {
            .null => {},
            .string => |s| {
                mode = DeliveryMode.parse(s) orelse return error.InvalidDeliveryMode;
            },
            else => return error.InvalidDeliveryMode,
        }
    }
    if (args.get("notify")) |nv| {
        switch (nv) {
            .null => {},
            .bool => |b| {
                if (!b) mode = .none;
            },
            else => return error.InvalidNotifyFlag,
        }
    }
    return mode;
}

// ── File Tools: read_file, grep, edit_file ──────────────────────────────

pub fn execReadFile(allocator: std.mem.Allocator, io: std.Io, cwd: []const u8, args: std.json.ObjectMap) !ToolExecResult {
    const path = getOptString(args, "path") orelse {
        return .{ .output = try allocator.dupe(u8, "error: 'path' must be a string"), .is_error = true };
    };
    var start_line: usize = 1;
    if (args.get("start_line")) |sv| {
        switch (sv) {
            .null => {},
            .integer => |iv| {
                if (iv < 1) return .{ .output = try allocator.dupe(u8, "error: 'start_line' must be >= 1"), .is_error = true };
                start_line = std.math.cast(usize, iv) orelse return .{ .output = try allocator.dupe(u8, "error: 'start_line' out of range"), .is_error = true };
            },
            else => return .{ .output = try allocator.dupe(u8, "error: 'start_line' must be an integer"), .is_error = true },
        }
    }
    var end_line_opt: ?usize = null;
    if (args.get("end_line")) |ev| {
        switch (ev) {
            .null => {},
            .integer => |iv| {
                if (iv < 1) return .{ .output = try allocator.dupe(u8, "error: 'end_line' must be >= 1"), .is_error = true };
                end_line_opt = std.math.cast(usize, iv) orelse return .{ .output = try allocator.dupe(u8, "error: 'end_line' out of range"), .is_error = true };
            },
            else => return .{ .output = try allocator.dupe(u8, "error: 'end_line' must be an integer"), .is_error = true },
        }
    }
    if (end_line_opt) |el| if (el < start_line) {
        return .{ .output = try allocator.dupe(u8, "error: 'end_line' must be >= 'start_line'"), .is_error = true };
    };

    const abs_path = switch (try confineCodingPath(allocator, io, cwd, path)) {
        .ok => |p| p,
        .refused => |msg| return .{ .output = try std.fmt.allocPrint(allocator, "error: {s}", .{msg}), .is_error = true },
    };
    defer allocator.free(abs_path);

    // Reject directories, FIFOs, and other non-regular files without ever blocking on open(2).
    const data = workspace_fs.readRegularFileAlloc(allocator, io, abs_path, MAX_FILE_LOAD_BYTES) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.IsDir, error.NotRegularFile => return .{ .output = try allocator.dupe(u8, "error: path is not a regular file"), .is_error = true },
        else => return .{ .output = try std.fmt.allocPrint(allocator, "error: cannot read file: {s}", .{@errorName(err)}), .is_error = true },
    };
    defer allocator.free(data);

    // Reserve footer headroom so normal line-bounded reads never trigger mid-buffer clipping,
    // while `clipOutputOwned` still enforces the uniform 24 KiB head+tail ceiling.
    const formatted = try workspace_fs.formatLineWindow(
        allocator,
        data,
        start_line,
        end_line_opt,
        MAX_READ_LINES,
        MAX_READ_OUTPUT_BYTES -| 128,
    );
    errdefer allocator.free(formatted);
    const bounded = try clipOutputOwned(allocator, formatted, CLIP_HEAD_BYTES, CLIP_TAIL_BYTES);
    return .{ .output = bounded, .is_error = false };
}

pub fn execGrep(allocator: std.mem.Allocator, io: std.Io, cwd: []const u8, args: std.json.ObjectMap) !ToolExecResult {
    const pattern = getOptString(args, "pattern") orelse {
        return .{ .output = try allocator.dupe(u8, "error: 'pattern' must be a string"), .is_error = true };
    };
    if (pattern.len == 0) {
        return .{ .output = try allocator.dupe(u8, "error: 'pattern' must be non-empty"), .is_error = true };
    }
    if (pattern.len > GREP_MAX_PATTERN_BYTES) {
        return .{
            .output = try std.fmt.allocPrint(allocator, "error: 'pattern' must be <= {d} bytes", .{GREP_MAX_PATTERN_BYTES}),
            .is_error = true,
        };
    }

    const path = if (args.get("path")) |pv| switch (pv) {
        .null => ".",
        .string => |s| s,
        else => return .{ .output = try allocator.dupe(u8, "error: 'path' must be a string"), .is_error = true },
    } else ".";
    var case_insensitive = false;
    if (args.get("case_insensitive")) |cv| {
        switch (cv) {
            .null => {},
            .bool => |b| case_insensitive = b,
            else => return .{ .output = try allocator.dupe(u8, "error: 'case_insensitive' must be a boolean"), .is_error = true },
        }
    }
    const extension = if (args.get("extension")) |ev| switch (ev) {
        .null => "",
        .string => |s| s,
        else => return .{ .output = try allocator.dupe(u8, "error: 'extension' must be a string"), .is_error = true },
    } else "";
    var max_matches: usize = GREP_DEFAULT_MATCHES;
    if (args.get("max_matches")) |mv| {
        switch (mv) {
            .null => {},
            .integer => |iv| {
                const clamped = std.math.clamp(iv, 1, @as(i64, GREP_MAX_MATCHES));
                max_matches = std.math.cast(usize, clamped) orelse GREP_DEFAULT_MATCHES;
            },
            else => return .{ .output = try allocator.dupe(u8, "error: 'max_matches' must be an integer"), .is_error = true },
        }
    }

    const real = switch (try confineCodingPath(allocator, io, cwd, path)) {
        .ok => |p| p,
        .refused => |msg| return .{ .output = try std.fmt.allocPrint(allocator, "error: {s}", .{msg}), .is_error = true },
    };
    defer allocator.free(real);

    const rel_prefix = workspace_fs.withinRoot(cwd, real) orelse "";
    const search_opts: workspace_fs.SearchOptions = .{
        .policy = workspace_fs.coding_policy,
        .skip_dirs = &grep_skip_dirs,
        .extension = extension,
        .max_matches = max_matches,
        .max_files = GREP_MAX_FILES,
        .max_file_bytes = GREP_MAX_FILE_BYTES,
        .max_depth = GREP_MAX_DEPTH,
        .max_output_bytes = GREP_MAX_OUTPUT_BYTES -| 32,
        .max_line_bytes = GREP_MAX_LINE_BYTES,
        .binary_sniff_bytes = 1024,
        .trim_matched_line = true,
    };
    const LiteralMatcher = struct {
        pat: []const u8,
        icase: bool,

        pub fn matches(self: @This(), line: []const u8) !bool {
            return if (self.icase)
                std.ascii.findIgnoreCase(line, self.pat) != null
            else
                std.mem.indexOf(u8, line, self.pat) != null;
        }
    };
    const matcher: LiteralMatcher = .{ .pat = pattern, .icase = case_insensitive };

    // Single-file search: regular files scan directly, FIFOs/devices fail immediately, dirs walk.
    const as_file: ?std.Io.File = workspace_fs.openRegularFile(io, real) catch |err| switch (err) {
        error.IsDir => null,
        error.NotRegularFile => return .{ .output = try allocator.dupe(u8, "error: path is not a regular file"), .is_error = true },
        else => return .{
            .output = try std.fmt.allocPrint(allocator, "error: cannot open {s}: {s}", .{ path, @errorName(err) }),
            .is_error = true,
        },
    };
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    var matches: usize = 0;
    var truncated = false;

    if (as_file) |f| {
        defer f.close(io);
        if (workspace_fs.extensionMatches(extension, real)) {
            var rbuf: [8192]u8 = undefined;
            var fr = f.reader(io, &rbuf);
            const data = fr.interface.allocRemaining(allocator, .limited(GREP_MAX_FILE_BYTES)) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.StreamTooLong => {
                    const shown_path = if (rel_prefix.len > 0) rel_prefix else path;
                    return .{
                        .output = try std.fmt.allocPrint(allocator, "skipped {s}: file exceeds {d} byte grep limit", .{ shown_path, GREP_MAX_FILE_BYTES }),
                        .is_error = false,
                    };
                },
                else => return .{
                    .output = try std.fmt.allocPrint(allocator, "error: cannot read {s}: {s}", .{ path, @errorName(err) }),
                    .is_error = true,
                },
            };
            defer allocator.free(data);
            if (!workspace_fs.looksBinary(data, 1024)) {
                const shown_path = if (rel_prefix.len > 0) rel_prefix else path;
                truncated = try workspace_fs.scanLines(allocator, &out, shown_path, data, search_opts, matcher, &matches);
            }
        }
    } else {
        const res = workspace_fs.searchDir(allocator, io, real, rel_prefix, search_opts, matcher) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.NotDir => return .{ .output = try allocator.dupe(u8, "error: path is not a regular file"), .is_error = true },
            else => return .{
                .output = try std.fmt.allocPrint(allocator, "error: cannot open folder {s}: {s}", .{ path, @errorName(err) }),
                .is_error = true,
            },
        };
        defer allocator.free(res.output);
        try out.appendSlice(allocator, res.output);
        matches = res.matches;
        truncated = res.truncated;
    }

    if (matches == 0) {
        return .{
            .output = try std.fmt.allocPrint(allocator, "no matches for \"{s}\" in {s}", .{ pattern, path }),
            .is_error = false,
        };
    }
    if (truncated) {
        try out.appendSlice(allocator, "(truncated)\n");
    }
    const owned = try out.toOwnedSlice(allocator);
    errdefer allocator.free(owned);
    const bounded = try clipOutputOwned(allocator, owned, CLIP_HEAD_BYTES, CLIP_TAIL_BYTES);
    return .{ .output = bounded, .is_error = false };
}

pub fn execEditFile(allocator: std.mem.Allocator, io: std.Io, cwd: []const u8, args: std.json.ObjectMap) !ToolExecResult {
    const path = getOptString(args, "path") orelse {
        return .{ .output = try allocator.dupe(u8, "error: 'path' must be a string"), .is_error = true };
    };
    const old_string = getOptString(args, "old_string") orelse {
        return .{ .output = try allocator.dupe(u8, "error: 'old_string' must be a string"), .is_error = true };
    };
    const new_string = getOptString(args, "new_string") orelse {
        return .{ .output = try allocator.dupe(u8, "error: 'new_string' must be a string"), .is_error = true };
    };
    var replace_all = false;
    if (args.get("replace_all")) |rv| {
        switch (rv) {
            .null => {},
            .bool => |b| replace_all = b,
            else => return .{ .output = try allocator.dupe(u8, "error: 'replace_all' must be a boolean"), .is_error = true },
        }
    }

    const abs_path = switch (try confineCodingWriteTarget(allocator, io, cwd, path)) {
        .ok => |p| p,
        .refused => |msg| return .{ .output = try std.fmt.allocPrint(allocator, "error: {s}", .{msg}), .is_error = true },
    };
    defer allocator.free(abs_path);

    const open_res = workspace_fs.openRegularFile(io, abs_path);
    if (old_string.len == 0) {
        if (open_res) |f| {
            f.close(io);
            return .{
                .output = try allocator.dupe(u8, "error: file already exists; pass a non-empty old_string to edit an existing file"),
                .is_error = true,
            };
        } else |err| switch (err) {
            error.FileNotFound => {},
            error.IsDir, error.NotRegularFile => return .{
                .output = try allocator.dupe(u8, "error: target exists but is not a regular file"),
                .is_error = true,
            },
            else => return .{
                .output = try std.fmt.allocPrint(allocator, "error: cannot inspect target file: {s}", .{@errorName(err)}),
                .is_error = true,
            },
        }
        workspace_fs.writeFileAtomic(io, abs_path, new_string, .{ .create_parents = true, .preserve_permissions = true }) catch |err| {
            return .{
                .output = try std.fmt.allocPrint(allocator, "error: failed to create file: {s}", .{@errorName(err)}),
                .is_error = true,
            };
        };
        return .{
            .output = try std.fmt.allocPrint(allocator, "Created {s} ({d} bytes)", .{ path, new_string.len }),
            .is_error = false,
        };
    }

    var f = open_res catch |err| switch (err) {
        error.FileNotFound => return .{
            .output = try allocator.dupe(u8, "error: file does not exist (pass empty old_string to create a new file)"),
            .is_error = true,
        },
        error.IsDir, error.NotRegularFile => return .{
            .output = try allocator.dupe(u8, "error: path is not a regular file"),
            .is_error = true,
        },
        else => return .{
            .output = try std.fmt.allocPrint(allocator, "error: cannot open file: {s}", .{@errorName(err)}),
            .is_error = true,
        },
    };
    defer f.close(io);

    var rbuf: [8192]u8 = undefined;
    var r = f.reader(io, &rbuf);
    const existing = r.interface.allocRemaining(allocator, .limited(MAX_FILE_LOAD_BYTES)) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return .{
            .output = try std.fmt.allocPrint(allocator, "error: cannot read file: {s}", .{@errorName(err)}),
            .is_error = true,
        };
    };
    defer allocator.free(existing);

    const edit = switch (try workspace_fs.applyTextEdit(allocator, existing, old_string, new_string, replace_all)) {
        .not_found => return .{
            .output = try std.fmt.allocPrint(allocator, "error: old_string not found in {s}", .{path}),
            .is_error = true,
        },
        .ambiguous => |count| return .{
            .output = try std.fmt.allocPrint(
                allocator,
                "error: old_string matched {d} times in {s}; add more surrounding context or set replace_all=true",
                .{ count, path },
            ),
            .is_error = true,
        },
        .ok => |ok| ok,
    };
    defer allocator.free(edit.bytes);

    workspace_fs.writeFileAtomic(io, abs_path, edit.bytes, .{ .create_parents = true, .preserve_permissions = true }) catch |err| {
        return .{
            .output = try std.fmt.allocPrint(allocator, "error: failed to write file: {s}", .{@errorName(err)}),
            .is_error = true,
        };
    };
    return .{
        .output = try std.fmt.allocPrint(
            allocator,
            "Edited {s}: replaced {d} occurrence(s) ({d} -> {d} bytes)",
            .{ path, edit.replaced, existing.len, edit.bytes.len },
        ),
        .is_error = false,
    };
}

// ── Subprocess `bash` Tool ──────────────────────────────────────────────

pub fn decodeWaitStatus(status: c_int) i32 {
    const ustatus: u32 = @bitCast(status);
    if (std.c.W.IFEXITED(ustatus)) {
        return @intCast(std.c.W.EXITSTATUS(ustatus));
    }
    if (std.c.W.IFSIGNALED(ustatus)) {
        return -@as(i32, @intCast(@backingInt(std.c.W.TERMSIG(ustatus))));
    }
    return -1;
}

pub fn buildBashEnvironMap(
    allocator: std.mem.Allocator,
    worker_name: []const u8,
    sushi_url: []const u8,
    api_key_opt: ?[]const u8,
) !std.process.Environ.Map {
    var env_map = std.process.Environ.Map.init(allocator);
    errdefer env_map.deinit();

    var ep = std.c.environ;
    while (ep[0]) |entry_ptr| : (ep += 1) {
        const entry = std.mem.span(entry_ptr);
        if (std.mem.indexOfScalar(u8, entry, '=')) |eq| {
            if (eq > 0) try env_map.put(entry[0..eq], entry[eq + 1 ..]);
        }
    }
    try env_map.put("SUSHI_AGENT_NAME", worker_name);
    try env_map.put("SUSHI_URL", sushi_url);
    if (api_key_opt) |k| {
        if (k.len > 0) {
            try env_map.put("SUSHI_API_KEY", k);
        } else {
            _ = env_map.swapRemove("SUSHI_API_KEY");
        }
    } else {
        _ = env_map.swapRemove("SUSHI_API_KEY");
    }
    return env_map;
}

/// Runtime hooks supplied by the owning worker to `execBash` for process-group signaling and aborts.
pub const BashExecCtx = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: []const u8,
    worker_name: []const u8,
    sushi_url: []const u8,
    api_key: ?[]const u8,
    abort_pipe: [2]posix.fd_t,
    proc_mu: *std.Io.Mutex,
    active_bash_pgid: *posix.pid_t,
    abort_ctx: *anyopaque,
    isAbortedFn: *const fn (*anyopaque) bool,

    fn isAborted(self: *const BashExecCtx) bool {
        return self.isAbortedFn(self.abort_ctx);
    }

    fn drainAbortPipe(self: *const BashExecCtx) void {
        var drain: [64]u8 = undefined;
        while (std.c.read(self.abort_pipe[0], &drain, drain.len) > 0) {}
    }

    fn waitPidGraceNoReap(self: *const BashExecCtx, pid: posix.pid_t, grace_ms: i64) void {
        if (comptime builtin.os.tag.isDarwin()) {
            const kq = std.c.kqueue();
            if (kq >= 0) {
                defer _ = std.c.close(kq);
                _ = std.c.fcntl(kq, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
                var change = [_]std.c.Kevent{.{
                    .ident = @intCast(pid),
                    .filter = std.c.EVFILT.PROC,
                    .flags = std.c.EV.ADD | std.c.EV.ONESHOT,
                    .fflags = std.c.NOTE.EXIT,
                    .data = 0,
                    .udata = 0,
                }};
                const ts: std.c.timespec = .{
                    .sec = @divTrunc(grace_ms, 1000),
                    .nsec = @rem(grace_ms, 1000) * std.time.ns_per_ms,
                };
                var out_ev: [1]std.c.Kevent = undefined;
                _ = std.c.kevent(kq, &change, 1, &out_ev, 1, &ts);
                return;
            }
        }
        std.Io.sleep(self.io, .fromMilliseconds(grace_ms), .awake) catch {};
    }

    /// Attempts a non-blocking reap under `proc_mu`, clearing `active_bash_pgid = 0` atomically
    /// BEFORE unlocking so concurrent `signalActiveBash` can never signal a recycled PID.
    fn tryReapBashChild(self: *const BashExecCtx, pid: posix.pid_t, wait_status: *c_int) bool {
        self.proc_mu.lockUncancelable(self.io);
        defer self.proc_mu.unlock(self.io);
        const wr = std.c.waitpid(pid, wait_status, std.c.W.NOHANG);
        if (wr == pid or (wr < 0 and posix.errno(wr) != .INTR)) {
            if (self.active_bash_pgid.* == pid) self.active_bash_pgid.* = 0;
            return true;
        }
        return false;
    }
};

pub fn execBash(ctx: *const BashExecCtx, args: std.json.ObjectMap) !ToolExecResult {
    const a = ctx.allocator;
    const command = getOptString(args, "command") orelse {
        return .{ .output = try a.dupe(u8, "error: 'command' must be a string"), .is_error = true };
    };
    if (command.len == 0) {
        return .{ .output = try a.dupe(u8, "error: 'command' must be non-empty"), .is_error = true };
    }
    var timeout_ms: u64 = BASH_DEFAULT_TIMEOUT_MS;
    if (args.get("timeout_ms")) |tv| {
        switch (tv) {
            .null => {},
            .integer => |iv| {
                if (iv <= 0) {
                    timeout_ms = BASH_MIN_TIMEOUT_MS;
                } else {
                    const raw = std.math.cast(u64, iv) orelse BASH_MAX_TIMEOUT_MS;
                    timeout_ms = @max(BASH_MIN_TIMEOUT_MS, @min(raw, BASH_MAX_TIMEOUT_MS));
                }
            },
            else => return .{ .output = try a.dupe(u8, "error: 'timeout_ms' must be an integer"), .is_error = true },
        }
    }

    if (ctx.isAborted()) {
        return .{ .output = try a.dupe(u8, "error: aborted"), .is_error = true };
    }

    var env_map = try buildBashEnvironMap(a, ctx.worker_name, ctx.sushi_url, ctx.api_key);
    defer env_map.deinit();

    const argv = [_][]const u8{ "/bin/sh", "-c", command };
    var child = std.process.spawn(ctx.io, .{
        .argv = &argv,
        .cwd = .{ .path = ctx.cwd },
        .environ_map = &env_map,
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
        .pgid = 0,
    }) catch |err| {
        return .{
            .output = try std.fmt.allocPrint(a, "error: failed to spawn /bin/sh: {s}", .{@errorName(err)}),
            .is_error = true,
        };
    };

    const pid = child.id orelse {
        child.kill(ctx.io);
        return .{ .output = try a.dupe(u8, "error: missing child pid"), .is_error = true };
    };
    const out_f = child.stdout orelse {
        child.kill(ctx.io);
        return .{ .output = try a.dupe(u8, "error: missing child stdout"), .is_error = true };
    };
    const err_f = child.stderr orelse {
        out_f.close(ctx.io);
        child.kill(ctx.io);
        return .{ .output = try a.dupe(u8, "error: missing child stderr"), .is_error = true };
    };
    child.stdout = null;
    child.stderr = null;

    // Register child process group so `softAbort` / `terminateAndJoin` can kill `-pgid` immediately.
    ctx.proc_mu.lockUncancelable(ctx.io);
    ctx.active_bash_pgid.* = pid;
    ctx.proc_mu.unlock(ctx.io);

    var reaped = false;
    defer {
        var st: c_int = 0;
        while (!reaped) {
            ctx.proc_mu.lockUncancelable(ctx.io);
            if (ctx.active_bash_pgid.* == pid) {
                _ = std.c.kill(-pid, .KILL);
                _ = std.c.kill(pid, .KILL);
            }
            const wr = std.c.waitpid(pid, &st, std.c.W.NOHANG);
            if (wr == pid or (wr < 0 and posix.errno(wr) != .INTR)) {
                if (ctx.active_bash_pgid.* == pid) ctx.active_bash_pgid.* = 0;
                reaped = true;
                ctx.proc_mu.unlock(ctx.io);
                break;
            }
            ctx.proc_mu.unlock(ctx.io);
            std.Io.sleep(ctx.io, .fromMilliseconds(5), .awake) catch {};
        }
    }

    // Make stdout/stderr pipes non-blocking so `poll()` never deadlocks on partial writes.
    for ([_]posix.fd_t{ out_f.handle, err_f.handle }) |fd| {
        const cur_fl = std.c.fcntl(fd, std.c.F.GETFL, @as(c_int, 0));
        if (cur_fl >= 0) {
            const nonblock: c_int = @bitCast(posix.O{ .NONBLOCK = true });
            _ = std.c.fcntl(fd, std.c.F.SETFL, cur_fl | nonblock);
        }
    }

    var out_open = true;
    var err_open = true;
    defer {
        if (out_open) out_f.close(ctx.io);
        if (err_open) err_f.close(ctx.io);
    }

    var capture: HeadTailCapture = .{ .allocator = a };
    defer capture.deinit();

    const deadline_ns = std.Io.Timestamp.now(ctx.io, .awake).toNanoseconds() +
        @as(i96, @intCast(timeout_ms)) * std.time.ns_per_ms;
    var timed_out = false;
    var aborted_run = false;
    var rbuf: [4096]u8 = undefined;

    while (out_open or err_open) {
        if (ctx.isAborted()) {
            aborted_run = true;
            break;
        }
        const now_ns = std.Io.Timestamp.now(ctx.io, .awake).toNanoseconds();
        if (now_ns >= deadline_ns) {
            timed_out = true;
            break;
        }
        const rem_ns = deadline_ns - now_ns;
        const rem_ms_i64: i64 = @intCast(@max(@as(i96, 1), @divTrunc(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms)));
        const poll_ms: c_int = @intCast(@min(rem_ms_i64, std.math.maxInt(c_int)));

        var fds: [3]posix.pollfd = undefined;
        var nfds: usize = 0;
        var out_slot: ?usize = null;
        var err_slot: ?usize = null;
        if (out_open) {
            out_slot = nfds;
            fds[nfds] = .{ .fd = out_f.handle, .events = posix.POLL.IN, .revents = 0 };
            nfds += 1;
        }
        if (err_open) {
            err_slot = nfds;
            fds[nfds] = .{ .fd = err_f.handle, .events = posix.POLL.IN, .revents = 0 };
            nfds += 1;
        }
        const wake_slot = nfds;
        fds[nfds] = .{ .fd = ctx.abort_pipe[0], .events = posix.POLL.IN, .revents = 0 };
        nfds += 1;

        const rc = std.c.poll(&fds, @intCast(nfds), poll_ms);
        if (rc < 0) {
            if (posix.errno(rc) == .INTR) continue;
            break;
        }
        if ((fds[wake_slot].revents & posix.POLL.IN) != 0) {
            ctx.drainAbortPipe();
            if (ctx.isAborted()) {
                aborted_run = true;
                break;
            }
        }
        const max_drain_per_poll: usize = 64 * 1024;
        if (out_slot) |si| {
            if (fds[si].revents != 0) {
                var drained: usize = 0;
                while (drained < max_drain_per_poll) {
                    if (ctx.isAborted()) {
                        aborted_run = true;
                        break;
                    }
                    if (std.Io.Timestamp.now(ctx.io, .awake).toNanoseconds() >= deadline_ns) {
                        timed_out = true;
                        break;
                    }
                    const n = std.c.read(out_f.handle, &rbuf, rbuf.len);
                    if (n > 0) {
                        const nu: usize = @intCast(n);
                        capture.append(rbuf[0..nu]);
                        drained += nu;
                    } else if (n == 0) {
                        out_f.close(ctx.io);
                        out_open = false;
                        break;
                    } else {
                        const e = posix.errno(n);
                        if (e == .INTR) continue;
                        if (e == .AGAIN) break;
                        out_f.close(ctx.io);
                        out_open = false;
                        break;
                    }
                }
            }
        }
        if (timed_out or aborted_run) break;
        if (err_slot) |si| {
            if (fds[si].revents != 0) {
                var drained: usize = 0;
                while (drained < max_drain_per_poll) {
                    if (ctx.isAborted()) {
                        aborted_run = true;
                        break;
                    }
                    if (std.Io.Timestamp.now(ctx.io, .awake).toNanoseconds() >= deadline_ns) {
                        timed_out = true;
                        break;
                    }
                    const n = std.c.read(err_f.handle, &rbuf, rbuf.len);
                    if (n > 0) {
                        const nu: usize = @intCast(n);
                        capture.append(rbuf[0..nu]);
                        drained += nu;
                    } else if (n == 0) {
                        err_f.close(ctx.io);
                        err_open = false;
                        break;
                    } else {
                        const e = posix.errno(n);
                        if (e == .INTR) continue;
                        if (e == .AGAIN) break;
                        err_f.close(ctx.io);
                        err_open = false;
                        break;
                    }
                }
            }
        }
        if (timed_out or aborted_run) break;
    }

    // If child closed stdout/stderr early (e.g. `exec >/dev/null 2>&1; sleep 30`), wait with
    // bounded deadline & abort_pipe wakeup instead of blocking unboundedly in `waitpid(..., 0)`.
    var wait_status: c_int = 0;
    while (!reaped and !timed_out and !aborted_run) {
        if (ctx.isAborted()) {
            aborted_run = true;
            break;
        }
        if (ctx.tryReapBashChild(pid, &wait_status)) {
            reaped = true;
            break;
        }
        const now_ns = std.Io.Timestamp.now(ctx.io, .awake).toNanoseconds();
        if (now_ns >= deadline_ns) {
            timed_out = true;
            break;
        }
        const rem_ns = deadline_ns - now_ns;
        const rem_ms_i64: i64 = @intCast(@max(@as(i96, 1), @divTrunc(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms)));
        const step_ms: c_int = @intCast(@min(rem_ms_i64, @as(i64, 25)));
        var pfd = [_]posix.pollfd{.{ .fd = ctx.abort_pipe[0], .events = posix.POLL.IN, .revents = 0 }};
        const prc = std.c.poll(&pfd, 1, step_ms);
        if (prc > 0 and (pfd[0].revents & posix.POLL.IN) != 0) {
            ctx.drainAbortPipe();
            if (ctx.isAborted()) {
                aborted_run = true;
                break;
            }
        }
    }

    // On timeout or abort, terminate the entire process group while `pid` is STILL un-reaped
    // (SIGTERM -> no-reap grace -> SIGKILL(-pid) -> reap under `proc_mu`), eliminating any PID-reuse race.
    if ((timed_out or aborted_run) and !reaped) {
        ctx.proc_mu.lockUncancelable(ctx.io);
        if (ctx.active_bash_pgid.* == pid) {
            _ = std.c.kill(-pid, .TERM);
            _ = std.c.kill(pid, .TERM);
        }
        ctx.proc_mu.unlock(ctx.io);

        ctx.waitPidGraceNoReap(pid, 150);

        ctx.proc_mu.lockUncancelable(ctx.io);
        if (ctx.active_bash_pgid.* == pid) {
            _ = std.c.kill(-pid, .KILL);
            _ = std.c.kill(pid, .KILL);
        }
        ctx.proc_mu.unlock(ctx.io);
    }

    while (!reaped) {
        if (ctx.tryReapBashChild(pid, &wait_status)) {
            reaped = true;
            break;
        }
        std.Io.sleep(ctx.io, .fromMilliseconds(5), .awake) catch {};
    }

    // Drain a bounded tail of buffered bytes from pipes before closing (guards against surviving grandchildren).
    const max_final_drain: usize = 64 * 1024;
    if (out_open) {
        var drained: usize = 0;
        while (drained < max_final_drain) {
            const n = std.c.read(out_f.handle, &rbuf, rbuf.len);
            if (n > 0) {
                const nu: usize = @intCast(n);
                capture.append(rbuf[0..nu]);
                drained += nu;
            } else break;
        }
    }
    if (err_open) {
        var drained: usize = 0;
        while (drained < max_final_drain) {
            const n = std.c.read(err_f.handle, &rbuf, rbuf.len);
            if (n > 0) {
                const nu: usize = @intCast(n);
                capture.append(rbuf[0..nu]);
                drained += nu;
            } else break;
        }
    }

    const exit_code = decodeWaitStatus(wait_status);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.print(a, "exit_code: {d}\n", .{exit_code});
    try capture.formatInto(a, &out);
    if (timed_out) {
        try out.print(a, "\n[command timed out after {d}ms]", .{timeout_ms});
    } else if (aborted_run) {
        try out.appendSlice(a, "\n[command aborted]");
    }
    return .{
        .output = try out.toOwnedSlice(a),
        .is_error = (exit_code != 0) or timed_out or aborted_run,
    };
}

// ── Unit Tests ──────────────────────────────────────────────────────────

test "worker_tools: RO/RW AccessMode gate strictly strips edit_file and bash from allowlist, schemas, and dispatch" {
    const a = std.testing.allocator;

    // Even when a caller explicitly passes all tools, `.read_only` strips `edit_file` and `bash`.
    const ro = ToolAllowlist.parseForAccess("read_file,edit_file,bash,grep,board_post,board_read", true, .read_only);
    try std.testing.expect(ro.read_file);
    try std.testing.expect(ro.grep);
    try std.testing.expect(ro.board_post);
    try std.testing.expect(ro.board_read);
    try std.testing.expect(!ro.edit_file);
    try std.testing.expect(!ro.bash);
    try std.testing.expect(ro.isPermitted(.read_only, "read_file"));
    try std.testing.expect(ro.isPermitted(.read_only, "grep"));
    try std.testing.expect(!ro.isPermitted(.read_only, "edit_file"));
    try std.testing.expect(!ro.isPermitted(.read_only, "bash"));

    // Defense-in-depth: even a manually mutated allowlist cannot bypass `.read_only` in `isPermitted`.
    const forced_all: ToolAllowlist = .{};
    try std.testing.expect(!forced_all.isPermitted(.read_only, "edit_file"));
    try std.testing.expect(!forced_all.isPermitted(.read_only, "bash"));
    try std.testing.expect(forced_all.isPermitted(.full_access, "edit_file"));
    try std.testing.expect(forced_all.isPermitted(.full_access, "bash"));

    // Emitted OpenAI tools JSON omits `edit_file` and `bash` under `.read_only`.
    var schema_buf: std.ArrayList(u8) = .empty;
    defer schema_buf.deinit(a);
    try appendToolsJson(a, &schema_buf, ro);
    try std.testing.expect(std.mem.indexOf(u8, schema_buf.items, "\"name\":\"read_file\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, schema_buf.items, "\"name\":\"grep\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, schema_buf.items, "\"name\":\"edit_file\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, schema_buf.items, "\"name\":\"bash\"") == null);
}

test "worker_tools: HeadTailCapture preserves bytes in tail ring and accurate omitted count under head OOM" {
    const a = std.testing.allocator;
    var tail: [BASH_TAIL_BYTES]u8 = undefined;
    for (&tail, 0..) |*b, i| b.* = 'A' + @as(u8, @intCast(i % 26));

    for (0..2) |fail_index| {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_index, .resize_fail_index = 0 });
        var capture: HeadTailCapture = .{ .allocator = fa.allocator() };
        defer capture.deinit();
        // Force the second allocation at the third byte, independent of ArrayList growth.
        if (fail_index == 1) try capture.head.ensureTotalCapacityPrecise(capture.allocator, 2);
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);

        capture.append("abcd");
        try std.testing.expect(fa.has_induced_failure);
        try capture.formatInto(a, &out);
        try std.testing.expectEqualStrings("abcd", out.items);

        out.clearRetainingCapacity();
        fa.fail_index = std.math.maxInt(usize);
        capture.append(&tail);
        try capture.formatInto(a, &out);
        const prefix: []const u8 = if (fail_index == 0) "\n...[truncated 4 bytes]...\n" else "ab\n...[truncated 2 bytes]...\n";
        try std.testing.expectEqual(prefix.len + tail.len, out.items.len);
        try std.testing.expectEqualStrings(prefix, out.items[0..prefix.len]);
        try std.testing.expectEqualSlices(u8, &tail, out.items[prefix.len..]);
    }
}

test "worker_tools: uniform clipHeadTail preserves UTF-8 across head and tail cuts and bounds read_file/grep output" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Short input passes through unchanged.
    {
        const short = try clipHeadTail(a, "hello world", 16, 16);
        defer a.free(short);
        try std.testing.expectEqualStrings("hello world", short);
    }

    // 2. Oversized UTF-8 input with 4-byte emoji straddling BOTH head and tail cut boundaries.
    {
        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(a);
        try raw.appendNTimes(a, 'H', 30);
        try raw.appendSlice(a, "\xF0\x9F\x98\x80"); // straddles head cut at 32
        try raw.appendNTimes(a, 'M', 200);
        try raw.appendSlice(a, "\xF0\x9F\x9A\x80"); // straddles tail cut (32 bytes from end)
        try raw.appendNTimes(a, 'T', 30);

        const clipped = try clipHeadTail(a, raw.items, 32, 32);
        defer a.free(clipped);
        try std.testing.expect(std.unicode.utf8ValidateSlice(clipped));
        try std.testing.expect(std.mem.startsWith(u8, clipped, "HHHHHHHHHH"));
        try std.testing.expect(std.mem.endsWith(u8, clipped, "TTTTTTTTTT"));
        try std.testing.expect(std.mem.indexOf(u8, clipped, "...[truncated ") != null);
    }

    // 3. Project-agnostic workspace (Python/Rust/non-git): large read_file and grep stay bounded <= 24 KiB + marker.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    try tmp.dir.createDirPath(io, "app");
    try tmp.dir.createDirPath(io, ".venv/lib");
    try tmp.dir.createDirPath(io, "__pycache__");

    // Large Python file with 400 lines of ~120 bytes each (~48 KiB).
    var py_buf: std.ArrayList(u8) = .empty;
    defer py_buf.deinit(a);
    for (0..400) |i| {
        try py_buf.print(a, "def handler_{d:0>4}(): return \"needle_value_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"\n", .{i});
    }
    const app_py = try std.fs.path.join(a, &.{ root_real, "app", "server.py" });
    defer a.free(app_py);
    try workspace_fs.writeFileAtomic(io, app_py, py_buf.items, .{ .create_parents = true });

    const venv_py = try std.fs.path.join(a, &.{ root_real, ".venv", "lib", "pkg.py" });
    defer a.free(venv_py);
    try workspace_fs.writeFileAtomic(io, venv_py, "needle_value in venv\n", .{ .create_parents = true });

    const pyc = try std.fs.path.join(a, &.{ root_real, "__pycache__", "mod.py" });
    defer a.free(pyc);
    try workspace_fs.writeFileAtomic(io, pyc, "needle_value in pycache\n", .{ .create_parents = true });

    // `read_file` stays strictly bounded within MAX_TOOL_OUTPUT_BYTES + marker.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"path\":\"app/server.py\"}", .{});
        defer parsed.deinit();
        const res = try execReadFile(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expect(std.unicode.utf8ValidateSlice(res.output));
        try std.testing.expect(res.output.len <= MAX_TOOL_OUTPUT_BYTES);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "[showing lines ") != null);
    }

    // `grep` skips `.venv` and `__pycache__`, finds `app/server.py`, and stays bounded <= MAX_TOOL_OUTPUT_BYTES.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle_value\",\"max_matches\":200}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expect(std.unicode.utf8ValidateSlice(res.output));
        try std.testing.expect(res.output.len <= MAX_TOOL_OUTPUT_BYTES);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "app/server.py:") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, ".venv") == null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "__pycache__") == null);
    }
}

test "worker_tools: clipOutputOwned passthrough, oversized clipping, zero/empty edges, and OOM safety" {
    const a = std.testing.allocator;

    // 1. Passthrough (<= head + tail): returns the exact original buffer without reallocating.
    {
        const orig = try a.dupe(u8, "short-output");
        const orig_ptr = orig.ptr;
        const out = try clipOutputOwned(a, orig, 8, 8);
        defer a.free(out);
        try std.testing.expectEqual(orig_ptr, out.ptr);
        try std.testing.expectEqualStrings("short-output", out);
    }

    // 2. Empty input with zero caps passes through cleanly.
    {
        const empty = try a.dupe(u8, "");
        const out = try clipOutputOwned(a, empty, 0, 0);
        defer a.free(out);
        try std.testing.expectEqualStrings("", out);
    }

    // 3. Oversized clipping (> head + tail) frees original buffer and returns UTF-8-safe head+tail.
    {
        const big = try a.alloc(u8, 128);
        @memset(big[0..40], 'A');
        @memset(big[40..88], 'B');
        @memset(big[88..128], 'C');
        const out = try clipOutputOwned(a, big, 16, 16);
        defer a.free(out);
        try std.testing.expect(std.unicode.utf8ValidateSlice(out));
        try std.testing.expect(std.mem.startsWith(u8, out, "AAAAAAAAAAAAAAAA"));
        try std.testing.expect(std.mem.endsWith(u8, out, "CCCCCCCCCCCCCCCC"));
        try std.testing.expect(std.mem.indexOf(u8, out, "...[truncated 96 bytes]...") != null);
    }

    // 4. Edge caps: head_bytes == 0, tail_bytes == 0, and both == 0.
    {
        const s1 = try a.dupe(u8, "0123456789");
        const o1 = try clipOutputOwned(a, s1, 0, 4);
        defer a.free(o1);
        try std.testing.expect(std.mem.startsWith(u8, o1, "\n...[truncated 6 bytes]...\n"));
        try std.testing.expect(std.mem.endsWith(u8, o1, "6789"));

        const s2 = try a.dupe(u8, "0123456789");
        const o2 = try clipOutputOwned(a, s2, 4, 0);
        defer a.free(o2);
        try std.testing.expect(std.mem.startsWith(u8, o2, "0123"));
        try std.testing.expect(std.mem.endsWith(u8, o2, "\n...[truncated 6 bytes]...\n"));

        const s3 = try a.dupe(u8, "0123456789");
        const o3 = try clipOutputOwned(a, s3, 0, 0);
        defer a.free(o3);
        try std.testing.expectEqualStrings("\n...[truncated 10 bytes]...\n", o3);
    }

    // 5. OOM via FailingAllocator: `owned` stays caller-owned so `errdefer` frees with zero leaks.
    {
        var oom_hits: usize = 0;
        var succeeded = false;
        for (0..16) |fail_idx| {
            var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
            const alloc = fa.allocator();
            const owned = alloc.alloc(u8, 64) catch |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                oom_hits += 1;
                continue;
            };
            @memset(owned, 'z');
            var ownership_transferred = false;
            defer if (!ownership_transferred) alloc.free(owned);
            if (clipOutputOwned(alloc, owned, 8, 8)) |clipped| {
                ownership_transferred = true;
                defer alloc.free(clipped);
                try std.testing.expect(std.mem.indexOf(u8, clipped, "...[truncated 48 bytes]...") != null);
                succeeded = true;
                break;
            } else |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                oom_hits += 1;
            }
        }
        try std.testing.expect(succeeded);
        try std.testing.expect(oom_hits >= 2);
    }
}

test "execGrep cleans up on allocation failure with no matches" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "f.txt", .data = "hello\n" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const args = try std.json.parseFromSlice(std.json.Value, t.allocator, "{\"pattern\":\"absent\"}", .{});
    defer args.deinit();
    try t.checkAllAllocationFailures(t.allocator, checkGrepNoMatch, .{ root, args.value.object });
}

fn checkGrepNoMatch(a: std.mem.Allocator, root: []const u8, args: std.json.ObjectMap) !void {
    const result = try execGrep(a, std.testing.io, root, args);
    defer a.free(result.output);
    try std.testing.expect(!result.is_error);
    try std.testing.expectEqualStrings("no matches for \"absent\" in .", result.output);
}

test "execGrep cleans up on allocation failure for oversized file and match paths" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "hit.txt", .data = "needle on line 1\n" });
    const big = try t.allocator.alloc(u8, GREP_MAX_FILE_BYTES + 1);
    defer t.allocator.free(big);
    @memset(big, 'x');
    try tmp.dir.writeFile(t.io, .{ .sub_path = "big.txt", .data = big });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(t.io, &buf)];

    const oversized_args = try std.json.parseFromSlice(std.json.Value, t.allocator, "{\"pattern\":\"needle\",\"path\":\"big.txt\"}", .{});
    defer oversized_args.deinit();
    try t.checkAllAllocationFailures(t.allocator, checkGrepOversized, .{ root, oversized_args.value.object });

    const match_args = try std.json.parseFromSlice(std.json.Value, t.allocator, "{\"pattern\":\"needle\",\"path\":\"hit.txt\"}", .{});
    defer match_args.deinit();
    try t.checkAllAllocationFailures(t.allocator, checkGrepMatch, .{ root, match_args.value.object });
}

fn checkGrepOversized(a: std.mem.Allocator, root: []const u8, args: std.json.ObjectMap) !void {
    const result = try execGrep(a, std.testing.io, root, args);
    defer a.free(result.output);
    try std.testing.expect(!result.is_error);
    try std.testing.expect(std.mem.startsWith(u8, result.output, "skipped big.txt: file exceeds "));
}

fn checkGrepMatch(a: std.mem.Allocator, root: []const u8, args: std.json.ObjectMap) !void {
    const result = try execGrep(a, std.testing.io, root, args);
    defer a.free(result.output);
    try std.testing.expect(!result.is_error);
    try std.testing.expect(std.mem.indexOf(u8, result.output, "hit.txt:1: needle on line 1") != null);
}

test "execBash times out promptly on continuous stdout and stderr floods" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    var abort_pipe: [2]posix.fd_t = undefined;
    try t.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
    defer {
        _ = std.c.close(abort_pipe[0]);
        _ = std.c.close(abort_pipe[1]);
    }
    var proc_mu: std.Io.Mutex = .init;
    var pgid: posix.pid_t = 0;
    var aborted = std.atomic.Value(bool).init(false);
    const AbortCheck = struct {
        fn check(raw: *anyopaque) bool {
            const flag: *std.atomic.Value(bool) = @ptrCast(@alignCast(raw));
            return flag.load(.acquire);
        }
    };
    const ctx: BashExecCtx = .{
        .allocator = t.allocator,
        .io = io,
        .cwd = root,
        .worker_name = "test-bash",
        .sushi_url = "http://127.0.0.1:12345",
        .api_key = null,
        .abort_pipe = abort_pipe,
        .proc_mu = &proc_mu,
        .active_bash_pgid = &pgid,
        .abort_ctx = &aborted,
        .isAbortedFn = AbortCheck.check,
    };

    for ([_][]const u8{
        "{\"command\":\"yes\",\"timeout_ms\":200}",
        "{\"command\":\"yes >&2\",\"timeout_ms\":200}",
    }) |json_args| {
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json_args, .{});
        defer parsed.deinit();
        const start_ms = std.Io.Timestamp.now(io, .awake).toMilliseconds();
        const res = try execBash(&ctx, parsed.value.object);
        defer t.allocator.free(res.output);
        const elapsed_ms = std.Io.Timestamp.now(io, .awake).toMilliseconds() - start_ms;
        try t.expect(std.mem.indexOf(u8, res.output, "[command timed out after ") != null);
        try t.expect(elapsed_ms < 3000);
    }
}
