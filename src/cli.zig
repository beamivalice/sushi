//! CLI subcommands — `sushi run|pull|list <model>` — Ollama-grade
//! ergonomics for the terminal.
//!
//!   sushi run qwen3.8-flash-next          # download if missing, serve, drop into a REPL
//!   sushi pull qwen3.8-flash-next:2.75bpw # download only
//!   sushi run qwen4-35b-a3b               # Qwen4-35B-A3B (32 GB; :3bpw for 24 GB; :2.25bpw for 16 GB streamed / 24 GB resident)
//!   sushi run deepseek-v4.1-flash         # DeepSeek-V4.1-Flash
//!   sushi list                            # the Sushi packs for this Mac, and what's on disk
//!
//! Short names resolve through the published Sushi packs (`aliases`); `beamster/<repo>` (optionally
//! "hf.co/"-prefixed, with a ":tag" suffix) names a repo of that Hugging Face org directly. Any other
//! org is refused before anything downloads. Downloads land in
//! `~/.sushi/models/<org>/<repo>` — the single source of truth shared
//! with the app's DownloadManager and the server's media-dep resolution.
//!
//! Downloads use system curl for TLS and resume. The embedded REPL uses an
//! in-process HTTP client: spawning curl would fork the resident MLX process.

const std = @import("std");
const build_options = @import("build_options");
const err_name = @import("err_name.zig");
const io_util = @import("io_util.zig");
const json_text = @import("text/json_text.zig");
const effort_mod = @import("effort.zig");
const model_discovery = @import("model_discovery.zig");
const log = @import("log.zig");
const status = @import("status.zig");
const repl_tools = @import("repl_tools.zig");
const repl_input = @import("repl_input.zig");
const cli_parse = @import("cli_parse.zig");
const pack_update_types = @import("pack_update_types.zig");
const host_http_call = @import("host_http_call.zig");
const hf_pull = @import("hf_pull.zig");
const pull_chunks = @import("pull_chunks.zig");
const pack_state = @import("pack_state.zig");
const download_progress = @import("download_progress.zig");
const model_settings = @import("model_settings.zig");
const packs = @import("arch/config.zig");

// ── Unparsed-argument reporting ─────────────────────────────────────────

pub const ArgReject = cli_parse.ArgReject;
pub const classifyUnparsedArg = cli_parse.classifyUnparsedArg;
pub const parseFlagInt = cli_parse.parseFlagInt;
pub const parseFlagFloat = cli_parse.parseFlagFloat;

// ── Alias table ─────────────────────────────────────────────────────────

pub const Alias = packs.Alias;
pub const max_aliases = packs.max_aliases;

/// The Hugging Face org every `pull` and `run` download comes from.
pub const HF_ORG = download_progress.default_org;

/// The published Sushi packs, each declared in its arch's `packs` slot (`src/<arch>/arch.zig`) with the memory tiers
/// the README and docs/usage.md state; `sushi list` shows them in the arch gate's order.
pub fn aliases() []const Alias {
    return packs.aliases();
}

var known_packs_buf: [max_aliases]pack_update_types.Known = undefined;
var known_packs_len: usize = 0;
var known_packs_ready: std.atomic.Value(bool) = .init(false);

/// The published packs as the update check sees them.
pub fn knownPacks() []const pack_update_types.Known {
    if (!known_packs_ready.load(.acquire)) {
        const list = aliases();
        for (list, 0..) |a, i| known_packs_buf[i] = .{ .name = a.name, .tag = a.tag, .repo = a.repo, .is_default = a.is_default };
        known_packs_len = list.len;
        known_packs_ready.store(true, .release);
    }
    return known_packs_buf[0..known_packs_len];
}

/// Server start: the daily pack-revision look, off under `--no-update-check`; `auto` is the settings file's choice.
pub fn configurePackUpdates(io: std.Io, on: bool, auto: bool) void {
    host_http_call.packUpdateConfigure(io, on, auto, knownPacks());
}

pub const Resolved = struct {
    repo: []const u8,
};

/// Whether `repo` is a valid `beamster/<repo>` (shared strict validator with downloads/server).
pub fn isBeamsterRepo(repo: []const u8) bool {
    return download_progress.validRepo(HF_ORG, repo);
}

/// The GB of installed RAM a tier is stated in: whole GiB, rounded down (a 64 GB Mac reports ~68.7e9 bytes).
pub fn installedGb(bytes: u64) u64 {
    return bytes >> 30;
}

/// `fits`: the machine meets the pack's documented tier. `may_stream`: below it, where the pack may still run
/// with `--memory-budget-gb`; nothing promises it does.
pub const Verdict = enum {
    fits,
    may_stream,

    pub fn label(self: Verdict) []const u8 {
        return switch (self) {
            .fits => "fits",
            .may_stream => "may stream (--memory-budget-gb)",
        };
    }
};

pub fn verdictFor(a: Alias, ram_gb: u64) Verdict {
    return if (ram_gb >= a.tier_gb) .fits else .may_stream;
}

pub fn aliasForRepo(repo: []const u8) ?Alias {
    for (aliases()) |a| if (std.ascii.eqlIgnoreCase(a.repo, repo)) return a;
    return null;
}

/// The pack of `family` that `sushi list` recommends for a machine with `ram_gb`: the one with the
/// largest `recommend_gb` at or under it. Null below the family's smallest tier.
pub fn recommendedAlias(family: []const u8, ram_gb: u64) ?Alias {
    var best: ?Alias = null;
    for (aliases()) |a| {
        if (!std.ascii.eqlIgnoreCase(a.name, family) or a.recommend_gb == 0 or ram_gb < a.recommend_gb) continue;
        if (best == null or a.recommend_gb > best.?.recommend_gb) best = a;
    }
    return best;
}

/// The warning `pull` prints before downloading a pack the machine is below the tier of; null otherwise.
pub fn tierWarning(buf: []u8, repo: []const u8, ram_gb: u64) ?[]const u8 {
    const a = aliasForRepo(repo) orelse return null;
    if (verdictFor(a, ram_gb) == .fits) return null;
    return std.fmt.bufPrint(buf, "warning: {s}:{s} is below the documented {d} GB for this pack (this Mac has {d} GB); it may run with --memory-budget-gb", .{ a.name, a.tag, a.tier_gb, ram_gb }) catch null;
}

/// "name:tag" → "name"; a ':' before a '/' is part of the name (a host:port).
fn stripTag(name: []const u8) []const u8 {
    if (std.mem.lastIndexOfScalar(u8, name, ':')) |i| {
        if (std.mem.indexOfScalarPos(u8, name, i, '/') == null) return name[0..i];
    }
    return name;
}

/// Short name / repo ref → HF repo id. Accepts:
///   "qwen3.8-flash-next" / "qwen3.8-flash-next:2.75bpw"  (alias table)
///   "org/repo" / "org/repo:tag"       (direct, tag stripped; `checkPullable` refuses any org but beamster)
///   "hf.co/org/repo", "huggingface.co/org/repo"
/// Returns null for unknown alias-shaped names (no '/').
pub fn resolveShortName(name: []const u8) ?Resolved {
    var n = name;
    for ([_][]const u8{ "hf.co/", "huggingface.co/", "https://huggingface.co/" }) |prefix| {
        if (std.ascii.startsWithIgnoreCase(n, prefix)) {
            n = n[prefix.len..];
            break;
        }
    }
    n = stripTag(n);
    if (n.len == 0) return null;
    if (std.mem.indexOfScalar(u8, n, '/') != null) {
        // Direct org/repo reference.
        return .{ .repo = n };
    }
    // Alias lookup: "name" or "name:tag" (tag was stripped above — redo the
    // split on the ORIGINAL string so alias tags still work).
    var base = name;
    var tag: []const u8 = "";
    if (std.mem.lastIndexOfScalar(u8, name, ':')) |ci| {
        base = name[0..ci];
        tag = name[ci + 1 ..];
    }
    if (std.mem.eql(u8, tag, "latest")) tag = "";
    for (aliases()) |a| {
        if (!std.ascii.eqlIgnoreCase(a.name, base)) continue;
        if (tag.len == 0) {
            if (a.is_default) return .{ .repo = a.repo };
        } else if (std.ascii.eqlIgnoreCase(a.tag, tag)) {
            return .{ .repo = a.repo };
        }
    }
    return null;
}

/// A name `pull` may download: an alias or `beamster/<repo>`. Any other org is refused before anything downloads.
pub fn checkPullable(name: []const u8) error{ UnknownModel, NotBeamster }!Resolved {
    const resolved = resolveShortName(name) orelse return error.UnknownModel;
    if (!isBeamsterRepo(resolved.repo)) return error.NotBeamster;
    return resolved;
}

pub const PullArgs = cli_parse.PullArgs;
pub const PullArgError = cli_parse.PullArgError;
pub const parsePullArgs = cli_parse.parsePullArgs;
pub const pullOffendingArg = cli_parse.pullOffendingArg;
pub const pullBadConnectionsValue = cli_parse.pullBadConnectionsValue;
pub const ListOptions = cli_parse.ListOptions;
pub const parseListArgs = cli_parse.parseListArgs;

/// Whether CLI commands consult the Hugging Face Hub cache: `--hf-cache` flag > `server.hf_cache` > false (off).
pub fn hfCacheEnabled(allocator: std.mem.Allocator, io: std.Io, flag_on: bool) bool {
    if (flag_on) return true;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var file = model_settings.load(allocator, io, model_settings.defaultPath(&path_buf));
    defer file.deinit();
    return model_settings.hfCache(false, model_settings.server(&file).hf_cache).value;
}

pub const modelDestPath = cli_parse.modelDestPath;
pub const modelsRootPath = cli_parse.modelsRootPath;
pub const RootDefaulting = cli_parse.RootDefaulting;
pub const shouldDefaultModelsRoot = cli_parse.shouldDefaultModelsRoot;

fn homeDirOptional() []const u8 {
    return io_util.homeDir() orelse "";
}

// ── HF tree listing ─────────────────────────────────────────────────────

pub const RepoFile = hf_pull.RepoFile;
pub const freeRepoFiles = hf_pull.freeRepoFiles;
pub const parseTreeJson = hf_pull.parseTreeJson;

/// Chat-default file selection (mirrors the app's `FileSelection.chatDefault`):
/// top-level files + the `mtp/` spec-decode sidecar; repo housekeeping and demo assets
/// are skipped.
/// `pytorch_model.bin` / `pytorch_model-0000N-of-0000M.bin` — the HF torch
/// weights that sit beside the safetensors copy. Shared rule with the app's
/// `DownloadManager.selectNeededFiles`; keep them in sync.
pub fn isTorchShadowBin(path: []const u8) bool {
    if (!std.ascii.endsWithIgnoreCase(path, ".bin")) return false;
    const base = if (std.mem.lastIndexOfScalar(u8, path, '/')) |i| path[i + 1 ..] else path;
    return std.ascii.startsWithIgnoreCase(base, "pytorch_model") or
        std.ascii.startsWithIgnoreCase(base, "rust_model") or
        std.ascii.startsWithIgnoreCase(base, "tf_model");
}

pub fn shouldDownload(full_path: []const u8) bool {
    if (full_path.len == 0 or full_path[0] == '.') return false;
    var path = full_path;
    if (std.mem.indexOfScalar(u8, path, '/')) |_| {
        if (std.mem.startsWith(u8, path, "mtp/")) return true;
        if (std.mem.eql(u8, path, "tokenizer-compat/tokenizer.json") or
            std.mem.eql(u8, path, "tokenizer-compat/chat_template.jinja")) return true;
        return false;
    }
    const skip_exact = [_][]const u8{ "README.md", "LICENSE", "LICENSE.txt", "USE_POLICY.md" };
    for (skip_exact) |s| {
        if (std.ascii.eqlIgnoreCase(path, s)) return false;
    }
    // Torch/flax shadow weights are a second copy of the same model in a format
    // the server never reads — a doubled download. `.bin` itself stays allowed:
    // qwen4_exp's `ngram_table.bin` is an engine-read sidecar (mmapped at serve
    // time), and dropping it is what made app-downloaded packs fail to load.
    const skip_ext = [_][]const u8{ ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".md", ".pth", ".h5", ".msgpack", ".ckpt" };
    for (skip_ext) |ext| {
        if (path.len > ext.len and std.ascii.eqlIgnoreCase(path[path.len - ext.len ..], ext)) return false;
    }
    if (isTorchShadowBin(path)) return false;
    return true;
}

// ── Pull ────────────────────────────────────────────────────────────────

pub const Reporter = struct {
    impl: *anyopaque,
    /// One human-readable status line per call (no trailing newline).
    reportFn: *const fn (impl: *anyopaque, line: []const u8) void,
    /// Progress for a caller that draws it (the web page's Available list); false stops the pull with `PullCancelled`.
    eventFn: ?*const fn (impl: *anyopaque, ev: PullEvent) bool = null,
    /// Set by that caller to stop the pull; the hash of the files on disk checks it between files.
    stop: ?*const std.atomic.Value(bool) = null,

    pub fn say(self: Reporter, comptime fmt: []const u8, args: anytype) void {
        var buf: [512]u8 = undefined;
        const line = std.fmt.bufPrint(&buf, fmt, args) catch return;
        self.reportFn(self.impl, line);
    }

    pub fn event(self: Reporter, ev: PullEvent) bool {
        const f = self.eventFn orelse return true;
        return f(self.impl, ev);
    }
};

pub const PullEvent = hf_pull.PullEvent;

extern "c" fn waitid(idtype: c_int, id: c_uint, info: *anyopaque, options: c_int) c_int;

/// Waits until `pid` exits without reaping it, so the pid a caller holds cannot be reused until `wait` reaps it.
/// A stop SIGTERMs the child while this waits: a pull ends on the stop in every phase, not only during a file
/// download, even when the peer accepted the request and never answers.
fn waitExitedUnreaped(pid: std.posix.pid_t, stop: ?*const std.atomic.Value(bool)) void {
    const P_PID = 1;
    const WEXITED = 0x04;
    const WNOWAIT = 0x20;
    const WNOHANG = 0x01;
    var info: std.c.siginfo_t = undefined;
    while (true) {
        if (stop) |st| {
            if (st.load(.monotonic)) _ = std.c.kill(pid, .TERM);
        }
        info = std.mem.zeroes(std.c.siginfo_t);
        if (waitid(P_PID, @intCast(pid), &info, WEXITED | WNOWAIT | WNOHANG) != 0) {
            if (std.c._errno().* != @backingInt(std.c.E.INTR)) return;
        } else if (info.pid == pid) return;
        var ts = std.c.timespec{ .sec = 0, .nsec = 50_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }
}

/// Runs a spawned curl to its end with the reporter holding its pid. The wait honours the caller's stop flag, so a
/// Stop ends the curl even when nothing else signals it; the pid stays unreaped until the wait below, so the signal
/// can never reach another process. `PullCancelled` when the stop asked for the end.
fn runCurlChild(io: std.Io, child: *std.process.Child, reporter: Reporter) !std.process.Child.Term {
    const pid = child.id.?;
    if (!reporter.event(.{ .child_add = pid })) {
        child.kill(io);
        return error.PullCancelled;
    }
    waitExitedUnreaped(pid, reporter.stop);
    _ = reporter.event(.{ .child_remove = pid });
    const term = try child.wait(io);
    switch (term) {
        .exited => |code| if (code == 0) return term,
        else => {},
    }
    // Only a curl the stop cut short ends here as cancelled; one that finished cleanly is the next event's to
    // report, so a finished file is still verified and put in place.
    const stopped = if (reporter.stop) |st| st.load(.monotonic) else false;
    return if (stopped) error.PullCancelled else term;
}

const HfEnv = pack_update_types.HfEnv;
const resolveHfToken = pack_update_types.resolveHfToken;

var hf_header_seq = std.atomic.Value(u32).init(0);
var hf_token_warned = std.atomic.Value(bool).init(false);

pub const hf_token_rejected_warning =
    "warning: Hugging Face token rejected (HTTP 401); retrying anonymously — run `hf auth login` or unset HF_TOKEN";
pub const hf_token_rejected_error =
    "error: HTTP 401: your Hugging Face token was rejected or expired; run `hf auth login` or check HF_TOKEN";

fn warnHfTokenRejectedOnce(reporter: ?Reporter) void {
    if (hf_token_warned.swap(true, .acq_rel)) return;
    if (reporter) |r| {
        if (r.impl != stderr_reporter.impl) {
            r.say("{s}", .{hf_token_rejected_warning});
            return;
        }
    }
    log.warn("{s}\n", .{hf_token_rejected_warning});
}

/// The Authorization header for one curl call, kept in a 0600 file passed as `-H @file`: a token in argv shows in `ps`.
const HfAuth = struct {
    arg: ?[]u8 = null,

    fn hasToken(self: HfAuth) bool {
        return self.arg != null;
    }

    fn initProcess(allocator: std.mem.Allocator, io: std.Io) !HfAuth {
        const tmp_dir = if (std.c.getenv("TMPDIR")) |t| std.mem.trimEnd(u8, std.mem.span(t), "/") else "/tmp";
        return init(allocator, io, HfEnv.fromProcess(), tmp_dir);
    }

    fn init(allocator: std.mem.Allocator, io: std.Io, env: HfEnv, tmp_dir: []const u8) !HfAuth {
        const token = try resolveHfToken(allocator, io, env) orelse return .{};
        defer allocator.free(token);
        const line = try std.fmt.allocPrint(allocator, "Authorization: Bearer {s}\n", .{token});
        defer allocator.free(line);
        const arg = try std.fmt.allocPrint(allocator, "@{s}/sushi-hf-{d}-{d}.hdr", .{ tmp_dir, std.c.getpid(), hf_header_seq.fetchAdd(1, .monotonic) });
        errdefer allocator.free(arg);
        const file = try std.Io.Dir.cwd().createFile(io, arg[1..], .{ .exclusive = true, .permissions = .fromMode(0o600) });
        defer file.close(io);
        errdefer std.Io.Dir.cwd().deleteFile(io, arg[1..]) catch {};
        try file.writeStreamingAll(io, line);
        return .{ .arg = arg };
    }

    fn deinit(self: *HfAuth, allocator: std.mem.Allocator, io: std.Io) void {
        const arg = self.arg orelse return;
        std.Io.Dir.cwd().deleteFile(io, arg[1..]) catch {};
        allocator.free(arg);
        self.arg = null;
    }

    fn appendArgs(self: HfAuth, list: *std.ArrayList([]const u8), allocator: std.mem.Allocator) !void {
        if (self.arg) |arg| try list.appendSlice(allocator, &.{ "-H", arg });
    }
};

/// A peer that accepts and never answers must not hold a pull: every curl bounds its connect and aborts a transfer
/// that stays under a kilobyte a second for a minute. A file download gets no total `--max-time` (a large shard may
/// take hours); a listing or a commit lookup is one small document and gets one too.
const curl_stall_bounds = [_][]const u8{ "--connect-timeout", "5", "--speed-limit", "1024", "--speed-time", "60" };
const curl_doc_bounds = [_][]const u8{ "--connect-timeout", "5", "--max-time", "30" };

/// Appends the shared curl argv prefix and the Hugging Face credentials.
fn curlBaseArgs(list: *std.ArrayList([]const u8), allocator: std.mem.Allocator, auth: HfAuth) !void {
    try list.appendSlice(allocator, &.{ "curl", "-g", "-fL" });
    try list.appendSlice(allocator, &curl_stall_bounds);
    try auth.appendArgs(list, allocator);
}

/// How an HTTP status reads for a Hugging Face lookup: a document, "no such repo" (HF answers 401 for a repo
/// it does not show an anonymous caller, and 403/404 for the others), or a failure to try again later.
pub fn statusKind(code: u16) enum { ok, not_found, failed } {
    if (code >= 200 and code < 300) return .ok;
    if (code == 401 or code == 403 or code == 404) return .not_found;
    return .failed;
}

pub const HfStatus = enum { ok, not_found, token_rejected, failed };

/// Classifies a Hugging Face HTTP lookup after an optional anonymous retry of an authenticated HTTP 401:
/// - Authenticated 401 -> anonymous 2xx: `.ok` (public repo reached after bypassing rejected token).
/// - Authenticated 401 -> anonymous 401/403/404: `.token_rejected` (private/gated or missing with bad token).
/// - Authenticated 401 -> anonymous failure/5xx/429: `.failed`.
/// - No auth or non-401: standard `statusKind`.
pub fn classifyHfStatus(had_auth: bool, auth_status: u16, anon_status: ?u16) HfStatus {
    if (had_auth and auth_status == 401) {
        const retry_code = anon_status orelse return .failed;
        return switch (statusKind(retry_code)) {
            .ok => .ok,
            .not_found => .token_rejected,
            .failed => .failed,
        };
    }
    return switch (statusKind(auth_status)) {
        .ok => .ok,
        .not_found => .not_found,
        .failed => .failed,
    };
}

const Fetched = struct { status: u16, body: []u8, kind: HfStatus, anon_fallback: bool = false };

var curl_out_seq = std.atomic.Value(u32).init(0);

/// Runs one curl to completion with its stdout in a temp file: a listing runs to megabytes, and a pipe nobody drains
/// while the wait runs would block curl. The pid reaches the reporter while it runs, so a stop ends it.
fn curlCapture(allocator: std.mem.Allocator, io: std.Io, argv: []const []const u8, reporter: Reporter, quick: bool) ![]u8 {
    var retry = hf_pull.CurlRetry{ .remaining = if (quick) 0 else 3 };
    while (true) {
        return curlCaptureTransfer(allocator, io, argv, reporter, &retry) catch |err| switch (err) {
            error.RetryTransfer => continue,
            else => return err,
        };
    }
}

fn curlCaptureTransfer(allocator: std.mem.Allocator, io: std.Io, argv: []const []const u8, reporter: Reporter, retry: *hf_pull.CurlRetry) ![]u8 {
    const tmp_dir = if (std.c.getenv("TMPDIR")) |t| std.mem.trimEnd(u8, std.mem.span(t), "/") else "/tmp";
    const out = try std.fmt.allocPrint(allocator, "{s}/sushi-curl-{d}-{d}", .{ tmp_dir, std.c.getpid(), curl_out_seq.fetchAdd(1, .monotonic) });
    defer allocator.free(out);
    var file = try std.Io.Dir.cwd().createFile(io, out, .{ .exclusive = true, .permissions = .fromMode(0o600) });
    defer std.Io.Dir.cwd().deleteFile(io, out) catch {};
    var child = std.process.spawn(io, .{
        .argv = argv,
        .stdin = .ignore,
        .stdout = .{ .file = file },
        .stderr = .ignore,
    }) catch {
        file.close(io);
        return error.FetchFailed;
    };
    file.close(io);
    errdefer child.kill(io);
    const term = runCurlChild(io, &child, reporter) catch |err| switch (err) {
        error.PullCancelled => return error.PullCancelled,
        else => return error.FetchFailed,
    };
    const code = switch (term) {
        .exited => |code| code,
        else => return error.FetchFailed,
    };
    if (code != 0) {
        if (retry.again(io, code, readCurlTailStatus(io, out), reporter.stop)) return error.RetryTransfer;
        if (reporter.stop) |stop| if (stop.load(.monotonic)) return error.PullCancelled;
        return error.FetchFailed;
    }
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, out, allocator, .limited(64 * 1024 * 1024)) catch return error.FetchFailed;
    const http_status = if (std.mem.lastIndexOfScalar(u8, bytes, '\n')) |cut| parseCurlHttpCode(bytes[cut + 1 ..]) else null;
    if (!retry.again(io, code, http_status, reporter.stop)) {
        if (reporter.stop) |stop| if (stop.load(.monotonic)) {
            allocator.free(bytes);
            return error.PullCancelled;
        };
        return bytes;
    }
    allocator.free(bytes);
    return error.RetryTransfer;
}

fn curlGetOnce(allocator: std.mem.Allocator, io: std.Io, url: []const u8, quick: bool, auth: HfAuth, reporter: Reporter) !struct { status: u16, body: []u8 } {
    var argv = std.ArrayList([]const u8).empty;
    defer argv.deinit(allocator);
    try argv.appendSlice(allocator, &.{ "curl", "-g", "-sL" });
    if (quick) {
        try argv.appendSlice(allocator, &.{ "--connect-timeout", "3", "--max-time", "6" });
    } else {
        try argv.appendSlice(allocator, &curl_doc_bounds);
    }
    try auth.appendArgs(&argv, allocator);
    try argv.appendSlice(allocator, &.{ "-w", "\n%{http_code}", url });
    const stdout = try curlCapture(allocator, io, argv.items, reporter, quick);
    defer allocator.free(stdout);
    const cut = std.mem.lastIndexOfScalar(u8, stdout, '\n') orelse return error.FetchFailed;
    const code = std.fmt.parseInt(u16, std.mem.trim(u8, stdout[cut + 1 ..], " \r\n"), 10) catch return error.FetchFailed;
    return .{ .status = code, .body = try allocator.dupe(u8, stdout[0..cut]) };
}

/// GET an HTTPS document via curl and return its status, body, and auth-aware classification.
/// When an authenticated request receives HTTP 401, retries anonymously once so public repos still work
/// with an expired/invalid token, while private/missing repos surface `.token_rejected`.
fn curlGetWithAuth(allocator: std.mem.Allocator, io: std.Io, url: []const u8, quick: bool, use_auth: bool, reporter: Reporter) !Fetched {
    var auth = if (use_auth) HfAuth.initProcess(allocator, io) catch return error.FetchFailed else HfAuth{};
    defer auth.deinit(allocator, io);
    const first = try curlGetOnce(allocator, io, url, quick, auth, reporter);
    if (auth.hasToken() and first.status == 401) {
        errdefer allocator.free(first.body);
        const retry = curlGetOnce(allocator, io, url, quick, .{}, reporter) catch |err| switch (err) {
            error.PullCancelled => return error.PullCancelled,
            else => return error.FetchFailed,
        };
        const kind = classifyHfStatus(true, first.status, retry.status);
        if (kind == .ok) {
            allocator.free(first.body);
            warnHfTokenRejectedOnce(reporter);
            return .{ .status = retry.status, .body = retry.body, .kind = .ok, .anon_fallback = true };
        }
        allocator.free(retry.body);
        return .{ .status = if (kind == .token_rejected) first.status else retry.status, .body = first.body, .kind = kind };
    }
    return .{ .status = first.status, .body = first.body, .kind = classifyHfStatus(auth.hasToken(), first.status, null) };
}

fn curlGet(allocator: std.mem.Allocator, io: std.Io, url: []const u8, quick: bool, reporter: Reporter) !Fetched {
    return curlGetWithAuth(allocator, io, url, quick, true, reporter);
}

const FetchedPage = struct { status: u16, body: []u8, next_link: ?[]u8, kind: HfStatus, anon_fallback: bool = false };

fn curlGetPageOnce(allocator: std.mem.Allocator, io: std.Io, url: []const u8, auth: HfAuth, reporter: Reporter) !struct { status: u16, body: []u8, next_link: ?[]u8 } {
    const tmp_dir = if (std.c.getenv("TMPDIR")) |t| std.mem.trimEnd(u8, std.mem.span(t), "/") else "/tmp";
    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/sushi-curl-hdr-{d}-{d}", .{ tmp_dir, std.c.getpid(), curl_out_seq.fetchAdd(1, .monotonic) });
    defer allocator.free(hdr_path);
    var hdr_file = try std.Io.Dir.cwd().createFile(io, hdr_path, .{ .exclusive = true, .permissions = .fromMode(0o600) });
    hdr_file.close(io);
    defer std.Io.Dir.cwd().deleteFile(io, hdr_path) catch {};

    var argv = std.ArrayList([]const u8).empty;
    defer argv.deinit(allocator);
    try argv.appendSlice(allocator, &.{ "curl", "-g", "-sL", "-D", hdr_path });
    try argv.appendSlice(allocator, &curl_doc_bounds);
    try auth.appendArgs(&argv, allocator);
    try argv.appendSlice(allocator, &.{ "-w", "\n%{http_code}", url });
    const stdout = try curlCapture(allocator, io, argv.items, reporter, false);
    defer allocator.free(stdout);
    const cut = std.mem.lastIndexOfScalar(u8, stdout, '\n') orelse return error.FetchFailed;
    const code = std.fmt.parseInt(u16, std.mem.trim(u8, stdout[cut + 1 ..], " \r\n"), 10) catch return error.FetchFailed;
    const hdr_bytes = std.Io.Dir.cwd().readFileAlloc(io, hdr_path, allocator, .limited(1024 * 1024)) catch return error.FetchFailed;
    defer allocator.free(hdr_bytes);
    const body = try allocator.dupe(u8, stdout[0..cut]);
    errdefer allocator.free(body);
    const next_link: ?[]u8 = if (hf_pull.parseNextLink(hdr_bytes)) |raw| try allocator.dupe(u8, raw) else null;
    return .{ .status = code, .body = body, .next_link = next_link };
}

/// GET an HTTPS document via curl, also capturing response headers to extract `Link: rel="next"` pagination.
/// Retries anonymously once on authenticated HTTP 401 (matching `curlGetWithAuth`).
fn curlGetPage(allocator: std.mem.Allocator, io: std.Io, url: []const u8, use_auth: bool, reporter: Reporter) !FetchedPage {
    var auth = if (use_auth) HfAuth.initProcess(allocator, io) catch return error.FetchFailed else HfAuth{};
    defer auth.deinit(allocator, io);
    const first = try curlGetPageOnce(allocator, io, url, auth, reporter);
    if (auth.hasToken() and first.status == 401) {
        errdefer {
            allocator.free(first.body);
            if (first.next_link) |nl| allocator.free(nl);
        }
        const retry = curlGetPageOnce(allocator, io, url, .{}, reporter) catch |err| switch (err) {
            error.PullCancelled => return error.PullCancelled,
            else => return error.FetchFailed,
        };
        const kind = classifyHfStatus(true, first.status, retry.status);
        if (kind == .ok) {
            allocator.free(first.body);
            if (first.next_link) |nl| allocator.free(nl);
            warnHfTokenRejectedOnce(reporter);
            return .{ .status = retry.status, .body = retry.body, .next_link = retry.next_link, .kind = .ok, .anon_fallback = true };
        }
        allocator.free(retry.body);
        if (retry.next_link) |nl| allocator.free(nl);
        return .{ .status = if (kind == .token_rejected) first.status else retry.status, .body = first.body, .next_link = first.next_link, .kind = kind };
    }
    return .{ .status = first.status, .body = first.body, .next_link = first.next_link, .kind = classifyHfStatus(auth.hasToken(), first.status, null) };
}

const max_tree_pages: usize = 1000;

/// Fetches every page of `/api/models/<repo>/tree/main?recursive=true`, following `Link: rel="next"`
/// until exhausted before returning the combined file list.
fn fetchTreeFiles(allocator: std.mem.Allocator, io: std.Io, base: []const u8, repo: []const u8, anon_fallback: *bool, reporter: Reporter) ![]hf_pull.RepoFile {
    var all_files = std.ArrayList(hf_pull.RepoFile).empty;
    errdefer {
        for (all_files.items) |f| {
            allocator.free(f.path);
            allocator.free(f.oid);
        }
        all_files.deinit(allocator);
    }
    var seen_urls: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var it = seen_urls.keyIterator();
        while (it.next()) |k| allocator.free(k.*);
        seen_urls.deinit(allocator);
    }

    var current_url: ?[]u8 = try hf_pull.hfUrl(allocator, base, "/api/models/{s}/tree/main?recursive=true", .{repo});
    defer if (current_url) |u| allocator.free(u);
    var pages: usize = 0;
    while (current_url) |url| {
        if (pages >= max_tree_pages) return error.FetchFailed;
        const gop = try seen_urls.getOrPut(allocator, url);
        if (gop.found_existing) return error.FetchFailed;
        current_url = null;
        pages += 1;

        const page = try curlGetPage(allocator, io, url, !anon_fallback.*, reporter);
        defer allocator.free(page.body);
        defer if (page.next_link) |nl| allocator.free(nl);
        if (page.anon_fallback) anon_fallback.* = true;
        switch (page.kind) {
            .ok => {},
            .not_found => return error.NotFound,
            .token_rejected => return error.TokenRejected,
            .failed => return error.FetchFailed,
        }
        const page_files = try parseTreeJson(allocator, page.body);
        defer allocator.free(page_files);
        all_files.ensureUnusedCapacity(allocator, page_files.len) catch |err| {
            for (page_files) |f| {
                allocator.free(f.path);
                allocator.free(f.oid);
            }
            return err;
        };
        all_files.appendSliceAssumeCapacity(page_files);

        const raw_next = page.next_link orelse break;
        current_url = hf_pull.resolveNextLink(allocator, base, raw_next) catch return error.FetchFailed;
    }
    return all_files.toOwnedSlice(allocator);
}

/// GET a small HTTPS document via curl; returns its body.
/// Quiet on failure: callers report (the REPL health poll EXPECTS failures while the server boots).
fn curlFetch(allocator: std.mem.Allocator, io: std.Io, url: []const u8, use_auth: bool, reporter: Reporter) ![]u8 {
    const got = try curlGetWithAuth(allocator, io, url, false, use_auth, reporter);
    errdefer allocator.free(got.body);
    return switch (got.kind) {
        .ok => got.body,
        .not_found => error.NotFound,
        .token_rejected => error.TokenRejected,
        .failed => error.FetchFailed,
    };
}

fn pwriteAll(fd: std.posix.fd_t, src: []const u8, offset: u64) bool {
    var done: usize = 0;
    while (done < src.len) {
        const off: std.c.off_t = std.math.cast(std.c.off_t, offset + done) orelse return false;
        const n = std.c.pwrite(fd, src[done..].ptr, src.len - done, off);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return false;
        }
        if (n == 0) return false;
        done += @intCast(n);
    }
    return true;
}

const ParallelStatus = enum { done, fallback_single };

const ParallelCtx = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    url: []const u8,
    partial: []const u8,
    auth: HfAuth,
    reporter: Reporter,
    fd: std.posix.fd_t,
    file_size: u64,
    has_oid: bool,
    state: *pull_chunks.ChunkState,
    state_mu: std.c.pthread_mutex_t = .{},
    next_idx: usize = 0,
    live_bytes: std.atomic.Value(u64),
    last_report_ms: std.atomic.Value(i64) = .init(0),
    range_fallback: std.atomic.Value(bool) = .init(false),
    cancelled: std.atomic.Value(bool) = .init(false),
    failed: std.atomic.Value(bool) = .init(false),
    auth_disabled: std.atomic.Value(bool) = .init(false),
    token_rejected: std.atomic.Value(bool) = .init(false),
    show_progress: bool,
    is_tty: bool,
    start_ms: i64,
    initial_bytes: u64,
    worker_count: usize,

    fn shouldAbort(self: *const ParallelCtx) bool {
        if (self.cancelled.load(.acquire) or self.range_fallback.load(.acquire) or self.failed.load(.acquire)) return true;
        if (self.reporter.stop) |st| if (st.load(.monotonic)) return true;
        return false;
    }

    fn claimNextChunk(self: *ParallelCtx) ?usize {
        _ = std.c.pthread_mutex_lock(&self.state_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.state_mu);
        while (self.next_idx < self.state.num_chunks) {
            const idx = self.next_idx;
            self.next_idx += 1;
            if (!self.state.isDone(idx)) return idx;
        }
        return null;
    }

    fn markChunkDone(self: *ParallelCtx, idx: usize) void {
        _ = std.c.pthread_mutex_lock(&self.state_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.state_mu);
        self.state.setDone(idx);
        if (self.has_oid) {
            self.state.saveAtomic(self.allocator, self.io, self.partial) catch {};
        }
    }

    fn emitProgress(self: *ParallelCtx, force: bool) void {
        const now = io_util.nowMsMonotonic(self.io);
        if (!force) {
            const prev = self.last_report_ms.load(.monotonic);
            if (now - prev < 150) return;
            if (self.last_report_ms.cmpxchgWeak(prev, now, .monotonic, .monotonic) != null) return;
        } else {
            self.last_report_ms.store(now, .monotonic);
        }
        const bytes = @min(self.live_bytes.load(.monotonic), self.file_size);
        if (!self.reporter.event(.{ .file_progress = bytes })) {
            self.cancelled.store(true, .release);
        }
        if (self.show_progress and self.is_tty) {
            _ = std.c.pthread_mutex_lock(&self.state_mu);
            defer _ = std.c.pthread_mutex_unlock(&self.state_mu);
            self.writeTtyLineLocked(now, bytes);
        }
    }

    fn writeTtyLineLocked(self: *const ParallelCtx, now: i64, bytes: u64) void {
        const pct: f64 = if (self.file_size > 0)
            @min(100.0, @as(f64, @floatFromInt(bytes)) * 100.0 / @as(f64, @floatFromInt(self.file_size)))
        else
            100.0;
        const elapsed_ms = now - self.start_ms;
        const fetched = bytes -| self.initial_bytes;
        const bps: u64 = if (elapsed_ms >= 200)
            @intFromFloat(@as(f64, @floatFromInt(fetched)) * 1000.0 / @as(f64, @floatFromInt(elapsed_ms)))
        else
            0;
        var done_buf: [32]u8 = undefined;
        var total_buf: [32]u8 = undefined;
        var rate_buf: [32]u8 = undefined;
        var line_buf: [160]u8 = undefined;
        const line = std.fmt.bufPrint(&line_buf, "\r  {d:5.1}%  {s} / {s}  {s}/s  ({d} conn)   ", .{
            pct,
            formatSize(&done_buf, bytes),
            formatSize(&total_buf, self.file_size),
            formatSize(&rate_buf, bps),
            self.worker_count,
        }) catch return;
        _ = std.c.write(std.posix.STDERR_FILENO, line.ptr, line.len);
    }

    fn sleepBackoff(self: *const ParallelCtx, total_ms: u32) void {
        var slept: u32 = 0;
        var ts = std.c.timespec{ .sec = 0, .nsec = 50_000_000 };
        while (slept < total_ms) : (slept += 50) {
            if (self.shouldAbort()) return;
            _ = std.c.nanosleep(&ts, null);
        }
    }

    fn fetchChunkAttempt(self: *ParallelCtx, range: pull_chunks.ChunkRange, send_auth: bool) struct { outcome: pull_chunks.RangeOutcome, status: ?u16 } {
        const tmp_dir = if (std.c.getenv("TMPDIR")) |t| std.mem.trimEnd(u8, std.mem.span(t), "/") else "/tmp";
        var hdr_buf: [std.fs.max_path_bytes]u8 = undefined;
        const hdr_path = std.fmt.bufPrint(&hdr_buf, "{s}/sushi-rng-{d}-{d}.hdr", .{
            tmp_dir,
            std.c.getpid(),
            curl_out_seq.fetchAdd(1, .monotonic),
        }) catch return .{ .outcome = .retryable, .status = null };
        var hdr_file = std.Io.Dir.cwd().createFile(self.io, hdr_path, .{ .exclusive = true, .permissions = .fromMode(0o600) }) catch return .{ .outcome = .retryable, .status = null };
        hdr_file.close(self.io);
        defer std.Io.Dir.cwd().deleteFile(self.io, hdr_path) catch {};

        var range_buf: [64]u8 = undefined;
        const range_str = std.fmt.bufPrint(&range_buf, "{d}-{d}", .{ range.start, range.end_inclusive }) catch return .{ .outcome = .fatal, .status = null };

        var argv = std.ArrayList([]const u8).empty;
        defer argv.deinit(self.allocator);
        // No `--retry` on piped range curls: retries are owned here so a partial retry never duplicates stdout bytes.
        argv.appendSlice(self.allocator, &.{ "curl", "-g", "-fL", "-sS" }) catch return .{ .outcome = .retryable, .status = null };
        argv.appendSlice(self.allocator, &curl_stall_bounds) catch return .{ .outcome = .retryable, .status = null };
        if (send_auth) self.auth.appendArgs(&argv, self.allocator) catch return .{ .outcome = .retryable, .status = null };
        argv.appendSlice(self.allocator, &.{ "-r", range_str, "-D", hdr_path, self.url }) catch return .{ .outcome = .retryable, .status = null };

        var child = std.process.spawn(self.io, .{
            .argv = argv.items,
            .stdin = .ignore,
            .stdout = .pipe,
            .stderr = .ignore,
        }) catch return .{ .outcome = .retryable, .status = null };

        const pid = child.id orelse {
            child.kill(self.io);
            return .{ .outcome = .retryable, .status = null };
        };
        const out_f = child.stdout orelse {
            child.kill(self.io);
            return .{ .outcome = .retryable, .status = null };
        };
        child.stdout = null;

        if (!self.reporter.event(.{ .child_add = pid })) {
            out_f.close(self.io);
            child.kill(self.io);
            self.cancelled.store(true, .release);
            return .{ .outcome = .fatal, .status = null };
        }

        var chunk_written: u64 = 0;
        var overflowed = false;
        var io_error = false;
        var term_sent = false;
        var read_buf: [64 * 1024]u8 = undefined;

        while (true) {
            if (!term_sent and self.shouldAbort()) {
                _ = std.c.kill(pid, .TERM);
                term_sent = true;
                break;
            }
            var pfd = [_]std.c.pollfd{.{ .fd = out_f.handle, .events = std.posix.POLL.IN, .revents = 0 }};
            const prc = std.c.poll(&pfd, 1, 50);
            if (prc < 0) {
                if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                _ = std.c.kill(pid, .TERM);
                term_sent = true;
                break;
            }
            if (prc == 0) continue;
            if ((pfd[0].revents & std.posix.POLL.NVAL) != 0) {
                _ = std.c.kill(pid, .TERM);
                term_sent = true;
                break;
            }
            if ((pfd[0].revents & (std.posix.POLL.IN | std.posix.POLL.HUP | std.posix.POLL.ERR)) == 0) continue;

            const n = std.c.read(out_f.handle, &read_buf, read_buf.len);
            if (n < 0) {
                const err = std.c._errno().*;
                if (err == @backingInt(std.c.E.INTR) or err == @backingInt(std.c.E.AGAIN)) continue;
                io_error = true;
                _ = std.c.kill(pid, .TERM);
                term_sent = true;
                break;
            }
            if (n == 0) break;

            const got: usize = @intCast(n);
            if (chunk_written + got > range.len) {
                // Server ignored Range and sent more bytes than requested (e.g. 200 OK full body).
                overflowed = true;
                _ = std.c.kill(pid, .TERM);
                term_sent = true;
                break;
            }
            if (!pwriteAll(self.fd, read_buf[0..got], range.start + chunk_written)) {
                io_error = true;
                _ = std.c.kill(pid, .TERM);
                term_sent = true;
                break;
            }
            chunk_written += got;
            _ = self.live_bytes.fetchAdd(got, .monotonic);
            self.emitProgress(false);
        }

        out_f.close(self.io);
        if (!term_sent and self.shouldAbort()) {
            _ = std.c.kill(pid, .TERM);
            term_sent = true;
        }
        // Wait unreaped while honoring abort/cancel, then remove PID BEFORE wait() reaps it.
        var abort_stop = std.atomic.Value(bool).init(term_sent or self.shouldAbort());
        if (!abort_stop.load(.monotonic)) {
            waitExitedUnreaped(pid, self.reporter.stop);
        } else {
            waitExitedUnreaped(pid, &abort_stop);
        }
        _ = self.reporter.event(.{ .child_remove = pid });
        const term = child.wait(self.io) catch std.process.Child.Term{ .unknown = 1 };
        const curl_ok = switch (term) {
            .exited => |code| code == 0,
            else => false,
        };

        if (self.reporter.stop) |st| if (st.load(.monotonic)) {
            self.cancelled.store(true, .release);
        };
        if (self.cancelled.load(.acquire) or self.range_fallback.load(.acquire)) {
            if (chunk_written > 0) _ = self.live_bytes.fetchSub(chunk_written, .monotonic);
            return .{ .outcome = .fatal, .status = null };
        }
        if (io_error) {
            if (chunk_written > 0) _ = self.live_bytes.fetchSub(chunk_written, .monotonic);
            return .{ .outcome = .fatal, .status = null };
        }

        const hdr_bytes = std.Io.Dir.cwd().readFileAlloc(self.io, hdr_path, self.allocator, .limited(256 * 1024)) catch null;
        defer if (hdr_bytes) |b| self.allocator.free(b);
        const http_status: ?u16 = if (hdr_bytes) |b| pull_chunks.parseFinalHttpStatus(b) else null;
        const outcome = pull_chunks.classifyRangeOutcome(http_status, curl_ok, overflowed, chunk_written == range.len);
        if (outcome != .partial_ok and chunk_written > 0) {
            _ = self.live_bytes.fetchSub(chunk_written, .monotonic);
        }
        return .{ .outcome = outcome, .status = http_status };
    }

    fn fetchChunkOnce(self: *ParallelCtx, range: pull_chunks.ChunkRange) pull_chunks.RangeOutcome {
        const use_auth = self.auth.hasToken() and !self.auth_disabled.load(.acquire);
        const first = self.fetchChunkAttempt(range, use_auth);
        if (use_auth and first.status == 401 and !self.shouldAbort()) {
            const retry = self.fetchChunkAttempt(range, false);
            if (retry.outcome == .partial_ok or retry.outcome == .fallback_single) {
                self.auth_disabled.store(true, .release);
                warnHfTokenRejectedOnce(self.reporter);
                return retry.outcome;
            }
            if (retry.outcome == .fatal and (retry.status == 401 or retry.status == 403 or retry.status == 404)) {
                self.token_rejected.store(true, .release);
            }
            return retry.outcome;
        }
        return first.outcome;
    }

    fn worker(self: *ParallelCtx) void {
        while (!self.shouldAbort()) {
            const idx = self.claimNextChunk() orelse return;
            const range = self.state.plan().range(idx);
            var attempt: usize = 0;
            const max_attempts: usize = 3;
            var chunk_ok = false;
            while (attempt < max_attempts) : (attempt += 1) {
                if (self.shouldAbort()) return;
                switch (self.fetchChunkOnce(range)) {
                    .partial_ok => {
                        chunk_ok = true;
                        break;
                    },
                    .fallback_single => {
                        self.range_fallback.store(true, .release);
                        return;
                    },
                    .fatal => {
                        if (!self.cancelled.load(.acquire) and !self.range_fallback.load(.acquire)) {
                            self.failed.store(true, .release);
                        }
                        return;
                    },
                    .retryable => {
                        if (attempt + 1 < max_attempts) {
                            const delay_ms: u32 = if (attempt == 0) 500 else 1500;
                            self.sleepBackoff(delay_ms);
                        }
                    },
                }
            }
            if (!chunk_ok) {
                if (!self.cancelled.load(.acquire) and !self.range_fallback.load(.acquire)) {
                    self.failed.store(true, .release);
                }
                return;
            }
            self.markChunkDone(idx);
            self.emitProgress(true);
        }
    }
};

/// Parallel ranged download for one large file: up to `min(connections, remaining_chunks)` curl workers
/// streaming via `pwrite` directly into `partial`, checkpointing completed chunks atomically in `partial.state`.
/// Returns `.fallback_single` if the server ignores or rejects Range (200/416/501/overflow).
fn curlDownloadParallel(
    allocator: std.mem.Allocator,
    io: std.Io,
    url: []const u8,
    partial: []const u8,
    show_progress: bool,
    expect: hf_pull.RepoFile,
    connections: u8,
    initial_plan: pull_chunks.Plan,
    anon_fallback: *bool,
    reporter: Reporter,
) !ParallelStatus {
    const cwd = std.Io.Dir.cwd();
    var disk_size: ?u64 = if (cwd.statFile(io, partial, .{})) |st| (if (st.kind == .file) st.size else null) else |_| null;

    var state: pull_chunks.ChunkState = blk: {
        if (expect.oid.len > 0) {
            switch (pull_chunks.ChunkState.loadResult(allocator, io, partial)) {
                .present => |loaded_val| {
                    var loaded = loaded_val;
                    if (loaded.matches(expect.oid, expect.size) and disk_size != null and disk_size.? <= expect.size) {
                        loaded.clampToPartialSize(disk_size.?);
                        break :blk loaded;
                    }
                    // Mismatched oid/size or invalid partial size: discard BOTH `.partial` and `.partial.state`.
                    loaded.deinit(allocator);
                    cwd.deleteFile(io, partial) catch {};
                    pull_chunks.removeState(io, partial);
                    disk_size = null;
                },
                .corrupt => {
                    // Corrupt/unreadable `.partial.state`: never treat a possibly sparse `.partial` as sequential.
                    cwd.deleteFile(io, partial) catch {};
                    pull_chunks.removeState(io, partial);
                    disk_size = null;
                },
                .absent => {},
            }
        } else {
            cwd.deleteFile(io, partial) catch {};
            pull_chunks.removeState(io, partial);
            disk_size = null;
        }
        var fresh = pull_chunks.ChunkState.init(allocator, expect.oid, expect.size, initial_plan.chunk_size) catch return error.DownloadFailed;
        if (disk_size) |sz| {
            if (sz > expect.size) {
                cwd.deleteFile(io, partial) catch {};
                disk_size = null;
            } else if (sz > 0 and expect.oid.len > 0) {
                // Resuming a keyed single-stream `.partial` (absent `.partial.state`) under parallel mode:
                // preserve all complete prefix chunks.
                fresh.seedSequentialPrefix(sz);
            }
        }
        if (expect.oid.len > 0) {
            // Never perform sparse pwrite()s without a persisted `.partial.state` on disk.
            fresh.saveAtomic(allocator, io, partial) catch {
                fresh.deinit(allocator);
                if (disk_size == null) {
                    if (!reporter.event(.{ .file_progress = null })) return error.PullCancelled;
                }
                return .fallback_single;
            };
        }
        break :blk fresh;
    };
    defer state.deinit(allocator);

    if (state.allDone()) {
        if (disk_size != null and disk_size.? == expect.size) {
            _ = reporter.event(.{ .file_progress = expect.size });
            return .done;
        }
        // Disk file does not match completed state; restart cleanly.
        @memset(state.bitmap, 0);
        cwd.deleteFile(io, partial) catch {};
        disk_size = null;
        if (expect.oid.len > 0) {
            state.saveAtomic(allocator, io, partial) catch {
                pull_chunks.removeState(io, partial);
                if (!reporter.event(.{ .file_progress = null })) return error.PullCancelled;
                return .fallback_single;
            };
        }
    }

    var partial_file = cwd.createFile(io, partial, .{ .read = true, .truncate = false }) catch return error.DownloadFailed;
    var file_closed = false;
    defer if (!file_closed) partial_file.close(io);

    var auth = if (!anon_fallback.*) HfAuth.initProcess(allocator, io) catch return error.DownloadFailed else HfAuth{};
    defer auth.deinit(allocator, io);

    const remaining = state.remainingCount();
    const worker_count = @min(@as(usize, connections), remaining);
    const initial_bytes = state.completedBytes();
    const is_tty = show_progress and (std.Io.File.stderr().isTty(io) catch false);

    var ctx = ParallelCtx{
        .allocator = allocator,
        .io = io,
        .url = url,
        .partial = partial,
        .auth = auth,
        .reporter = reporter,
        .fd = partial_file.handle,
        .file_size = expect.size,
        .has_oid = expect.oid.len > 0,
        .state = &state,
        .live_bytes = .init(initial_bytes),
        .show_progress = show_progress,
        .is_tty = is_tty,
        .start_ms = io_util.nowMsMonotonic(io),
        .initial_bytes = initial_bytes,
        .worker_count = worker_count,
    };

    if (!reporter.event(.{ .file_progress = initial_bytes })) return error.PullCancelled;

    var threads: [model_settings.max_download_connections - 1]std.Thread = undefined;
    var spawned: usize = 0;
    const helpers = worker_count -| 1;
    while (spawned < helpers) : (spawned += 1) {
        threads[spawned] = std.Thread.spawn(.{}, ParallelCtx.worker, .{&ctx}) catch break;
    }
    ctx.worker();
    for (threads[0..spawned]) |t| t.join();

    if (show_progress and is_tty) {
        const nl = "\n";
        _ = std.c.write(std.posix.STDERR_FILENO, nl.ptr, nl.len);
    }

    if (ctx.auth_disabled.load(.acquire)) anon_fallback.* = true;
    if (ctx.cancelled.load(.acquire) or (reporter.stop != null and reporter.stop.?.load(.monotonic))) {
        return error.PullCancelled;
    }
    if (ctx.token_rejected.load(.acquire)) {
        return error.TokenRejected;
    }
    if (ctx.range_fallback.load(.acquire)) {
        partial_file.close(io);
        file_closed = true;
        // Clear any partial chunks and state so single-stream fallback does a clean non-ranged GET,
        // and reset live parallel progress so WebUI tracks single-stream disk growth from zero.
        cwd.deleteFile(io, partial) catch {};
        pull_chunks.removeState(io, partial);
        if (!reporter.event(.{ .file_progress = null })) return error.PullCancelled;
        return .fallback_single;
    }
    if (ctx.failed.load(.acquire) or !state.allDone()) {
        return error.DownloadFailed;
    }
    const final_st = partial_file.stat(io) catch return error.DownloadFailed;
    if (final_st.size != expect.size) return error.DownloadFailed;
    return .done;
}

/// Reconciles an existing parallel `.partial.state` before running single-stream `curl -C -`:
/// keeps the contiguous completed prefix from offset 0 (truncating sparse higher chunks) and drops `.state`,
/// so single-stream `-C -` never resumes past a sparse hole. Corrupt or mismatched `.state` deletes BOTH
/// `.partial` and `.partial.state`.
fn reconcileParallelPartialForSingle(allocator: std.mem.Allocator, io: std.Io, partial: []const u8, expect: ?hf_pull.RepoFile, reporter: Reporter) void {
    const cwd = std.Io.Dir.cwd();
    var st = switch (pull_chunks.ChunkState.loadResult(allocator, io, partial)) {
        .absent => return,
        .corrupt => {
            cwd.deleteFile(io, partial) catch {};
            pull_chunks.removeState(io, partial);
            _ = reporter.event(.{ .file_progress = null });
            return;
        },
        .present => |loaded| loaded,
    };
    defer st.deinit(allocator);
    const e = expect orelse {
        cwd.deleteFile(io, partial) catch {};
        pull_chunks.removeState(io, partial);
        _ = reporter.event(.{ .file_progress = null });
        return;
    };
    if (!st.matches(e.oid, e.size)) {
        cwd.deleteFile(io, partial) catch {};
        pull_chunks.removeState(io, partial);
        _ = reporter.event(.{ .file_progress = null });
        return;
    }
    const disk_st = cwd.statFile(io, partial, .{}) catch {
        pull_chunks.removeState(io, partial);
        _ = reporter.event(.{ .file_progress = null });
        return;
    };
    if (disk_st.kind != .file or disk_st.size > e.size) {
        cwd.deleteFile(io, partial) catch {};
        pull_chunks.removeState(io, partial);
        _ = reporter.event(.{ .file_progress = null });
        return;
    }
    st.clampToPartialSize(disk_st.size);
    const contig = st.contiguousPrefixBytes();
    if (contig == 0) {
        cwd.deleteFile(io, partial) catch {};
        _ = reporter.event(.{ .file_progress = null });
    } else if (disk_st.size != contig) {
        if (cwd.openFile(io, partial, .{ .mode = .read_write })) |f| {
            defer f.close(io);
            if (std.c.ftruncate(f.handle, @intCast(contig)) != 0) {
                cwd.deleteFile(io, partial) catch {};
                _ = reporter.event(.{ .file_progress = null });
            }
        } else |_| {
            cwd.deleteFile(io, partial) catch {};
            _ = reporter.event(.{ .file_progress = null });
        }
    }
    pull_chunks.removeState(io, partial);
}

const SingleDownloadResult = enum { ok, unauthorized_401, not_found_4xx, failed, cancelled };

fn readCurlTailStatus(io: std.Io, path: []const u8) ?u16 {
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return null;
    defer f.close(io);
    const size = (f.stat(io) catch return null).size;
    if (size == 0) return null;
    var buf: [16]u8 = undefined;
    const n = f.readPositionalAll(io, &buf, size -| buf.len) catch return null;
    const tail = buf[0..n];
    const cut = std.mem.lastIndexOfScalar(u8, tail, '\n') orelse return null;
    return parseCurlHttpCode(tail[cut + 1 ..]);
}

fn parseCurlHttpCode(raw: []const u8) ?u16 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len != 3) return null;
    if (!std.ascii.isDigit(trimmed[0]) or !std.ascii.isDigit(trimmed[1]) or !std.ascii.isDigit(trimmed[2])) return null;
    const code = std.fmt.parseInt(u16, trimmed, 10) catch return null;
    return if (code >= 100 and code <= 599) code else null;
}

fn curlDownloadSingleOnce(
    allocator: std.mem.Allocator,
    io: std.Io,
    url: []const u8,
    partial: []const u8,
    show_progress: bool,
    auth: HfAuth,
    reporter: Reporter,
) !SingleDownloadResult {
    var retry = hf_pull.CurlRetry{};
    while (true) {
        return curlDownloadTransfer(allocator, io, url, partial, show_progress, auth, reporter, &retry) catch |err| switch (err) {
            error.RetryTransfer => continue,
            else => return err,
        };
    }
}

fn curlDownloadTransfer(
    allocator: std.mem.Allocator,
    io: std.Io,
    url: []const u8,
    partial: []const u8,
    show_progress: bool,
    auth: HfAuth,
    reporter: Reporter,
    retry: *hf_pull.CurlRetry,
) !SingleDownloadResult {
    const tmp_dir = if (std.c.getenv("TMPDIR")) |t| std.mem.trimEnd(u8, std.mem.span(t), "/") else "/tmp";
    const seq = curl_out_seq.fetchAdd(1, .monotonic);
    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/sushi-dl-hdr-{d}-{d}.hdr", .{
        tmp_dir,
        std.c.getpid(),
        seq,
    });
    defer allocator.free(hdr_path);
    var hdr_file = std.Io.Dir.cwd().createFile(io, hdr_path, .{ .exclusive = true, .permissions = .fromMode(0o600) }) catch return .failed;
    hdr_file.close(io);
    defer std.Io.Dir.cwd().deleteFile(io, hdr_path) catch {};

    const status_path = try std.fmt.allocPrint(allocator, "{s}/sushi-dl-st-{d}-{d}.txt", .{
        tmp_dir,
        std.c.getpid(),
        seq,
    });
    defer allocator.free(status_path);
    var status_file = std.Io.Dir.cwd().createFile(io, status_path, .{ .exclusive = true, .permissions = .fromMode(0o600) }) catch return .failed;
    var status_open = true;
    defer {
        if (status_open) status_file.close(io);
        std.Io.Dir.cwd().deleteFile(io, status_path) catch {};
    }

    var argv = std.ArrayList([]const u8).empty;
    defer argv.deinit(allocator);
    try curlBaseArgs(&argv, allocator, auth);
    try argv.appendSlice(allocator, &.{ "-D", hdr_path, "-w", "%{http_code}", "--create-dirs", "-C", "-", "-o", partial });
    if (show_progress) {
        try argv.append(allocator, "--progress-bar");
    } else {
        try argv.append(allocator, "-sS");
    }
    try argv.append(allocator, url);

    var child = std.process.spawn(io, .{
        .argv = argv.items,
        .stdin = .ignore,
        .stdout = .{ .file = status_file },
        .stderr = if (show_progress) .inherit else .ignore,
    }) catch return .failed;
    status_file.close(io);
    status_open = false;
    const term = runCurlChild(io, &child, reporter) catch |err| switch (err) {
        error.PullCancelled => return .cancelled,
        else => return .failed,
    };
    const code = switch (term) {
        .exited => |code| code,
        else => return .failed,
    };
    if (code == 0) return .ok;
    const status_bytes = std.Io.Dir.cwd().readFileAlloc(io, status_path, allocator, .limited(64)) catch null;
    defer if (status_bytes) |b| allocator.free(b);
    const hdr_bytes = std.Io.Dir.cwd().readFileAlloc(io, hdr_path, allocator, .limited(256 * 1024)) catch null;
    defer if (hdr_bytes) |b| allocator.free(b);
    const http_status: ?u16 = (if (status_bytes) |b| parseCurlHttpCode(b) else null) orelse
        (if (hdr_bytes) |b| pull_chunks.parseFinalHttpStatus(b) else null);
    if (retry.again(io, code, http_status, reporter.stop)) return error.RetryTransfer;
    if (reporter.stop) |stop| if (stop.load(.monotonic)) return .cancelled;
    if (http_status == 401) return .unauthorized_401;
    if (http_status == 403 or http_status == 404) return .not_found_4xx;
    return .failed;
}

/// Download one file to `<dest_dir>/<file>` via parallel ranged curls (for large files when `connections > 1`)
/// or single-stream curl (`-C -` resume onto a .partial, atomic rename on success). `show_progress` renders
/// progress to stderr; the server-side pull passes false.
/// With `expect`, the partial's content id must match before it is renamed into place, else it is deleted
/// and the error is `DownloadCorrupt`.
fn curlDownload(allocator: std.mem.Allocator, io: std.Io, url: []const u8, dest_path: []const u8, show_progress: bool, expect: ?hf_pull.RepoFile, anon_fallback: *bool, reporter: Reporter, connections: u8) !void {
    const partial = try std.fmt.allocPrint(allocator, "{s}.partial", .{dest_path});
    defer allocator.free(partial);

    if (std.fs.path.dirname(dest_path)) |dir_name| {
        io_util.makeDirPath(io, dir_name) catch return error.DownloadFailed;
    }

    if (expect) |e| {
        const discarded = hf_pull.claimPartial(io, partial, e) catch false;
        if (discarded) reporter.say("restarted {s} from zero: its partial was for another revision", .{e.path});
    }

    const effective_conns = std.math.clamp(connections, model_settings.min_download_connections, model_settings.max_download_connections);
    const maybe_plan: ?pull_chunks.Plan = if (expect) |e|
        pull_chunks.Plan.compute(e.size, effective_conns, pull_chunks.parallelMinBytes(), pull_chunks.targetChunkBytes())
    else
        null;

    var use_single = true;
    if (maybe_plan) |plan| {
        switch (try curlDownloadParallel(allocator, io, url, partial, show_progress, expect.?, effective_conns, plan, anon_fallback, reporter)) {
            .done => use_single = false,
            .fallback_single => use_single = true,
        }
    }

    if (use_single) {
        reconcileParallelPartialForSingle(allocator, io, partial, expect, reporter);
        var auth = if (!anon_fallback.*) HfAuth.initProcess(allocator, io) catch return error.DownloadFailed else HfAuth{};
        defer auth.deinit(allocator, io);
        const first = try curlDownloadSingleOnce(allocator, io, url, partial, show_progress, auth, reporter);
        switch (first) {
            .ok => {},
            .cancelled => return error.PullCancelled,
            .unauthorized_401 => {
                if (!auth.hasToken()) return error.DownloadFailed;
                const retry = try curlDownloadSingleOnce(allocator, io, url, partial, show_progress, .{}, reporter);
                switch (retry) {
                    .ok => {
                        anon_fallback.* = true;
                        warnHfTokenRejectedOnce(reporter);
                    },
                    .cancelled => return error.PullCancelled,
                    .unauthorized_401, .not_found_4xx => return error.TokenRejected,
                    .failed => return error.DownloadFailed,
                }
            },
            .not_found_4xx, .failed => return error.DownloadFailed,
        }
    }

    // A stop asked for now waits for the verify: a complete partial is checked and kept, never left unverified.
    _ = reporter.event(.verifying);
    if (expect) |e| if (e.oid.len > 0 and !hf_pull.digestMatches(io, partial, e)) {
        hf_pull.dropPartial(io, partial);
        return error.DownloadCorrupt;
    };
    std.Io.Dir.renameAbsolute(partial, dest_path, io) catch return error.DownloadFailed;
    hf_pull.dropPartial(io, partial);
}

fn fileSizeAt(io: std.Io, dir_path: []const u8, rel: []const u8) ?u64 {
    if (dir_path.len == 0 or !std.fs.path.isAbsolute(dir_path)) return null;
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{}) catch return null;
    defer dir.close(io);
    const st = dir.statFile(io, rel, .{}) catch return null;
    if (st.kind != .file) return null;
    return st.size;
}

/// Sets the marker, which carries the repo being pulled (`pack_state.repoOf` reads it back), or clears it when `repo` is null.
fn setPullMarker(io: std.Io, dest_dir: []const u8, repo: ?[]const u8) !void {
    var dir = try std.Io.Dir.cwd().createDirPathOpen(io, dest_dir, .{});
    defer dir.close(io);
    if (repo) |r| {
        try dir.writeFile(io, .{ .sub_path = pack_state.pull_marker, .data = r });
    } else {
        dir.deleteFile(io, pack_state.pull_marker) catch |err| if (err != error.FileNotFound) return err;
    }
}

/// Download `resolved.repo` into `dest_dir` with up to `connections` (`1..16`) parallel ranged streams per large file.
/// A file already on disk is kept only when its content id matches the listing (the manifest of the last pull, or a
/// one-time hash of a folder without one); partials resume, and every download is verified before it is renamed into
/// place. Reports per-file progress.
pub fn pullRepo(allocator: std.mem.Allocator, io: std.Io, resolved: Resolved, dest_dir: []const u8, reporter: Reporter, show_progress: bool, connections: u8) !void {
    reporter.say("pulling manifest for {s}", .{resolved.repo});
    const base = hf_pull.endpoint();
    var anon_fallback = false;
    const files = fetchTreeFiles(allocator, io, base, resolved.repo, &anon_fallback, reporter) catch |err| {
        if (err == error.PullCancelled) return error.PullCancelled;
        if (err == error.InvalidTree) {
            reporter.say("error: unexpected listing for {s}", .{resolved.repo});
        } else if (err == error.TokenRejected) {
            reporter.say("{s}", .{hf_token_rejected_error});
        } else if (err == error.NotFound) {
            reporter.say("error: {s} was not found on Hugging Face: it may not be published yet (or it is private or gated: set HF_TOKEN or run `hf auth login`)", .{resolved.repo});
        } else {
            reporter.say("error: could not list {s} (it timed out or the connection failed; check the name, your network, or HF_TOKEN / `hf auth login` for gated repos)", .{resolved.repo});
        }
        return error.PullFailed;
    };
    defer freeRepoFiles(allocator, files);

    var wanted_files = std.ArrayList(hf_pull.RepoFile).empty;
    defer wanted_files.deinit(allocator);
    var total_bytes: u64 = 0;
    for (files) |f| {
        if (!wantedFile(f.path)) continue;
        try wanted_files.append(allocator, f);
        total_bytes += f.size;
    }
    const wanted = wanted_files.items.len;
    if (wanted == 0) {
        reporter.say("error: {s} has no downloadable model files", .{resolved.repo});
        return error.PullFailed;
    }
    reporter.say("{d} files, {d} MB total", .{ wanted, total_bytes / (1024 * 1024) });
    if (!reporter.event(.{ .listed = .{ .files = wanted, .bytes = total_bytes, .present = hf_pull.bytesPresent(io, dest_dir, wanted_files.items) } })) return error.PullCancelled;

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const old = hf_pull.readManifest(arena_state.allocator(), io, dest_dir);
    const actions = try allocator.alloc(hf_pull.Action, wanted);
    defer allocator.free(actions);
    var to_hash = std.ArrayList(hf_pull.RepoFile).empty;
    defer to_hash.deinit(allocator);
    var hash_slot = std.ArrayList(usize).empty;
    defer hash_slot.deinit(allocator);
    var dest = std.Io.Dir.cwd().createDirPathOpen(io, dest_dir, .{}) catch {
        reporter.say("error: cannot write to {s}", .{dest_dir});
        return error.PullFailed;
    };
    defer dest.close(io);
    for (wanted_files.items, actions, 0..) |f, *act, i| {
        act.* = hf_pull.decide(f, priorRow(io, dest, dest_dir, old, f.path), old != null, fileSizeAt(io, dest_dir, f.path));
        if (act.* == .hash) {
            try to_hash.append(allocator, f);
            try hash_slot.append(allocator, i);
        }
    }
    if (to_hash.items.len > 0) {
        reporter.say("checking {d} files already on disk…", .{to_hash.items.len});
        if (!reporter.event(.checking)) return error.PullCancelled;
        const match = try allocator.alloc(bool, to_hash.items.len);
        defer allocator.free(match);
        hf_pull.hashMatches(io, dest_dir, to_hash.items, match, reporter.stop);
        if (reporter.stop) |st| if (st.load(.monotonic)) return error.PullCancelled;
        for (match, hash_slot.items) |ok, i| actions[i] = if (ok) .skip else .download;
    }
    if (reporter.stop) |st| if (st.load(.monotonic)) return error.PullCancelled;
    // Write the marker only once mutation starts so cancelling during listing/checking leaves untouched packs loadable.
    setPullMarker(io, dest_dir, resolved.repo) catch {
        reporter.say("error: cannot write to {s}", .{dest_dir});
        return error.PullFailed;
    };
    // Files are replaced from here on: a manifest left behind would vouch for bytes that are about to change.
    hf_pull.removeManifest(io, dest_dir);

    for (wanted_files.items, actions, 1..) |*f, act, idx| {
        if (!reporter.event(.{ .file = .{ .index = idx, .path = f.path, .size = f.size, .skip = act == .skip } })) return error.PullCancelled;
        if (act == .skip) {
            reporter.say("[{d}/{d}] {s} — already complete", .{ idx, wanted, f.path });
            sealVerified(io, dest, reporter, f) catch return error.PullFailed;
            continue;
        }
        const dest_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dest_dir, f.path });
        defer allocator.free(dest_path);
        reporter.say("[{d}/{d}] pulling {s} ({d} MB)", .{ idx, wanted, f.path, f.size / (1024 * 1024) });
        const url = try hf_pull.hfUrl(allocator, base, "/{s}/resolve/main/{s}", .{ resolved.repo, f.path });
        defer allocator.free(url);
        curlDownload(allocator, io, url, dest_path, show_progress, f.*, &anon_fallback, reporter, connections) catch |err| {
            if (err == error.PullCancelled) return err;
            if (err == error.TokenRejected) {
                reporter.say("{s}", .{hf_token_rejected_error});
            } else if (err == error.DownloadCorrupt) {
                reporter.say("error: {s} does not match its Hugging Face checksum (partial deleted — rerun to download it again)", .{f.path});
            } else {
                reporter.say("error: download failed for {s} (partial kept — rerun to resume)", .{f.path});
            }
            return error.PullFailed;
        };
        sealVerified(io, dest, reporter, f) catch return error.PullFailed;
    }

    if (old) |m| {
        const gone = hf_pull.removeDropped(io, dest_dir, m, files);
        if (gone > 0) reporter.say("removed {d} files the repo no longer has", .{gone});
    }
    const commit = repoCommit(allocator, io, base, resolved.repo, !anon_fallback, reporter) catch return error.PullCancelled;
    defer if (commit) |c| allocator.free(c);
    hf_pull.writeManifest(allocator, io, dest_dir, .{ .repo = resolved.repo, .commit = commit orelse "", .files = wanted_files.items }) catch {
        reporter.say("error: cannot write {s}/{s}", .{ dest_dir, hf_pull.manifest_name });
        return error.PullFailed;
    };
    setPullMarker(io, dest_dir, null) catch {
        reporter.say("error: cannot finish {s}: remove {s}/{s} by hand", .{ resolved.repo, dest_dir, pack_state.pull_marker });
        return error.PullFailed;
    };
    reporter.say("success: {s} ready", .{resolved.repo});
}

/// The previous record's row for `path`, unless it cannot vouch for the file: a sealed file that no longer stats as the
/// record sealed it, or one a v1 record lists, which was never fingerprinted. That file is hashed (once, then sealed),
/// never skipped on the record's word.
fn priorRow(io: std.Io, dest: std.Io.Dir, dest_dir: []const u8, old: ?hf_pull.Manifest, path: []const u8) ?hf_pull.RepoFile {
    const row = (old orelse return null).find(io, dest_dir, path) orelse return null;
    if (row.seal == null and hf_pull.sealsPath(path)) return null;
    return if (hf_pull.sealCheck(io, dest, row) == .holds) row else null;
}

/// Records `f`'s stat now, right after its content was verified, unless it is a small text file a user edits by hand.
fn sealVerified(io: std.Io, dest: std.Io.Dir, reporter: Reporter, f: *hf_pull.RepoFile) !void {
    if (!hf_pull.sealsPath(f.path)) return;
    const st = dest.statFile(io, f.path, .{}) catch |err| {
        reporter.say("error: cannot read {s} after verifying it ({t})", .{ f.path, err });
        return err;
    };
    f.seal = hf_pull.Seal.of(st);
}

/// The commit the repo's main branch is at, or null when the API does not say. A stopped pull ends here as cancelled;
/// a lookup that failed says so, so a bound that fires is never a silent end.
fn repoCommit(allocator: std.mem.Allocator, io: std.Io, base: []const u8, repo: []const u8, use_auth: bool, reporter: Reporter) error{PullCancelled}!?[]u8 {
    const url = hf_pull.hfUrl(allocator, base, "/api/models/{s}", .{repo}) catch return null;
    defer allocator.free(url);
    const got = curlFetch(allocator, io, url, use_auth, reporter) catch |err| switch (err) {
        error.PullCancelled => return error.PullCancelled,
        else => {
            reporter.say("warning: could not read the revision of {s} (the pull's files are complete)", .{repo});
            return null;
        },
    };
    defer allocator.free(got);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, got, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const sha = parsed.value.object.get("sha") orelse return null;
    if (sha != .string) return null;
    return allocator.dupe(u8, sha.string) catch null;
}

/// A listed path is written under the pack folder, so one that could leave it is never taken.
fn wantedFile(path: []const u8) bool {
    return hf_pull.safeRelative(path) and shouldDownload(path);
}

// ── Commands ────────────────────────────────────────────────────────────

fn stderrReport(impl: *anyopaque, line: []const u8) void {
    _ = impl;
    log.info("{s}\n", .{line});
}

var stderr_reporter_dummy: u8 = 0;
const stderr_reporter = Reporter{ .impl = &stderr_reporter_dummy, .reportFn = &stderrReport };

pub const resolveRelativeDir = cli_parse.resolveRelativeDir;
pub const EnsureModelOptions = cli_parse.EnsureModelOptions;

/// Resolve + download-if-missing; returns the local model dir (owned).
/// Exits the process with a friendly message on unknown names, and on a repo of another org that is not
/// already on disk (downloads come from the `beamster` org only).
pub fn ensureModelAvailable(allocator: std.mem.Allocator, io: std.Io, name: []const u8) ![]u8 {
    return ensureModelAvailableWithOptions(allocator, io, name, .{});
}

pub fn ensureModelAvailableWithOptions(allocator: std.mem.Allocator, io: std.Io, name: []const u8, opts: EnsureModelOptions) ![]u8 {
    // A path that exists locally is used as-is.
    if (std.fs.path.isAbsolute(name)) return allocator.dupe(u8, name);
    if (resolveRelativeDir(allocator, io, name)) |abs| return abs;
    const resolved = resolveShortName(name) orelse {
        log.err("unknown model '{s}'\n", .{name});
        printKnownAliases(io);
        std.process.exit(1);
    };
    const root = try modelsRootPath(allocator, try io_util.requireHomeDir());
    defer allocator.free(root);
    if (catalogPackPath(io, allocator, root, resolved.repo)) |found| return found;
    const use_hf = opts.use_hf_cache orelse hfCacheEnabled(allocator, io, false);
    if (use_hf) {
        if (model_discovery.hfCachePackPathFromEnv(io, allocator, resolved.repo)) |found| return found;
    }
    if (!isBeamsterRepo(resolved.repo)) {
        if (!use_hf) {
            if (model_discovery.hfCachePackPathFromEnv(io, allocator, resolved.repo)) |found| {
                defer allocator.free(found);
                log.err("'{s}' is in your Hugging Face cache ({s}), which is off by default.\n", .{ name, found });
                log.err("Run with --hf-cache (or enable Hugging Face Hub cache in Settings) to use it.\n", .{});
                std.process.exit(1);
            }
        }
        refuseOrg(io, name);
    }
    const dest = try pullFolder(io, allocator, root, resolved.repo);
    errdefer allocator.free(dest);
    warnBelowTier(resolved.repo);
    const conns = model_settings.defaultDownloadConnections(allocator, io);
    try pullRepo(allocator, io, resolved, dest, stderr_reporter, true, conns);
    return dest;
}

fn refuseOrg(io: std.Io, name: []const u8) noreturn {
    log.err("'{s}' is not a Sushi pack: downloads come from the Hugging Face org {s} only\n", .{ name, HF_ORG });
    printKnownAliases(io);
    std.process.exit(1);
}

fn warnBelowTier(repo: []const u8) void {
    var buf: [256]u8 = undefined;
    if (tierWarning(&buf, repo, installedGb(status.getTotalMemBytes()))) |line| log.warn("{s}\n", .{line});
}

pub fn cmdPull(allocator: std.mem.Allocator, io: std.Io, args: PullArgs) !void {
    const name = args.model;
    const resolved = checkPullable(name) catch |err| switch (err) {
        error.UnknownModel => {
            log.err("unknown model '{s}'\n", .{name});
            printKnownAliases(io);
            std.process.exit(1);
        },
        error.NotBeamster => refuseOrg(io, name),
    };
    const root = try modelsRootPath(allocator, try io_util.requireHomeDir());
    defer allocator.free(root);
    const dir = try pullFolder(io, allocator, root, resolved.repo);
    defer allocator.free(dir);
    if (!pack_state.of(io, dir).loadable()) warnBelowTier(resolved.repo);
    const conns = args.connections orelse model_settings.defaultDownloadConnections(allocator, io);
    try pullRepo(allocator, io, resolved, dir, stderr_reporter, true, conns);
    log.info("model at {s}\n", .{dir});
    log.info("run it: sushi run {s}\n", .{name});
}

fn printKnownAliases(io: std.Io) void {
    _ = io;
    log.err("known short names (or beamster/<repo>):\n", .{});
    for (aliases()) |a| {
        if (a.is_default) {
            log.err("  {s} (= {s}:{s}) -> {s}\n", .{ a.name, a.name, a.tag, a.repo });
        } else {
            log.err("  {s}:{s} -> {s}\n", .{ a.name, a.tag, a.repo });
        }
    }
}

// ── List ────────────────────────────────────────────────────────────────

/// Sum of the blob sizes in a Hugging Face model document (`/api/models/<repo>?blobs=true`, `siblings`).
pub fn parseRepoSize(allocator: std.mem.Allocator, json: []const u8) !u64 {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, json, .{}) catch return error.InvalidModelInfo;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidModelInfo;
    const siblings = parsed.value.object.get("siblings") orelse return error.InvalidModelInfo;
    if (siblings != .array) return error.InvalidModelInfo;
    var total: u64 = 0;
    for (siblings.array.items) |item| {
        if (item != .object) continue;
        const size = item.object.get("size") orelse continue;
        if (size == .integer and size.integer > 0) total +|= @intCast(size.integer);
    }
    return total;
}

/// What asking Hugging Face about one repo returned: its size, "no such repo" (a pack not yet published),
/// rejected/expired token on a non-public repo, or nothing at all (no network, a timeout).
pub const FetchOutcome = union(enum) { size: u64, not_found, token_rejected, offline };

pub const CatalogRow = struct {
    alias: Alias,
    size: ?u64,
    downloaded: bool,
    published: bool = true,
    token_rejected: bool = false,
    update: ?pack_update_types.Available = null,
};

pub const SizeFetch = *const fn (ctx: *anyopaque, repo: []const u8) FetchOutcome;

/// One outcome per alias, in table order. False when the first repo gets no answer at all: Hugging Face
/// is unreachable, and asking the others would only repeat the wait.
pub fn fetchCatalogSizes(ctx: *anyopaque, fetch: SizeFetch, out: []FetchOutcome) bool {
    const list = aliases();
    std.debug.assert(out.len >= list.len);
    for (list, 0..) |a, i| {
        out[i] = fetch(ctx, a.repo);
        if (i == 0 and out[i] == .offline) return false;
    }
    return true;
}

/// The catalog table of `sushi list`: every published pack with its size, whether it is on disk, the verdict
/// for this Mac's RAM, and the recommended pack of each family marked.
pub fn writeCatalog(w: *std.Io.Writer, ram_gb: u64, rows: []const CatalogRow) !void {
    try w.print("This Mac: {d} GB\n\n", .{ram_gb});
    try w.print("{s: <30} {s: >9}  {s: <10}  {s}\n", .{ "PACK", "SIZE", "DOWNLOADED", "THIS MAC" });
    for (rows) |row| {
        var name_buf: [64]u8 = undefined;
        const name = std.fmt.bufPrint(&name_buf, "{s}:{s}", .{ row.alias.name, row.alias.tag }) catch row.alias.name;
        var size_buf: [32]u8 = undefined;
        const size = if (row.size) |bytes| formatSize(&size_buf, bytes) else "?";
        const recommended = if (recommendedAlias(row.alias.name, ram_gb)) |r| std.mem.eql(u8, r.tag, row.alias.tag) else false;
        const status_note: []const u8 = if (row.token_rejected)
            "  (HTTP 401: token rejected)"
        else if (!row.published)
            "  (not yet published)"
        else
            "";
        try w.print("{s: <30} {s: >9}  {s: <10}  {s}{s}{s}\n", .{
            name,
            size,
            if (row.downloaded) "yes" else "no",
            verdictFor(row.alias, ram_gb).label(),
            if (recommended) "  <- recommended" else "",
            status_note,
        });
        if (row.update) |u| {
            try w.writeAll("  ");
            try pack_update_types.listLine(w, u);
        }
    }
}

pub const offline_note = "note: could not reach huggingface.co; showing the local models only, with no sizes or recommendations\n";

fn fetchSizeViaCurl(ctx: *anyopaque, repo: []const u8) FetchOutcome {
    const env: *ListEnv = @ptrCast(@alignCast(ctx));
    const url = hf_pull.hfUrl(env.allocator, hf_pull.endpoint(), "/api/models/{s}?blobs=true", .{repo}) catch return .offline;
    defer env.allocator.free(url);
    const got = curlGetWithAuth(env.allocator, env.io, url, true, !env.anon_only, env.reporter) catch return .offline;
    defer env.allocator.free(got.body);
    if (got.anon_fallback) env.anon_only = true;
    return switch (got.kind) {
        .ok => .{ .size = parseRepoSize(env.allocator, got.body) catch return .offline },
        .not_found => .not_found,
        .token_rejected => .token_rejected,
        .failed => .offline,
    };
}

/// `sushi list` asks about pack updates unless the settings file's `pack_update_check` is off.
fn packChecksFor(file: *const model_settings.Settings) bool {
    return model_settings.server(file).pack_update_check orelse true;
}

fn packChecksOn(allocator: std.mem.Allocator, io: std.Io) bool {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    var file = model_settings.load(allocator, io, model_settings.defaultPath(&buf));
    defer file.deinit();
    return packChecksFor(&file);
}

const ListEnv = struct { allocator: std.mem.Allocator, io: std.Io, anon_only: bool = false, reporter: Reporter = stderr_reporter };

/// One repo's document for the server's Downloads catalog: its size for the page and its files for the space
/// pre-check, which bills the listed bytes a folder already holds instead of the folder's own bytes.
pub const RepoListing = struct { size: u64, files: []hf_pull.RepoFile };

pub const ListingOutcome = union(enum) { listed: RepoListing, not_found, offline };

pub fn fetchRepoListing(allocator: std.mem.Allocator, io: std.Io, repo: []const u8) ListingOutcome {
    var env = ListEnv{ .allocator = allocator, .io = io };
    return fetchListingViaCurl(&env, repo);
}

fn fetchListingViaCurl(ctx: *anyopaque, repo: []const u8) ListingOutcome {
    const env: *ListEnv = @ptrCast(@alignCast(ctx));
    const url = hf_pull.hfUrl(env.allocator, hf_pull.endpoint(), "/api/models/{s}?blobs=true", .{repo}) catch return .offline;
    defer env.allocator.free(url);
    const got = curlGetWithAuth(env.allocator, env.io, url, true, !env.anon_only, env.reporter) catch return .offline;
    defer env.allocator.free(got.body);
    if (got.anon_fallback) env.anon_only = true;
    switch (got.kind) {
        .ok => {},
        .not_found, .token_rejected => return .not_found,
        .failed => return .offline,
    }
    const files = parseRepoFiles(env.allocator, got.body) catch return .offline;
    var size: u64 = 0;
    for (files) |f| size +|= f.size;
    return .{ .listed = .{ .size = size, .files = files } };
}

/// The files a Hugging Face model document lists (`/api/models/<repo>?blobs=true`, `siblings`) and their sizes,
/// as the tree listing gives them to the pull.
pub fn parseRepoFiles(allocator: std.mem.Allocator, json: []const u8) ![]hf_pull.RepoFile {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidModelInfo;
    const siblings = parsed.value.object.get("siblings") orelse return error.InvalidModelInfo;
    if (siblings != .array) return error.InvalidModelInfo;
    var files: std.ArrayList(hf_pull.RepoFile) = .empty;
    errdefer {
        for (files.items) |f| allocator.free(f.path);
        files.deinit(allocator);
    }
    for (siblings.array.items) |item| {
        if (item != .object) continue;
        const name = item.object.get("rfilename") orelse continue;
        if (name != .string) continue;
        const size = item.object.get("size") orelse continue;
        if (size != .integer or size.integer <= 0) continue;
        const path = try allocator.dupe(u8, name.string);
        errdefer allocator.free(path);
        try files.append(allocator, .{ .path = path, .size = @intCast(size.integer) });
    }
    return files.toOwnedSlice(allocator);
}

/// The org's public Sushi repos, or null when Hugging Face gave no usable answer.
pub fn fetchOrgPacks(allocator: std.mem.Allocator, io: std.Io) ?[][]u8 {
    const url = hf_pull.hfUrl(allocator, hf_pull.endpoint(), "/api/models?author={s}&limit=500", .{HF_ORG}) catch return null;
    defer allocator.free(url);
    const got = curlGet(allocator, io, url, true, stderr_reporter) catch return null;
    defer allocator.free(got.body);
    if (got.kind != .ok) return null;
    return download_progress.parseOrgPacks(allocator, got.body, HF_ORG) catch null;
}

/// A catalog row from what the API said about the repo: a pack it does not return is listed as not yet
/// published (or HTTP 401 token rejected if an expired token failed even anonymously), without a size.
pub fn catalogRow(a: Alias, outcome: FetchOutcome, downloaded: bool) CatalogRow {
    return switch (outcome) {
        .size => |bytes| .{ .alias = a, .size = bytes, .downloaded = downloaded },
        .not_found => .{ .alias = a, .size = null, .downloaded = downloaded, .published = false },
        .token_rejected => .{ .alias = a, .size = null, .downloaded = downloaded, .published = false, .token_rejected = true },
        .offline => .{ .alias = a, .size = null, .downloaded = downloaded, .published = true },
    };
}

/// Where a catalog pack sits on disk, or null when it is not downloaded. Caller frees.
pub fn catalogPackPath(io: std.Io, allocator: std.mem.Allocator, root: []const u8, repo: []const u8) ?[]u8 {
    const org_path = std.fmt.allocPrint(allocator, "{s}/{s}", .{ std.mem.trimEnd(u8, root, "/"), repo }) catch return null;
    if (pack_state.of(io, org_path).loadable()) return org_path;
    allocator.free(org_path);
    // `hf download --local-dir ~/.sushi/models/<pack>` lands without the org folder.
    const slash = std.mem.indexOfScalar(u8, repo, '/') orelse return null;
    const flat_path = std.fmt.allocPrint(allocator, "{s}/{s}", .{ std.mem.trimEnd(u8, root, "/"), repo[slash + 1 ..] }) catch return null;
    if (pack_state.of(io, flat_path).loadable()) return flat_path;
    allocator.free(flat_path);
    return null;
}

/// The folder under `root`, in either layout, that says it holds `repo` while it cannot load (a pull of it stopped or
/// failed). Caller frees.
pub fn stoppedPackPath(io: std.Io, allocator: std.mem.Allocator, root: []const u8, repo: []const u8) ?[]u8 {
    const slash = std.mem.indexOfScalar(u8, repo, '/') orelse return null;
    const trimmed = std.mem.trimEnd(u8, root, "/");
    for ([_][]const u8{ repo, repo[slash + 1 ..] }) |rel| {
        const path = std.fmt.allocPrint(allocator, "{s}/{s}", .{ trimmed, rel }) catch return null;
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        if (pack_state.repoOf(arena_state.allocator(), io, path)) |held| {
            if (std.mem.eql(u8, held, repo)) return path;
        }
        allocator.free(path);
    }
    return null;
}

/// The folder a pull of `repo` fills under `root`: the finished pack's, else the one a stopped pull of it left, else
/// `<root>/<org>/<repo>`. Caller frees.
pub fn pullFolder(io: std.Io, allocator: std.mem.Allocator, root: []const u8, repo: []const u8) ![]u8 {
    if (catalogPackPath(io, allocator, root, repo)) |found| return found;
    if (stoppedPackPath(io, allocator, root, repo)) |stopped| return stopped;
    return std.fmt.allocPrint(allocator, "{s}/{s}", .{ std.mem.trimEnd(u8, root, "/"), repo });
}

const UpdateJob = struct {
    io: std.Io,
    path: []const u8,
    arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator),
    found: ?pack_update_types.Available = null,

    fn run(self: *UpdateJob) void {
        switch (host_http_call.packUpdateCheckPack(self.arena.allocator(), self.io, knownPacks(), self.path)) {
            .available => |a| self.found = a,
            else => {},
        }
    }
};

/// Whether a local model row (`name` as `list` prints it) is one of the catalog packs.
fn isCatalogName(name: []const u8) bool {
    for (aliases()) |a| {
        if (std.ascii.eqlIgnoreCase(a.repo, name)) return true;
        if (std.ascii.eqlIgnoreCase(a.repo[HF_ORG.len + 1 ..], name)) return true;
    }
    return false;
}

fn markSeen(sa: std.mem.Allocator, seen: *std.StringHashMapUnmanaged(void), name: []const u8) !void {
    const key = try sa.dupe(u8, name);
    errdefer sa.free(key);
    try seen.put(sa, key, {});
}

/// `sushi list` — the Sushi packs with this Mac's verdict, then the other models on disk under ~/.sushi/models
/// (and, when `--hf-cache` or `server.hf_cache` opts in, the Hugging Face Hub cache). With Hugging Face unreachable it
/// lists only the local models.
pub fn cmdList(allocator: std.mem.Allocator, io: std.Io, opts: ListOptions) !void {
    const root = try modelsRootPath(allocator, try io_util.requireHomeDir());
    defer allocator.free(root);
    const use_hf = hfCacheEnabled(allocator, io, opts.hf_cache);
    const hf_root = if (use_hf) model_discovery.hfHubCacheRoot(allocator) catch null else null;
    defer if (hf_root) |hr| allocator.free(hr);

    var out_buf: [4096]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const w = &stdout_w.interface;
    defer w.flush() catch {};

    const list = aliases();
    var env = ListEnv{ .allocator = allocator, .io = io };
    var outcomes: [max_aliases]FetchOutcome = undefined;
    const online = fetchCatalogSizes(&env, &fetchSizeViaCurl, outcomes[0..list.len]);
    const check_packs = online and packChecksOn(allocator, io);
    if (online) {
        var rows: [max_aliases]CatalogRow = undefined;
        var jobs: [max_aliases]?UpdateJob = @splat(null);
        var paths: [max_aliases]?[]u8 = @splat(null);
        var threads: [max_aliases]?std.Thread = @splat(null);
        defer for (jobs[0..list.len], paths[0..list.len]) |*j, p| {
            if (j.*) |*job| job.arena.deinit();
            if (p) |pp| allocator.free(pp);
        };
        for (list, 0..) |a, i| {
            paths[i] = catalogPackPath(io, allocator, root, a.repo) orelse
                if (hf_root) |hr| model_discovery.hfCachePackPath(io, allocator, hr, a.repo) else null;
            rows[i] = catalogRow(a, outcomes[i], paths[i] != null);
        }
        // Each downloaded pack asks Hugging Face for its revision at the same time, so a slow answer costs one wait.
        for (jobs[0..list.len], threads[0..list.len], paths[0..list.len]) |*j, *t, p| {
            if (!check_packs) break;
            const path = p orelse continue;
            j.* = .{ .io = io, .path = path };
            t.* = std.Thread.spawn(.{}, UpdateJob.run, .{&j.*.?}) catch null;
            if (t.* == null) j.*.?.run();
        }
        for (threads[0..list.len]) |t| if (t) |th| th.join();
        for (rows[0..list.len], jobs[0..list.len]) |*row, j| if (j) |job| {
            row.update = job.found;
        };
        try writeCatalog(w, installedGb(status.getTotalMemBytes()), rows[0..list.len]);
        try w.writeAll("\n");
    } else {
        try w.writeAll(offline_note);
    }

    var seen_arena = std.heap.ArenaAllocator.init(allocator);
    defer seen_arena.deinit();
    const sa = seen_arena.allocator();
    var seen: std.StringHashMapUnmanaged(void) = .empty;

    var count: usize = 0;
    const root_opened = try listLocalRoot(io, allocator, sa, w, root, opts, online, check_packs, &seen, &count);

    if (hf_root) |hr| if (!std.mem.eql(u8, hr, root)) {
        // Quiet `[discovery] skip ...` info lines so non-MLX / partial repos in the HF cache don't spam stderr.
        const prev_level = log.getLevel();
        if (@backingInt(prev_level) > @backingInt(log.Level.warn)) log.setLevel(.warn);
        defer log.setLevel(prev_level);
        if (model_discovery.discoverModels(io, allocator, hr)) |found_val| {
            var found = found_val;
            defer found.deinit();
            for (found.models) |m| {
                if (seen.contains(m.id)) continue;
                if (online and isCatalogName(m.id)) continue;
                var leaf = std.Io.Dir.openDirAbsolute(io, m.path, .{ .iterate = true }) catch continue;
                defer leaf.close(io);
                try markSeen(sa, &seen, m.id);
                try printLocalHeader(w, count);
                try printModelRowAt(io, allocator, w, &leaf, m.id, m.path, check_packs);
                count += 1;
            }
        } else |_| {}
    };

    if (count == 0 and !online) {
        if (!root_opened) {
            try w.print("no models yet (looked in {s})\n", .{root});
            // A build whose archs ship no pack yet (e.g. Mistral 5 alone) has no name to suggest.
            if (list.len > 0) try w.print("try: sushi pull {s}\n", .{list[0].name});
        } else if (list.len > 0) {
            try w.print("(none) — try: sushi pull {s}\n", .{list[0].name});
        } else {
            try w.writeAll("(none)\n");
        }
    }
}

fn listLocalRoot(
    io: std.Io,
    allocator: std.mem.Allocator,
    sa: std.mem.Allocator,
    w: *std.Io.Writer,
    root: []const u8,
    opts: ListOptions,
    online: bool,
    check_packs: bool,
    seen: *std.StringHashMapUnmanaged(void),
    count: *usize,
) !bool {
    var dir = std.Io.Dir.openDirAbsolute(io, root, .{ .iterate = true }) catch return false;
    defer dir.close(io);
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (!treeEntryDescends(entry.kind)) continue;
        if (entry.name.len == 0 or entry.name[0] == '.') continue;
        if (!opts.include_fixtures and model_discovery.isFixturesDirName(entry.name)) continue;
        var sub = dir.openDir(io, entry.name, .{ .iterate = true }) catch continue;
        defer sub.close(io);
        if (isModelDir(io, &sub)) {
            try markSeen(sa, seen, entry.name);
            if (online and isCatalogName(entry.name)) continue;
            try printLocalHeader(w, count.*);
            try printModelRow(io, allocator, w, &sub, entry.name, root, check_packs);
            count.* += 1;
            continue;
        }
        // org/ level: one more hop down.
        var sub_it = sub.iterate();
        while (sub_it.next(io) catch null) |sub_entry| {
            if (!treeEntryDescends(sub_entry.kind)) continue;
            if (sub_entry.name.len == 0 or sub_entry.name[0] == '.') continue;
            if (!opts.include_fixtures and model_discovery.isFixturesDirName(sub_entry.name)) continue;
            var leaf = sub.openDir(io, sub_entry.name, .{ .iterate = true }) catch continue;
            defer leaf.close(io);
            if (!isModelDir(io, &leaf)) continue;
            var name_buf: [512]u8 = undefined;
            const full = std.fmt.bufPrint(&name_buf, "{s}/{s}", .{ entry.name, sub_entry.name }) catch continue;
            try markSeen(sa, seen, full);
            if (online and isCatalogName(full)) continue;
            try printLocalHeader(w, count.*);
            try printModelRow(io, allocator, w, &leaf, full, root, check_packs);
            count.* += 1;
        }
    }
    return true;
}

fn printLocalHeader(w: *std.Io.Writer, count: usize) !void {
    if (count == 0) try w.print("{s: <56} {s: <12} {s: >10}\n", .{ "NAME", "TYPE", "SIZE" });
}

/// A tree-walk entry worth descending into: a real directory OR a symlink
/// (a checkpoint moved to an external drive and linked back — the H3 mirrors
/// live that way; openDir resolves the link, and model_discovery's own walk
/// already accepts both kinds).
fn treeEntryDescends(kind: std.Io.File.Kind) bool {
    return kind == .directory or kind == .sym_link;
}

fn isModelDir(io: std.Io, dir: *std.Io.Dir) bool {
    const st = dir.statFile(io, "config.json", .{}) catch return false;
    return st.kind == .file;
}

fn printModelRow(io: std.Io, allocator: std.mem.Allocator, w: *std.Io.Writer, dir: *std.Io.Dir, name: []const u8, root: []const u8, check_updates: bool) !void {
    const abs = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, name });
    defer allocator.free(abs);
    return printModelRowAt(io, allocator, w, dir, name, abs, check_updates);
}

fn printModelRowAt(io: std.Io, allocator: std.mem.Allocator, w: *std.Io.Writer, dir: *std.Io.Dir, name: []const u8, abs: []const u8, check_updates: bool) !void {
    const bytes = dirBytesOneLevel(io, dir);
    const state = pack_state.of(io, abs);
    var size_buf: [32]u8 = undefined;
    try w.print("{s: <56} {s: <12} {s: >10}\n", .{ name, localRowType(io, allocator, abs, &state), formatSize(&size_buf, bytes) });
    if (!state.loadable()) {
        try w.print("  {s}\n", .{state.reason()});
        return;
    }
    if (!check_updates) return;
    var arena_state: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena_state.deinit();
    switch (host_http_call.packUpdateCheckPack(arena_state.allocator(), io, knownPacks(), abs)) {
        .available => |u| {
            try w.writeAll("  ");
            try pack_update_types.listLine(w, u);
        },
        else => {},
    }
}

/// The TYPE of a local row: what serving would classify a loadable folder as (chat, drafter, unsupported), and the
/// state of one that cannot load (partial, changed), so the list never calls an unfinished pack a chat model.
fn localRowType(io: std.Io, allocator: std.mem.Allocator, abs: []const u8, state: *const pack_state.State) []const u8 {
    if (!state.loadable()) return state.label();
    const kind = model_discovery.classifyModelPath(io, allocator, abs) orelse return "?";
    return kind.label();
}

/// Sum file bytes in a model dir INCLUDING one level of subdirectories —
/// media bundles keep their weights in transformer/ vae/ text_encoder/ etc.
/// (the same one-level layout assumption `pack_state` makes). Top-level-
/// only summing showed a 7 GB FLUX bundle as "6 KB".
fn dirBytesOneLevel(io: std.Io, dir: *std.Io.Dir) u64 {
    var bytes: u64 = 0;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        switch (entry.kind) {
            .file, .sym_link => {
                const st = dir.statFile(io, entry.name, .{}) catch continue;
                if (st.kind == .file) bytes += @intCast(st.size);
            },
            .directory => {
                var sub = dir.openDir(io, entry.name, .{ .iterate = true }) catch continue;
                defer sub.close(io);
                var sit = sub.iterate();
                while (sit.next(io) catch null) |se| {
                    if (se.kind != .file and se.kind != .sym_link) continue;
                    const st = sub.statFile(io, se.name, .{}) catch continue;
                    if (st.kind != .file) continue;
                    bytes += @intCast(st.size);
                }
            },
            else => {},
        }
    }
    return bytes;
}

pub fn formatSize(buf: []u8, bytes: u64) []const u8 {
    const gb = 1024 * 1024 * 1024;
    const mb = 1024 * 1024;
    if (bytes >= gb) {
        const whole = bytes / gb;
        const tenth = (bytes % gb) * 10 / gb;
        return std.fmt.bufPrint(buf, "{d}.{d} GB", .{ whole, tenth }) catch "?";
    }
    if (bytes >= mb) return std.fmt.bufPrint(buf, "{d} MB", .{bytes / mb}) catch "?";
    return std.fmt.bufPrint(buf, "{d} KB", .{bytes / 1024}) catch "?";
}

/// The post-load line `sushi run` prints, from the status getters:
/// `real_bytes` is THIS process's physical footprint (Activity Monitor's
/// "Real Memory" — what the load just grew), `free_bytes` is what the system
/// would grant a new large allocation, `total_bytes` is physical RAM.
pub fn formatMemorySummary(buf: []u8, real_bytes: u64, free_bytes: u64, total_bytes: u64) ![]const u8 {
    var real_sz: [24]u8 = undefined;
    var free_sz: [24]u8 = undefined;
    var total_sz: [24]u8 = undefined;
    return std.fmt.bufPrint(buf, "[mem] real {s}, free {s}, total {s}", .{
        formatSize(&real_sz, real_bytes),
        formatSize(&free_sz, free_bytes),
        formatSize(&total_sz, total_bytes),
    });
}

// ── REPL (sushi run) ────────────────────────────────────────────────
//
// The REPL is deliberately a real HTTP client against the server's own
// /v1/chat/completions endpoint (streaming SSE) — it dogfoods the API on
// every keystroke instead of poking internal functions.

pub const Turn = cli_parse.Turn;
pub const Think = cli_parse.Think;
pub const ReplOptions = cli_parse.ReplOptions;

pub fn replToolsJson(o: ReplOptions, vision: bool) ?[]const u8 {
    return if (o.tools) repl_tools.definitionsJson(vision, o.edit) else null;
}

fn nonEmpty(s: ?[]const u8) ?[]const u8 {
    const v = s orelse return null;
    return if (v.len > 0) v else null;
}

pub fn resolveReplApiKeyWithEnv(explicit: ?[]const u8, global_key: ?[]const u8, env_key: ?[]const u8) ?[]const u8 {
    return nonEmpty(explicit) orelse nonEmpty(global_key) orelse nonEmpty(env_key);
}

/// Resolves the API key for local `sushi run` / REPL HTTP requests: explicit option, else server launch
/// `--api-key`/`--api-key-env`, else `SUSHI_API_KEY` environment variable.
pub fn resolveReplApiKey(explicit: ?[]const u8) ?[]const u8 {
    const env_val: ?[]const u8 = if (std.c.getenv("SUSHI_API_KEY")) |v| std.mem.span(v) else null;
    return resolveReplApiKeyWithEnv(explicit, @import("server_state.zig").shared().g_api_key, env_val);
}

/// The one switch for prompt-lookup drafts in MTP rounds; `--no-mtp` is a separate flag and never implies it.
pub fn isNoMtpLookupFlag(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--no-mtp-lookup");
}

pub const parseToolSwitch = cli_parse.parseToolSwitch;

pub const ToolCommand = union(enum) { show, set: bool, refuse: []const u8 };

/// `/tool [on|off]`; null when the line is not that command.
pub fn parseToolCommand(line: []const u8) ?ToolCommand {
    const word = commandArg(line, "/tool") orelse return null;
    if (word.len == 0) return .show;
    return .{ .set = parseToolSwitch(word) orelse return .{ .refuse = word } };
}

/// `/edit [on|off]`: the same switch as `/tool`, for the file-writing pair.
pub fn parseEditCommand(line: []const u8) ?ToolCommand {
    const word = commandArg(line, "/edit") orelse return null;
    if (word.len == 0) return .show;
    return .{ .set = parseToolSwitch(word) orelse return .{ .refuse = word } };
}

/// `/image <path>`: the raw argument ("" when missing), null for other lines.
pub fn parseImageCommand(line: []const u8) ?[]const u8 {
    return commandArg(line, "/image");
}

/// `/cd [folder]`: the raw argument ("" when missing), null for other lines.
pub fn parseCdCommand(line: []const u8) ?[]const u8 {
    return commandArg(line, "/cd");
}

fn commandArg(line: []const u8, name: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, line, name)) return null;
    const rest = line[name.len..];
    if (rest.len > 0 and rest[0] != ' ') return null;
    return std.mem.trim(u8, rest, " \t");
}

/// A path as a terminal pastes it: surrounding quotes dropped, `\ ` unescaped.
pub fn unquotePath(allocator: std.mem.Allocator, arg: []const u8) ![]u8 {
    if (arg.len >= 2 and (arg[0] == '\'' or arg[0] == '"') and arg[arg.len - 1] == arg[0])
        return allocator.dupe(u8, arg[1 .. arg.len - 1]);
    var out = try std.ArrayList(u8).initCapacity(allocator, arg.len);
    errdefer out.deinit(allocator);
    var i: usize = 0;
    while (i < arg.len) : (i += 1) {
        if (arg[i] == '\\' and i + 1 < arg.len) i += 1;
        out.appendAssumeCapacity(arg[i]);
    }
    return out.toOwnedSlice(allocator);
}

pub const ThinkFlag = cli_parse.ThinkFlag;
pub const parseThinkFlag = cli_parse.parseThinkFlag;

pub const ThinkCommand = union(enum) { show, set: Think, refuse: []const u8 };

/// `/think [effort]`; null when the line is not that command. An empty
/// `accepted` (the server listed none) leaves the whole vocabulary to the server.
pub fn parseThinkCommand(line: []const u8, accepted: []const effort_mod.EffortArm) ?ThinkCommand {
    if (!std.mem.startsWith(u8, line, "/think")) return null;
    const rest = line["/think".len..];
    if (rest.len > 0 and rest[0] != ' ') return null;
    const word = std.mem.trim(u8, rest, " \t");
    if (word.len == 0) return .show;
    const e = effort_mod.parseEffort(word) orelse return .{ .refuse = word };
    return .{ .set = .{ .effort = acceptedEffort(e, accepted) orelse return .{ .refuse = word } } };
}

/// The effort `e` selects among the server's listed words (`effort_mod.selectEffort`); null = refused.
pub fn acceptedEffort(e: effort_mod.Effort, accepted: []const effort_mod.EffortArm) ?effort_mod.Effort {
    if (accepted.len == 0) return e;
    return effort_mod.selectEffort(accepted, e);
}

const writeEffortOptions = cli_parse.writeEffortOptions;
pub const writeEffortRefusal = cli_parse.writeEffortRefusal;

/// The server's `[effort]` line, when `/think` re-routed `asked`. False when the word was accepted as itself.
pub fn writeEffortReroute(w: *std.Io.Writer, model_id: []const u8, asked: effort_mod.Effort, accepted: []const effort_mod.EffortArm) !bool {
    if (accepted.len == 0) return false;
    const pick = effort_mod.selectEffortPick(accepted, asked) orelse return false;
    const from = pick.rerouted_from orelse return false;
    try w.print("[effort] " ++ effort_mod.effort_reroute_notice ++ "\n", .{ model_id, @tagName(from), @tagName(pick.effort) });
    return true;
}

fn writeEffortNoticeText(w: *std.Io.Writer, notice: []const u8) !void {
    if (notice.len == 0) return;
    try w.print("[effort] {s}\n", .{notice});
}

pub fn writeThinkSetting(w: *std.Io.Writer, think: Think, accepted: []const effort_mod.Effort) !void {
    try w.writeAll("thinking: ");
    try w.writeAll(switch (think) {
        .model_default => "model default",
        .on => "on",
        .effort => |e| @tagName(e),
    });
    try w.writeAll(" (options: ");
    try writeEffortOptions(w, accepted);
    try w.writeByte(')');
}

pub const ModelEfforts = struct {
    id: []u8,
    /// Empty when the row lists none.
    efforts: []effort_mod.Effort,
    arms: effort_mod.Arms = .{},
    /// The row lists the `vision` capability.
    vision: bool = false,

    pub fn deinit(self: ModelEfforts, allocator: std.mem.Allocator) void {
        allocator.free(self.id);
        allocator.free(self.efforts);
    }
};

/// The first `/v1/models` row (the default model): its id and `reasoning_efforts`.
pub fn parseModelEfforts(allocator: std.mem.Allocator, body: []const u8) !ModelEfforts {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    defer parsed.deinit();
    const data = if (parsed.value == .object) parsed.value.object.get("data") else null;
    if (data == null or data.? != .array or data.?.array.items.len == 0 or data.?.array.items[0] != .object) return error.ReplNoModel;
    const row = data.?.array.items[0].object;
    const id = if (row.get("id")) |v| (if (v == .string) v.string else "") else "";
    var efforts = std.ArrayList(effort_mod.Effort).empty;
    errdefer efforts.deinit(allocator);
    if (row.get("reasoning_efforts")) |list| if (list == .array) for (list.array.items) |v| {
        if (v != .string) continue;
        if (effort_mod.parseEffort(v.string)) |e| try efforts.append(allocator, e);
    };
    const arch: ?[]const u8 = blk: {
        if (row.get("meta")) |mv| if (mv == .object) if (mv.object.get("architecture")) |av| if (av == .string and av.string.len > 0) break :blk av.string;
        if (row.get("architecture")) |av| if (av == .string and av.string.len > 0) break :blk av.string;
        break :blk null;
    };
    var vision = false;
    if (row.get("capabilities")) |caps| if (caps == .array) for (caps.array.items) |v| {
        if (v == .string and std.mem.eql(u8, v.string, "vision")) vision = true;
    };
    const efforts_owned = try efforts.toOwnedSlice(allocator);
    errdefer allocator.free(efforts_owned);
    return .{ .id = try allocator.dupe(u8, id), .efforts = efforts_owned, .arms = effort_mod.armsForOffered(arch, efforts_owned), .vision = vision };
}

pub const buildReplChatBody = cli_parse.buildReplChatBody;
pub const PromptSampling = cli_parse.PromptSampling;

/// The server's own `timings` for a turn; a client cannot time our stream.
pub const ReplStats = struct {
    /// Whole prompt, cached prefix included.
    prompt_n: u64 = 0,
    cached_n: u64 = 0,
    /// Over the tokens actually prefilled (prompt_n - cached_n).
    prompt_per_second: f64 = 0,
    eval_count: u64 = 0,
    eval_duration_ns: u64 = 0,
};

pub const ToolCall = struct {
    /// Position in the assistant turn; stream deltas with the same index extend one call.
    index: usize = 0,
    id: []u8,
    name: []u8,
    arguments: []u8,

    pub fn deinit(c: ToolCall, allocator: std.mem.Allocator) void {
        allocator.free(c.id);
        allocator.free(c.name);
        allocator.free(c.arguments);
    }
};

fn freeToolCalls(allocator: std.mem.Allocator, calls: []ToolCall) void {
    for (calls) |c| c.deinit(allocator);
    allocator.free(calls);
}

pub const ReplDelta = struct {
    /// Owned by caller.
    content: []u8,
    /// Owned by caller; the thought, streamed before the answer.
    reasoning: ?[]u8 = null,
    done: bool,
    stats: ReplStats = .{},
    err: ?[]u8 = null,
    /// Owned by caller.
    tool_calls: []ToolCall = &.{},

    pub fn deinit(d: ReplDelta, allocator: std.mem.Allocator) void {
        allocator.free(d.content);
        if (d.reasoning) |r| allocator.free(r);
        if (d.err) |e| allocator.free(e);
        freeToolCalls(allocator, d.tool_calls);
    }
};

/// One model reply: the streamed text and the tool calls it ended with.
pub const Reply = struct {
    content: []u8,
    tool_calls: []ToolCall,

    pub fn deinit(r: Reply, allocator: std.mem.Allocator) void {
        allocator.free(r.content);
        freeToolCalls(allocator, r.tool_calls);
    }
};

fn dupeJsonString(allocator: std.mem.Allocator, v: ?std.json.Value) ![]u8 {
    return allocator.dupe(u8, if (v) |s| (if (s == .string) s.string else "") else "");
}

fn parseToolCallDeltas(allocator: std.mem.Allocator, list: std.json.Value) ![]ToolCall {
    if (list != .array) return &.{};
    var calls = std.ArrayList(ToolCall).empty;
    errdefer {
        for (calls.items) |c| c.deinit(allocator);
        calls.deinit(allocator);
    }
    for (list.array.items, 0..) |item, i| {
        if (item != .object) continue;
        const f = item.object.get("function");
        const fo: ?std.json.ObjectMap = if (f) |v| (if (v == .object) v.object else null) else null;
        const id = try dupeJsonString(allocator, item.object.get("id"));
        errdefer allocator.free(id);
        const name = try dupeJsonString(allocator, if (fo) |o| o.get("name") else null);
        errdefer allocator.free(name);
        const args = try dupeJsonString(allocator, if (fo) |o| o.get("arguments") else null);
        errdefer allocator.free(args);
        const index = jsonCount(item.object.get("index"));
        try calls.append(allocator, .{ .index = if (item.object.get("index") != null) index else i, .id = id, .name = name, .arguments = args });
    }
    return calls.toOwnedSlice(allocator);
}

/// `[prefill P tok (C cached), R tok/s | N tokens, D tok/s]`; either half drops
/// out when the server did not report it, "" when neither was reported.
pub fn formatReplStats(buf: []u8, s: ReplStats) []const u8 {
    var w: std.Io.Writer = .fixed(buf);
    const has_prefill = s.prompt_n > 0;
    const has_decode = s.eval_count > 0 and s.eval_duration_ns > 0;
    if (!has_prefill and !has_decode) return "";
    w.writeByte('[') catch return "";
    if (has_prefill) {
        w.print("prefill {d} tok", .{s.prompt_n -| s.cached_n}) catch return "";
        if (s.cached_n > 0) w.print(" ({d} cached)", .{s.cached_n}) catch return "";
        if (s.prompt_per_second > 0) w.print(", {d:.1} tok/s", .{s.prompt_per_second}) catch return "";
        if (has_decode) w.writeAll(" | ") catch return "";
    }
    if (has_decode) {
        const tok_s = @as(f64, @floatFromInt(s.eval_count)) * 1e9 / @as(f64, @floatFromInt(s.eval_duration_ns));
        w.print("{d} tokens, {d:.1} tok/s", .{ s.eval_count, tok_s }) catch return "";
    }
    w.writeByte(']') catch return "";
    return w.buffered();
}

/// One SSE line from /v1/chat/completions → the piece the REPL prints.
/// Non-event lines (blank, `:` comments) return null.
pub fn parseReplLine(allocator: std.mem.Allocator, line: []const u8) ?ReplDelta {
    const trimmed = std.mem.trimEnd(u8, line, "\r");
    if (!std.mem.startsWith(u8, trimmed, "data:")) return null;
    const payload = std.mem.trim(u8, trimmed["data:".len..], " ");
    if (std.mem.eql(u8, payload, "[DONE]")) return .{ .content = allocator.dupe(u8, "") catch return null, .done = true };
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, payload, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const root = parsed.value.object;
    if (root.get("error")) |e| if (e != .null) {
        const msg = switch (e) {
            .string => |str| str,
            .object => |o| if (o.get("message")) |m| (if (m == .string) m.string else "error") else "error",
            else => "error",
        };
        return .{
            .content = allocator.dupe(u8, "") catch return null,
            .done = true,
            .err = allocator.dupe(u8, msg) catch return null,
        };
    };
    var content: []const u8 = "";
    var reasoning: ?[]const u8 = null;
    var tool_calls: []ToolCall = &.{};
    if (root.get("choices")) |choices| {
        if (choices == .array and choices.array.items.len > 0 and choices.array.items[0] == .object) {
            if (choices.array.items[0].object.get("delta")) |d| {
                if (d == .object) if (d.object.get("content")) |c| {
                    if (c == .string) content = c.string;
                };
                if (d == .object) if (d.object.get("reasoning_content")) |c| {
                    if (c == .string and c.string.len > 0) reasoning = c.string;
                };
                if (d == .object) if (d.object.get("tool_calls")) |list| {
                    tool_calls = parseToolCallDeltas(allocator, list) catch return null;
                };
            }
        }
    }
    var stats: ReplStats = .{};
    if (root.get("timings")) |t| if (t == .object) {
        stats.prompt_n = jsonCount(t.object.get("prompt_n"));
        stats.cached_n = jsonCount(t.object.get("cached_n"));
        stats.prompt_per_second = jsonNumber(t.object.get("prompt_per_second"));
        stats.eval_count = jsonCount(t.object.get("predicted_n"));
        const ms = jsonNumber(t.object.get("predicted_ms"));
        const ns = ms * 1e6;
        if (std.math.isFinite(ns) and ns > 0 and ns < @as(f64, @floatFromInt(std.math.maxInt(u64)))) {
            stats.eval_duration_ns = @intFromFloat(ns);
        }
    };
    const reasoning_owned = if (reasoning) |r| allocator.dupe(u8, r) catch {
        freeToolCalls(allocator, tool_calls);
        return null;
    } else null;
    return .{
        .content = allocator.dupe(u8, content) catch {
            if (reasoning_owned) |r| allocator.free(r);
            freeToolCalls(allocator, tool_calls);
            return null;
        },
        .reasoning = reasoning_owned,
        .done = false,
        .stats = stats,
        .tool_calls = tool_calls,
    };
}

fn jsonCount(v: ?std.json.Value) u64 {
    const n = v orelse return 0;
    return if (n == .integer and n.integer > 0) @intCast(n.integer) else 0;
}

fn jsonNumber(v: ?std.json.Value) f64 {
    const n = v orelse return 0;
    return switch (n) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => 0,
    };
}

pub const max_tool_rounds = 8;

pub const tool_cap_nudge = "You have used every tool round for this question. Answer now from the results above, without calling tools.";

/// Where a tool turn's requests go and its tool calls run; stubbed in tests.
pub const TurnDriver = struct {
    ptr: *anyopaque,
    complete: *const fn (ptr: *anyopaque, body: []const u8) anyerror!Reply,
    runTool: *const fn (ptr: *anyopaque, name: []const u8, args_json: []const u8) anyerror!repl_tools.Output,
};

/// Answers the user turn at the end of `history`: requests, runs the tool
/// calls, appends their results, and repeats until the model answers without
/// one. `tools` null offers none.
pub fn runToolTurn(allocator: std.mem.Allocator, history: *std.ArrayList(Turn), think: Think, tools: ?[]const u8, driver: TurnDriver) !void {
    var round: usize = 0;
    while (true) : (round += 1) {
        const offered = if (round < max_tool_rounds) tools else null;
        if (tools != null and round == max_tool_rounds) {
            try history.ensureUnusedCapacity(allocator, 1);
            history.appendAssumeCapacity(.{ .role = "user", .content = try allocator.dupe(u8, tool_cap_nudge) });
        }
        const body = try buildReplChatBody(allocator, history.items, think, offered);
        defer allocator.free(body);
        const reply = try driver.complete(driver.ptr, body);
        if (offered == null or reply.tool_calls.len == 0) {
            freeToolCalls(allocator, reply.tool_calls);
            errdefer allocator.free(reply.content);
            try history.append(allocator, .{ .role = "assistant", .content = reply.content });
            return;
        }
        defer freeToolCalls(allocator, reply.tool_calls);
        {
            errdefer allocator.free(reply.content);
            const calls_json = try toolCallsJson(allocator, reply.tool_calls);
            errdefer allocator.free(calls_json);
            try history.append(allocator, .{ .role = "assistant", .content = reply.content, .tool_calls_json = calls_json });
        }

        var images = std.ArrayList([]const u8).empty;
        defer {
            for (images.items) |i| allocator.free(i);
            images.deinit(allocator);
        }
        for (reply.tool_calls) |call| {
            const out = try driver.runTool(driver.ptr, call.name, call.arguments);
            if (out.image) |img| {
                images.append(allocator, img) catch |err| {
                    out.deinit(allocator);
                    return err;
                };
            }
            errdefer allocator.free(out.text);
            const id = try allocator.dupe(u8, call.id);
            errdefer allocator.free(id);
            try history.append(allocator, .{ .role = "tool", .content = out.text, .tool_call_id = id });
        }
        // The server shows a model only the images of user turns.
        if (images.items.len > 0) {
            const text = try std.fmt.allocPrint(allocator, "(the image{s} from the tool results above)", .{if (images.items.len > 1) "s" else ""});
            errdefer allocator.free(text);
            const owned = try images.toOwnedSlice(allocator);
            errdefer {
                for (owned) |i| allocator.free(i);
                allocator.free(owned);
            }
            try history.append(allocator, .{ .role = "user", .content = text, .images = owned });
        }
    }
}

/// An assistant turn's OpenAI `tool_calls` array.
fn toolCallsJson(allocator: std.mem.Allocator, calls: []const ToolCall) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.append(allocator, '[');
    for (calls, 0..) |c, i| {
        if (i > 0) try out.append(allocator, ',');
        try out.appendSlice(allocator, "{\"id\":");
        try json_text.appendJsonString(allocator, &out, c.id);
        try out.appendSlice(allocator, ",\"type\":\"function\",\"function\":{\"name\":");
        try json_text.appendJsonString(allocator, &out, c.name);
        try out.appendSlice(allocator, ",\"arguments\":");
        try json_text.appendJsonString(allocator, &out, c.arguments);
        try out.appendSlice(allocator, "}}");
    }
    try out.append(allocator, ']');
    return out.toOwnedSlice(allocator);
}

/// Interactive loop on the calling thread. Waits for the server to answer
/// /health, then reads prompts from stdin and streams /v1/chat/completions.
/// Returns when the user exits (/bye or EOF); caller shuts the server down.
pub fn runRepl(allocator: std.mem.Allocator, io: std.Io, port: u16, launch: ReplOptions) !void {
    var opts = launch;
    const health_url = try std.fmt.allocPrint(allocator, "http://127.0.0.1:{d}/health", .{port});
    defer allocator.free(health_url);
    // Big checkpoints take a while to fault in; poll patiently.
    var waited_ms: u64 = 0;
    var ready = false;
    while (waited_ms < 15 * 60 * 1000) {
        if (host_http_call.http_fetch(allocator, io, .{ .method = .GET, .url = health_url, .max_body_bytes = 64 * 1024 })) |response| {
            defer response.deinit(allocator);
            if (response.status == 200) {
                ready = true;
                break;
            }
        } else |_| {}
        std.Io.sleep(io, .fromMilliseconds(500), .real) catch {};
        waited_ms += 500;
    }
    if (!ready) return error.ReplServerNotReady;

    const chat_url = try std.fmt.allocPrint(allocator, "http://127.0.0.1:{d}/v1/chat/completions", .{port});
    defer allocator.free(chat_url);

    var out_buf: [4096]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const w = &stdout_w.interface;

    const api_key = resolveReplApiKey(opts.api_key);

    const models_url = try std.fmt.allocPrint(allocator, "http://127.0.0.1:{d}/v1/models", .{port});
    defer allocator.free(models_url);
    const models_info: ?ModelEfforts = fetchReplModels(allocator, io, models_url, api_key);
    defer if (models_info) |m| m.deinit(allocator);
    const accepted: []const effort_mod.Effort = if (models_info) |m| m.efforts else &.{};
    const arms: []const effort_mod.EffortArm = if (models_info) |m| m.arms.slice() else &.{};
    var think = opts.think;
    if (think == .effort) {
        const asked = think.effort;
        think = .{ .effort = acceptedEffort(asked, arms) orelse {
            try writeEffortRefusal(w, @tagName(asked), if (models_info) |m| m.id else "this model", accepted);
            try w.writeAll("\n");
            try w.flush();
            return error.ReplThinkUnsupported;
        } };
        _ = try writeEffortReroute(w, if (models_info) |m| m.id else "this model", asked, arms);
    }
    // /health answers 200 only once the launch model is loaded and its boot is
    // done, so an ok /health is the post-load moment. `run` quieted the log to warn on a TTY,
    // so this one line is printed here rather than logged.
    var mem_buf: [160]u8 = undefined;
    if (formatMemorySummary(
        &mem_buf,
        @as(u64, status.getAppMemFootprintMb()) * 1024 * 1024,
        status.getAvailableMemBytes(),
        status.getTotalMemBytes(),
    )) |line| {
        try w.print("{s}\n", .{line});
    } else |_| {}
    const vision = if (models_info) |m| m.vision else false;

    var input: repl_input.Input = .{ .tty = std.Io.File.stdin().isTty(io) catch false };
    defer input.deinit(allocator);

    // File tools start confined to the folder `sushi run` started in; `/cd` moves them.
    var driver: ReplDriver = .{
        .allocator = allocator,
        .io = io,
        .url = chat_url,
        .api_key = api_key,
        .w = w,
        .input = &input,
        .tools = .{ .allocator = allocator, .io = io, .root = try std.Io.Dir.cwd().realPathFileAlloc(io, ".", allocator), .vision = vision, .writable = opts.tools and opts.edit },
    };
    defer allocator.free(driver.tools.root);
    var state_buf: [512]u8 = undefined;
    try writeReadyBanner(w, vision, port, formatPromptStatus(&state_buf, driver.tools.root, homeDirOptional(), opts.tools));
    var version_buf: [64]u8 = undefined;
    try writeUpdateNotice(w, host_http_call.updateAvailableVersion(&version_buf), host_http_call.updateHomebrewInstall());
    try w.flush();

    var history = std.ArrayList(Turn).empty;
    defer {
        for (history.items) |t| t.deinit(allocator);
        history.deinit(allocator);
    }
    var pending_images = std.ArrayList([]const u8).empty;
    defer {
        for (pending_images.items) |i| allocator.free(i);
        pending_images.deinit(allocator);
    }

    while (true) {
        try writePrompt(w, formatPromptStatus(&state_buf, driver.tools.root, homeDirOptional(), opts.tools));
        try w.flush();
        const line = input.readLine(allocator, w) catch break orelse break;
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0) continue;
        if (std.mem.eql(u8, trimmed, "/bye") or std.mem.eql(u8, trimmed, "/exit") or std.mem.eql(u8, trimmed, "/quit")) break;
        if (parseThinkCommand(trimmed, arms)) |cmd| {
            switch (cmd) {
                .show => try writeThinkSetting(w, think, accepted),
                .set => |t| {
                    think = t;
                    try writeThinkSetting(w, think, accepted);
                    const word = std.mem.trim(u8, trimmed["/think".len..], " \t");
                    if (effort_mod.parseEffort(word)) |asked| _ = try writeEffortReroute(w, if (models_info) |m| m.id else "this model", asked, arms);
                },
                .refuse => |word| try writeEffortRefusal(w, word, if (models_info) |m| m.id else "this model", accepted),
            }
            try w.writeAll("\n");
            continue;
        }
        if (parseToolCommand(trimmed)) |cmd| {
            switch (cmd) {
                .show => {},
                .set => |on| {
                    opts.tools = on;
                    driver.tools.writable = on and opts.edit;
                },
                .refuse => |word| try w.print("/tool takes on or off, not '{s}'\n", .{word}),
            }
            try w.print("tools: {s} ({s}; files under {s}, /cd <folder> moves them)\n", .{ if (opts.tools) "on" else "off", repl_tools.toolNames(vision, opts.tools and opts.edit), driver.tools.root });
            continue;
        }
        if (parseEditCommand(trimmed)) |cmd| {
            switch (cmd) {
                .show => {},
                .set => |on| {
                    opts.edit = on;
                    driver.tools.writable = opts.tools and on;
                },
                .refuse => |word| try w.print("/edit takes on or off, not '{s}'\n", .{word}),
            }
            try w.print("edit: {s} (write_file, edit_file under {s}{s})\n", .{
                if (opts.edit) "on" else "off",
                driver.tools.root,
                if (opts.edit and !opts.tools) "; the file tools are off, turn them on with /tool on" else "",
            });
            continue;
        }
        if (parseCdCommand(trimmed)) |arg| {
            try changeToolFolder(allocator, io, w, &driver.tools, arg);
            continue;
        }
        if (parseImageCommand(trimmed)) |arg| {
            try attachImage(allocator, w, driver.tools, arg, &pending_images);
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/update")) {
            if (try replUpdate(allocator, io, w)) break;
            continue;
        }

        const mark = history.items.len;
        const images = try pending_images.toOwnedSlice(allocator);
        try history.ensureUnusedCapacity(allocator, 1);
        history.appendAssumeCapacity(.{ .role = "user", .content = try allocator.dupe(u8, trimmed), .images = images });
        driver.requests = 0;
        runToolTurn(allocator, &history, think, replToolsJson(opts, vision), driver.turnDriver()) catch |err| {
            if (err == error.ReplServerError or err == error.ReplHttpStatus) {
                try w.writeAll("\n");
            } else {
                try w.print("\n[error: {s}]\n", .{err_name.format(err)});
            }
            try w.flush();
            while (history.items.len > mark) history.pop().?.deinit(allocator);
            continue;
        };
        try w.writeAll("\n");
        try w.flush();
    }
}

/// The lines `sushi run` prints once the model answers; `state` is `formatPromptStatus`.
pub fn writeReadyBanner(w: *std.Io.Writer, vision: bool, port: u16, state: []const u8) !void {
    try w.writeAll("\n>>> chat is live — /bye to exit, /tool on for web search and file tools, /edit on to let the model write files there");
    try w.writeAll(if (vision) ", /image <path> to show an image\n" else "\n");
    try w.print(">>> {s} (shown before each prompt); /cd <folder> moves the folder the file tools{s} read\n", .{ state, if (vision) " and relative /image paths" else "" });
    try w.print(">>> chat in your browser: http://127.0.0.1:{d}/chat\n", .{port});
}

/// The REPL's line for a newer release found by the daily check; nothing without one.
pub fn writeUpdateNotice(w: *std.Io.Writer, latest: ?[]const u8, brew: bool) !void {
    const v = latest orelse return;
    if (brew) return w.print(">>> sushi {s} is available: run {s}\n", .{ v, host_http_call.update_brew_upgrade });
    try w.print(">>> sushi {s} is available: /update installs it and restarts this chat on the same model\n", .{v});
}

/// `/update`: a fresh check; with a newer release the REPL ends, and main replaces the process with the updater,
/// which restarts `sushi run` on the same model. True when the REPL should end.
fn replUpdate(allocator: std.mem.Allocator, io: std.Io, w: *std.Io.Writer) !bool {
    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var why_buf: [512]u8 = undefined;
    if (host_http_call.updateSelfInstallRefusal(io, &path_buf, &why_buf)) |why| {
        try w.print("update: {s}\n", .{why});
        return false;
    }
    const found = host_http_call.updateCheckNow(arena_state.allocator(), io, false) catch {
        try w.print("update: could not read the release list\n", .{});
        return false;
    };
    const r = found orelse {
        try w.print("update: no release carries {s}\n", .{host_http_call.update_asset});
        return false;
    };
    const cur = host_http_call.updateVersion();
    if (!host_http_call.updateIsNewer(r.version, cur)) {
        try w.print("sushi {s} is up to date\n", .{cur});
        return false;
    }
    try w.print("updating to sushi {s}; this chat restarts on the same model\n", .{r.version});
    try w.flush();
    host_http_call.updateRequestRelaunch();
    return true;
}

const max_status_path = 32;

/// The prompt's status: the tools' folder (`~` for `home`, `…` and the tail past
/// `max_status_path` characters) and whether the tools are on.
pub fn formatPromptStatus(buf: []u8, root: []const u8, home: []const u8, tools_on: bool) []const u8 {
    const under_home = home.len > 1 and std.mem.startsWith(u8, root, home) and (root.len == home.len or root[home.len] == '/');
    var lead: []const u8 = if (under_home) "~" else "";
    var path = if (under_home) root[home.len..] else root;
    if (@min(lead.len, 1) + path.len > max_status_path) {
        const from = path.len - (max_status_path - 1);
        const cut = std.mem.indexOfScalarPos(u8, path, from, '/') orelse std.mem.lastIndexOfScalar(u8, path, '/') orelse 0;
        lead = "…";
        path = path[cut..];
    }
    return std.fmt.bufPrint(buf, "{s}{s} · tools {s}", .{ lead, path, if (tools_on) "on" else "off" }) catch root;
}

/// The REPL prompt: the dim status, then `>>> `.
pub fn writePrompt(w: *std.Io.Writer, state: []const u8) !void {
    try w.print("\x1b[2m{s}\x1b[0m >>> ", .{state});
}

/// `/cd [folder]`: shows the file tools' folder, or moves them to another one.
fn changeToolFolder(allocator: std.mem.Allocator, io: std.Io, w: *std.Io.Writer, tools: *repl_tools.Context, arg: []const u8) !void {
    if (arg.len > 0) {
        const path = try unquotePath(allocator, arg);
        defer allocator.free(path);
        switch (try repl_tools.changeRoot(allocator, io, tools.root, homeDirOptional(), path)) {
            .missing, .refused => |msg| return w.print("cannot /cd to {s}: {s}\n", .{ path, msg }),
            .ok => |root| {
                allocator.free(tools.root);
                tools.root = root;
            },
        }
    }
    try w.print("file tools read under {s}\n", .{tools.root});
}

/// `/image <path>`: a relative path reads in the tools' folder (`repl_tools.loadUserImage`).
fn attachImage(allocator: std.mem.Allocator, w: *std.Io.Writer, tools: repl_tools.Context, arg: []const u8, pending: *std.ArrayList([]const u8)) !void {
    if (arg.len == 0) return w.writeAll("usage: /image <path>\n");
    if (!tools.vision) return w.writeAll("this model cannot see images\n");
    const path = try unquotePath(allocator, arg);
    defer allocator.free(path);
    const url = switch (try repl_tools.loadUserImage(allocator, tools.io, tools.root, homeDirOptional(), path)) {
        .ok => |u| u,
        .refused => |msg| return w.print("cannot attach {s}: {s}\n", .{ path, msg }),
    };
    errdefer allocator.free(url);
    try pending.append(allocator, url);
    try w.print("attached {s}; it goes with your next message\n", .{path});
}

/// Upper bound on a single SSE line in terminal chat / one-shot prompt (16 MiB).
pub const max_sse_line_bytes: usize = 16 * 1024 * 1024;

/// Reads one `\n`-delimited SSE line into a reusable growing buffer, returning null on clean EOF.
/// Surfaces `error.SseLineTooLong` when a line exceeds `max_bytes` instead of silently truncating or dropping.
fn readSseLine(r: *std.Io.Reader, line_buf: *std.Io.Writer.Allocating, max_bytes: usize) !?[]const u8 {
    line_buf.clearRetainingCapacity();
    const limit = std.Io.Limit.limited(std.math.add(usize, max_bytes, 1) catch std.math.maxInt(usize));
    const n = r.streamDelimiterLimit(&line_buf.writer, '\n', limit) catch |err| switch (err) {
        error.StreamTooLong => return error.SseLineTooLong,
        else => |e| return e,
    };
    const next = r.peekByte() catch |err| switch (err) {
        error.EndOfStream => return if (n == 0) null else line_buf.written(),
        else => |e| return e,
    };
    if (next == '\n') r.toss(1);
    return line_buf.written();
}

fn fetchReplModels(allocator: std.mem.Allocator, io: std.Io, models_url: []const u8, api_key: ?[]const u8) ?ModelEfforts {
    const auth = if (api_key) |k| std.fmt.allocPrint(allocator, "Bearer {s}", .{k}) catch return null else null;
    defer if (auth) |v| allocator.free(v);
    const res = host_http_call.http_fetch(allocator, io, .{
        .method = .GET,
        .url = models_url,
        .authorization = auth,
        .unhandled_redirects = true,
    }) catch return null;
    defer res.deinit(allocator);
    if (res.status != 200) return null;
    return parseModelEfforts(allocator, res.body) catch null;
}

/// The live `TurnDriver`: streams from the in-process server and prints one
/// dim line per tool call.
const ReplDriver = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    url: []const u8,
    api_key: ?[]const u8 = null,
    w: *std.Io.Writer,
    input: *repl_input.Input,
    tools: repl_tools.Context,
    requests: usize = 0,
    /// Set once a file tool has run: from then on any non-allowlisted outbound host needs the user's yes.
    file_content_seen: bool = false,

    fn complete(ptr: *anyopaque, body: []const u8) anyerror!Reply {
        const d: *ReplDriver = @ptrCast(@alignCast(ptr));
        if (d.requests > 0) try d.w.writeAll("\n");
        d.requests += 1;
        return streamOneTurnWithKey(d.allocator, d.io, d.url, body, d.api_key, d.w);
    }

    fn runTool(ptr: *anyopaque, name: []const u8, args_json: []const u8) anyerror!repl_tools.Output {
        const d: *ReplDriver = @ptrCast(@alignCast(ptr));
        const trace = try repl_tools.traceLine(d.allocator, name, args_json);
        defer d.allocator.free(trace);
        try d.w.print("\n\x1b[2m  {s}\x1b[0m", .{trace});
        try d.w.flush();
        if (try repl_tools.fetchNeedingApproval(d.allocator, name, args_json, d.file_content_seen)) |url| {
            defer d.allocator.free(url);
            const question = try std.fmt.allocPrint(d.allocator, "\nThe model wants to contact {s}\nLocal files have been read in this session, so outbound requests to non-allowlisted hosts require your approval. Allow?", .{url});
            defer d.allocator.free(question);
            if (!try d.input.confirm(d.allocator, d.w, question))
                return .{ .text = try d.allocator.dupe(u8, "refused: the user did not allow this outbound request while local file contents are in the session") };
        }
        if (repl_tools.isFileTool(name)) d.file_content_seen = true;
        return repl_tools.run(d.tools, name, args_json);
    }

    fn turnDriver(d: *ReplDriver) TurnDriver {
        return .{ .ptr = d, .complete = complete, .runTool = runTool };
    }
};

/// POST the body, stream SSE, print content deltas as they arrive.
/// Returns the full assistant reply and its tool calls (owned).
fn streamOneTurn(allocator: std.mem.Allocator, io: std.Io, url: []const u8, body: []const u8, w: *std.Io.Writer) !Reply {
    return streamOneTurnWithKey(allocator, io, url, body, resolveReplApiKey(null), w);
}

const ReplLineConsumer = struct {
    allocator: std.mem.Allocator,
    w: *std.Io.Writer,
    full: std.ArrayList(u8) = .empty,
    calls: std.ArrayList(ToolCall) = .empty,
    stats: ReplStats = .{},
    in_thought: bool = false,
    thought_filter: repl_tools.TermFilter = .{},
    answer_filter: repl_tools.TermFilter = .{},
    done: bool = false,

    fn deinitErr(self: *ReplLineConsumer) void {
        if (self.in_thought) self.w.writeAll("\x1b[0m") catch {};
        self.full.deinit(self.allocator);
        for (self.calls.items) |c| c.deinit(self.allocator);
        self.calls.deinit(self.allocator);
    }

    fn feedLine(self: *ReplLineConsumer, line: []const u8) !bool {
        if (line.len == 0) return true;
        const delta = parseReplLine(self.allocator, line) orelse return true;
        defer delta.deinit(self.allocator);
        if (delta.err) |e| {
            if (self.in_thought) {
                try self.w.writeAll("\x1b[0m\n");
                self.in_thought = false;
            }
            var err_filter: repl_tools.TermFilter = .{};
            try self.w.writeAll("[server error: ");
            try err_filter.write(self.w, e);
            try self.w.writeAll("]");
            try self.w.flush();
            self.done = true;
            return error.ReplServerError;
        }
        for (delta.tool_calls) |tc| try mergeToolCallDelta(self.allocator, &self.calls, tc);
        if (delta.reasoning) |t| {
            if (!self.in_thought) try self.w.writeAll("\x1b[2m");
            self.in_thought = true;
            try self.thought_filter.write(self.w, t);
            try self.w.flush();
        }
        if (delta.content.len > 0) {
            if (self.in_thought) try self.w.writeAll("\x1b[0m\n");
            self.in_thought = false;
            try self.answer_filter.write(self.w, delta.content);
            try self.w.flush();
            try self.full.appendSlice(self.allocator, delta.content);
        }
        if (delta.stats.eval_count > 0 or delta.stats.prompt_n > 0) self.stats = delta.stats;
        if (delta.done) {
            var stats_buf: [160]u8 = undefined;
            const stats_line = formatReplStats(&stats_buf, self.stats);
            if (stats_line.len > 0) try self.w.print("\n{s}", .{stats_line});
            self.done = true;
            return false;
        }
        return true;
    }

    fn finish(self: *ReplLineConsumer) !Reply {
        if (self.in_thought) {
            self.w.writeAll("\x1b[0m") catch {};
            self.in_thought = false;
        }
        const content = try self.full.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(content);
        return .{ .content = content, .tool_calls = try self.calls.toOwnedSlice(self.allocator) };
    }
};

fn streamOneTurnWithKey(allocator: std.mem.Allocator, io: std.Io, url: []const u8, body: []const u8, api_key: ?[]const u8, w: *std.Io.Writer) !Reply {
    const auth = if (api_key) |k| try std.fmt.allocPrint(allocator, "Bearer {s}", .{k}) else null;
    defer if (auth) |v| allocator.free(v);

    const CbCtx = struct {
        allocator: std.mem.Allocator,
        w: *std.Io.Writer,
        status: u16 = 0,
        err_detail: std.ArrayList(u8) = .empty,
        line_buf: std.ArrayList(u8) = .empty,
        consumer: ReplLineConsumer,
        err: ?anyerror = null,

        fn onHead(raw: *anyopaque, status_code: u16, notice_ptr: [*]const u8, notice_len: usize) callconv(.c) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.status = status_code;
            if (status_code == 200 and notice_len > 0) {
                writeEffortNoticeText(self.w, notice_ptr[0..notice_len]) catch |e| {
                    self.err = e;
                    return false;
                };
            }
            return true;
        }

        fn onChunk(raw: *anyopaque, chunk_ptr: [*]const u8, chunk_len: usize) callconv(.c) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const chunk = chunk_ptr[0..chunk_len];
            if (self.status != 200) {
                const cap = 64 * 1024;
                if (self.err_detail.items.len >= cap) return false;
                const take = @min(chunk.len, cap - self.err_detail.items.len);
                self.err_detail.appendSlice(self.allocator, chunk[0..take]) catch |e| {
                    self.err = e;
                    return false;
                };
                return self.err_detail.items.len < cap;
            }
            var start: usize = 0;
            while (start < chunk.len) {
                if (std.mem.indexOfScalarPos(u8, chunk, start, '\n')) |nl| {
                    const seg = chunk[start..nl];
                    if (self.line_buf.items.len + seg.len > max_sse_line_bytes) {
                        self.err = error.SseLineTooLong;
                        return false;
                    }
                    self.line_buf.appendSlice(self.allocator, seg) catch |e| {
                        self.err = e;
                        return false;
                    };
                    const keep = self.consumer.feedLine(self.line_buf.items) catch |e| {
                        self.err = e;
                        return false;
                    };
                    if (!keep) {
                        self.line_buf.clearRetainingCapacity();
                        return false;
                    }
                    self.line_buf.clearRetainingCapacity();
                    start = nl + 1;
                } else {
                    const seg = chunk[start..];
                    if (self.line_buf.items.len + seg.len > max_sse_line_bytes) {
                        self.err = error.SseLineTooLong;
                        return false;
                    }
                    self.line_buf.appendSlice(self.allocator, seg) catch |e| {
                        self.err = e;
                        return false;
                    };
                    break;
                }
            }
            return true;
        }
    };

    var ctx: CbCtx = .{
        .allocator = allocator,
        .w = w,
        .consumer = .{ .allocator = allocator, .w = w },
    };
    defer ctx.err_detail.deinit(allocator);
    defer ctx.line_buf.deinit(allocator);
    var committed = false;
    defer if (!committed) ctx.consumer.deinitErr();

    try host_http_call.http_streamPost(allocator, io, url, body, auth, .{
        .ctx = @ptrCast(&ctx),
        .on_head = CbCtx.onHead,
        .on_chunk = CbCtx.onChunk,
    });
    if (ctx.err) |e| return e;
    if (ctx.status != 200) {
        try w.print("[server error HTTP {d}: ", .{ctx.status});
        var detail_filter: repl_tools.TermFilter = .{};
        try detail_filter.write(w, ctx.err_detail.items);
        try w.writeAll("]\n");
        try w.flush();
        return error.ReplHttpStatus;
    }
    if (!ctx.consumer.done and ctx.line_buf.items.len > 0) {
        _ = try ctx.consumer.feedLine(ctx.line_buf.items);
    }
    const reply = try ctx.consumer.finish();
    committed = true;
    return reply;
}

fn readReplStreamWithLimit(allocator: std.mem.Allocator, r: *std.Io.Reader, w: *std.Io.Writer, max_line_bytes: usize) !Reply {
    var consumer: ReplLineConsumer = .{ .allocator = allocator, .w = w };
    var committed = false;
    defer if (!committed) consumer.deinitErr();
    var line_buf: std.Io.Writer.Allocating = .init(allocator);
    defer line_buf.deinit();

    while (try readSseLine(r, &line_buf, max_line_bytes)) |line| {
        if (!try consumer.feedLine(line)) break;
    }
    const reply = try consumer.finish();
    committed = true;
    return reply;
}

/// Folds one streamed tool-call delta into the calls so far, by index.
fn mergeToolCallDelta(allocator: std.mem.Allocator, calls: *std.ArrayList(ToolCall), tc: ToolCall) !void {
    for (calls.items) |*c| if (c.index == tc.index) {
        const args = try std.mem.concat(allocator, u8, &.{ c.arguments, tc.arguments });
        allocator.free(c.arguments);
        c.arguments = args;
        if (c.id.len == 0 and tc.id.len > 0) {
            allocator.free(c.id);
            c.id = try allocator.dupe(u8, tc.id);
        }
        if (c.name.len == 0 and tc.name.len > 0) {
            allocator.free(c.name);
            c.name = try allocator.dupe(u8, tc.name);
        }
        return;
    };
    const id = try allocator.dupe(u8, tc.id);
    errdefer allocator.free(id);
    const name = try allocator.dupe(u8, tc.name);
    errdefer allocator.free(name);
    const args = try allocator.dupe(u8, tc.arguments);
    errdefer allocator.free(args);
    try calls.append(allocator, .{ .index = tc.index, .id = id, .name = name, .arguments = args });
}

pub const isPromptFlag = cli_parse.isPromptFlag;
pub const buildPromptBody = cli_parse.buildPromptBody;

const PromptLineConsumer = struct {
    allocator: std.mem.Allocator,
    w: *std.Io.Writer,
    in_thought: bool = false,
    done: bool = false,

    fn feedLine(self: *PromptLineConsumer, line: []const u8) !bool {
        const delta = parseReplLine(self.allocator, line) orelse return true;
        defer delta.deinit(self.allocator);
        if (delta.err) |e| {
            if (!build_options.test_seams) log.err("prompt: {s}\n", .{e});
            return error.PromptGenerationFailed;
        }
        if (delta.reasoning) |thought| {
            if (!self.in_thought) try self.w.writeAll("<think>\n");
            self.in_thought = true;
            try self.w.writeAll(thought);
        }
        if (delta.content.len > 0) {
            if (self.in_thought) try self.w.writeAll("\n</think>\n\n");
            self.in_thought = false;
            try self.w.writeAll(delta.content);
        }
        try self.w.flush();
        if (delta.done) {
            if (self.in_thought) {
                try self.w.writeAll("\n</think>\n");
                self.in_thought = false;
                try self.w.flush();
            }
            self.done = true;
            return false;
        }
        return true;
    }
};

/// The one-shot client uses the same request and decode policy as the HTTP API.
/// Buffering changes delivery only; both modes consume the same SSE bytes.
pub fn runPrompt(allocator: std.mem.Allocator, io: std.Io, port: u16, body: []const u8, stream: bool, api_key: ?[]const u8) !void {
    const url = try std.fmt.allocPrint(allocator, "http://127.0.0.1:{d}/v1/chat/completions", .{port});
    defer allocator.free(url);
    const auth = if (api_key) |key| try std.fmt.allocPrint(allocator, "Bearer {s}", .{key}) else null;
    defer if (auth) |v| allocator.free(v);

    var out_buf: [16 * 1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &out_buf);
    defer stdout.interface.flush() catch {};

    var buffered: std.Io.Writer.Allocating = .init(allocator);
    defer buffered.deinit();
    const target = if (stream) &stdout.interface else &buffered.writer;

    const CbCtx = struct {
        allocator: std.mem.Allocator,
        stdout_w: *std.Io.Writer,
        status: u16 = 0,
        err_detail: std.ArrayList(u8) = .empty,
        line_buf: std.ArrayList(u8) = .empty,
        consumer: PromptLineConsumer,
        err: ?anyerror = null,

        fn onHead(raw: *anyopaque, status_code: u16, notice_ptr: [*]const u8, notice_len: usize) callconv(.c) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.status = status_code;
            if (status_code == 200 and notice_len > 0) {
                writeEffortNoticeText(self.stdout_w, notice_ptr[0..notice_len]) catch |e| {
                    self.err = e;
                    return false;
                };
            }
            return true;
        }

        fn onChunk(raw: *anyopaque, chunk_ptr: [*]const u8, chunk_len: usize) callconv(.c) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const chunk = chunk_ptr[0..chunk_len];
            if (self.status != 200) {
                const cap = 64 * 1024;
                if (self.err_detail.items.len >= cap) return false;
                const take = @min(chunk.len, cap - self.err_detail.items.len);
                self.err_detail.appendSlice(self.allocator, chunk[0..take]) catch |e| {
                    self.err = e;
                    return false;
                };
                return self.err_detail.items.len < cap;
            }
            var start: usize = 0;
            while (start < chunk.len) {
                if (std.mem.indexOfScalarPos(u8, chunk, start, '\n')) |nl| {
                    const seg = chunk[start..nl];
                    if (self.line_buf.items.len + seg.len > max_sse_line_bytes) {
                        self.err = error.SseLineTooLong;
                        return false;
                    }
                    self.line_buf.appendSlice(self.allocator, seg) catch |e| {
                        self.err = e;
                        return false;
                    };
                    const keep = self.consumer.feedLine(self.line_buf.items) catch |e| {
                        self.err = e;
                        return false;
                    };
                    if (!keep) {
                        self.line_buf.clearRetainingCapacity();
                        return false;
                    }
                    self.line_buf.clearRetainingCapacity();
                    start = nl + 1;
                } else {
                    const seg = chunk[start..];
                    if (self.line_buf.items.len + seg.len > max_sse_line_bytes) {
                        self.err = error.SseLineTooLong;
                        return false;
                    }
                    self.line_buf.appendSlice(self.allocator, seg) catch |e| {
                        self.err = e;
                        return false;
                    };
                    break;
                }
            }
            return true;
        }
    };

    var ctx: CbCtx = .{
        .allocator = allocator,
        .stdout_w = &stdout.interface,
        .consumer = .{ .allocator = allocator, .w = target },
    };
    defer ctx.err_detail.deinit(allocator);
    defer ctx.line_buf.deinit(allocator);

    try host_http_call.http_streamPost(allocator, io, url, body, auth, .{
        .ctx = @ptrCast(&ctx),
        .on_head = CbCtx.onHead,
        .on_chunk = CbCtx.onChunk,
    });
    if (ctx.err) |e| return e;
    if (ctx.status != 200) {
        log.err("prompt HTTP {d}: {s}\n", .{ ctx.status, ctx.err_detail.items });
        return error.PromptHttpStatus;
    }
    if (!ctx.consumer.done and ctx.line_buf.items.len > 0) {
        _ = try ctx.consumer.feedLine(ctx.line_buf.items);
    }
    if (!ctx.consumer.done) return error.PromptStreamIncomplete;
    if (!stream) try stdout.interface.writeAll(buffered.written());
}

fn readPromptStream(allocator: std.mem.Allocator, r: *std.Io.Reader, w: *std.Io.Writer) !void {
    var consumer: PromptLineConsumer = .{ .allocator = allocator, .w = w };
    var line_buf: std.Io.Writer.Allocating = .init(allocator);
    defer line_buf.deinit();
    while (try readSseLine(r, &line_buf, max_sse_line_bytes)) |line| {
        if (!try consumer.feedLine(line)) return;
    }
    return error.PromptStreamIncomplete;
}

const self_mod = @This();

pub const test_hooks = if (build_options.test_seams) struct {
    pub const HfEnv = self_mod.HfEnv;
    pub const resolveHfToken = self_mod.resolveHfToken;
    pub const HfAuth = self_mod.HfAuth;
    pub const setPullMarker = self_mod.setPullMarker;
    pub const priorRow = self_mod.priorRow;
    pub const sealVerified = self_mod.sealVerified;
    pub const wantedFile = self_mod.wantedFile;
    pub const packChecksFor = self_mod.packChecksFor;
    pub const treeEntryDescends = self_mod.treeEntryDescends;
    pub const isModelDir = self_mod.isModelDir;
    pub const printModelRow = self_mod.printModelRow;
    pub const listLocalRoot = self_mod.listLocalRoot;
    pub const dirBytesOneLevel = self_mod.dirBytesOneLevel;
    pub const resolveReplApiKeyWithEnv = self_mod.resolveReplApiKeyWithEnv;
    pub const changeToolFolder = self_mod.changeToolFolder;
    pub const attachImage = self_mod.attachImage;
    pub const fetchReplModels = self_mod.fetchReplModels;
    pub const streamOneTurn = self_mod.streamOneTurn;
    pub const readReplStreamWithLimit = self_mod.readReplStreamWithLimit;
    pub const readPromptStream = self_mod.readPromptStream;
    pub fn hfAuthInit(allocator: std.mem.Allocator, io: std.Io, env: self_mod.HfEnv, tmp_dir: []const u8) !self_mod.HfAuth {
        return self_mod.HfAuth.init(allocator, io, env, tmp_dir);
    }
    pub fn hfAuthDeinit(self: *self_mod.HfAuth, allocator: std.mem.Allocator, io: std.Io) void {
        self.deinit(allocator, io);
    }
    pub fn hfAuthAppendArgs(self: self_mod.HfAuth, list: *std.ArrayList([]const u8), allocator: std.mem.Allocator) !void {
        return self.appendArgs(list, allocator);
    }
    pub fn resetHfTokenWarned() void {
        self_mod.hf_token_warned.store(false, .release);
    }
    pub fn fetchSizeForTest(allocator: std.mem.Allocator, io: std.Io, repo: []const u8, anon_only: *bool, reporter: self_mod.Reporter) self_mod.FetchOutcome {
        var env: self_mod.ListEnv = .{ .allocator = allocator, .io = io, .anon_only = anon_only.*, .reporter = reporter };
        const res = self_mod.fetchSizeViaCurl(&env, repo);
        anon_only.* = env.anon_only;
        return res;
    }
    pub fn curlGetWithAuthForTest(allocator: std.mem.Allocator, io: std.Io, url: []const u8, quick: bool, use_auth: bool, reporter: self_mod.Reporter) !self_mod.Fetched {
        return self_mod.curlGetWithAuth(allocator, io, url, quick, use_auth, reporter);
    }
    pub fn curlGetPageForTest(allocator: std.mem.Allocator, io: std.Io, url: []const u8, use_auth: bool, reporter: self_mod.Reporter) !self_mod.FetchedPage {
        return self_mod.curlGetPage(allocator, io, url, use_auth, reporter);
    }
} else struct {};

test "cli: V1-13 ReplLineConsumer returns ReplServerError on mid-stream SSE error" {
    const expectError = @import("test_expect.zig").expectError;
    const a = std.testing.allocator;

    const sse =
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hmm\"}}]}\n" ++
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a\\\"}\"}}]}}]}\n" ++
        "data: {\"error\":{\"message\":\"context_length_exceeded\"}}\n";
    var r: std.Io.Reader = .fixed(sse);
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();

    try expectError(error.ReplServerError, readReplStreamWithLimit(a, &r, &out.writer, max_sse_line_bytes));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\x1b[0m\n[server error: context_length_exceeded]") != null);
}

test "cli: V1-14 parseReplLine ignores JSON error null and preserves content" {
    const a = std.testing.allocator;

    const line = "data: {\"error\":null,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}";
    const d = parseReplLine(a, line) orelse return error.TestUnexpectedResult;
    defer d.deinit(a);
    try std.testing.expect(d.err == null);
    try std.testing.expect(!d.done);
    try std.testing.expectEqualStrings("hello", d.content);
}

test "cli: V1-15 readPromptStream closes open think tag on reasoning-only DONE" {
    const a = std.testing.allocator;

    const sse =
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hmm\"}}]}\n" ++
        "data: [DONE]\n";
    var r: std.Io.Reader = .fixed(sse);
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();

    try readPromptStream(a, &r, &out.writer);
    try std.testing.expectEqualStrings("<think>\nhmm\n</think>\n", out.written());
}

test "cli: readCurlTailStatus extracts trailing HTTP code on non-zero curl exits" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    const path = try std.fmt.allocPrint(std.testing.allocator, "{s}/curl.out", .{dir});
    defer std.testing.allocator.free(path);

    const cases = [_]struct { data: []const u8, want: ?u16 }{
        .{ .data = "", .want = null },
        .{ .data = "\n000", .want = null },
        .{ .data = "no-newline-404", .want = null },
        .{ .data = "x\n404", .want = 404 },
        .{ .data = "0123456789abcdefghijklmnopqrstuvwxyz\n403", .want = 403 },
        .{ .data = "partial\n200", .want = 200 },
    };
    for (cases) |c| {
        try tmp.dir.writeFile(io, .{ .sub_path = "curl.out", .data = c.data });
        try std.testing.expectEqual(c.want, readCurlTailStatus(io, path));
    }
}

test "cli: curlDownloadSingleOnce preserves truncated HTTP 200 failure and HTTP 401 fallback status" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    const StubServer = struct {
        listener: std.Io.net.Server,
        io: std.Io,
        stop_srv: std.atomic.Value(bool) = .init(false),
        trunc_hits: std.atomic.Value(u32) = .init(0),
        unauth_hits: std.atomic.Value(u32) = .init(0),

        fn serve(self: *@This()) void {
            while (!self.stop_srv.load(.acquire)) {
                var stream = self.listener.accept(self.io) catch break;
                defer stream.close(self.io);
                if (self.stop_srv.load(.acquire)) break;
                var req_buf: [2048]u8 = undefined;
                const n_raw = std.c.read(stream.socket.handle, &req_buf, req_buf.len);
                if (n_raw <= 0) continue;
                const req = req_buf[0..@intCast(n_raw)];
                var wbuf: [1024]u8 = undefined;
                var writer = stream.writer(self.io, &wbuf);
                if (std.mem.indexOf(u8, req, "GET /trunc200 ") != null) {
                    _ = self.trunc_hits.fetchAdd(1, .monotonic);
                    writer.interface.writeAll("HTTP/1.1 200 OK\r\nContent-Length: 1000\r\nConnection: close\r\n\r\nabcde") catch continue;
                } else {
                    _ = self.unauth_hits.fetchAdd(1, .monotonic);
                    writer.interface.writeAll("HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") catch continue;
                }
                writer.interface.flush() catch continue;
            }
        }
    };

    const bind_addr = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
    const listener = try bind_addr.listen(io, .{ .reuse_address = true });
    const port = listener.socket.address.ip4.port;
    var stub: StubServer = .{ .listener = listener, .io = io };
    const srv_thread = try std.Thread.spawn(.{}, StubServer.serve, .{&stub});
    defer {
        stub.stop_srv.store(true, .release);
        const wake_addr = std.Io.net.IpAddress.parse("127.0.0.1", port) catch unreachable;
        if (std.Io.net.IpAddress.connect(&wake_addr, io, .{ .mode = .stream })) |ws| ws.close(io) else |_| {}
        srv_thread.join();
        stub.listener.deinit(io);
    }

    const trunc_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/trunc200", .{port});
    defer a.free(trunc_url);
    const trunc_part = try std.fmt.allocPrint(a, "{s}/trunc.partial", .{dir});
    defer a.free(trunc_part);
    try std.testing.expectEqual(SingleDownloadResult.failed, try curlDownloadSingleOnce(a, io, trunc_url, trunc_part, false, .{}, stderr_reporter));
    try std.testing.expectEqual(@as(u32, 1), stub.trunc_hits.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 5), (try tmp.dir.statFile(io, "trunc.partial", .{})).size);

    const auth_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/unauth", .{port});
    defer a.free(auth_url);
    const auth_part = try std.fmt.allocPrint(a, "{s}/auth.partial", .{dir});
    defer a.free(auth_part);
    try std.testing.expectEqual(SingleDownloadResult.unauthorized_401, try curlDownloadSingleOnce(a, io, auth_url, auth_part, false, .{}, stderr_reporter));
    try std.testing.expectEqual(@as(u32, 1), stub.unauth_hits.load(.monotonic));
}

test "cli: curlBaseArgs includes -g to disable URL globbing" {
    const a = std.testing.allocator;
    var argv = std.ArrayList([]const u8).empty;
    defer argv.deinit(a);
    try curlBaseArgs(&argv, a, .{});
    var saw_g = false;
    for (argv.items) |arg| {
        if (std.mem.eql(u8, arg, "-g")) saw_g = true;
    }
    try std.testing.expect(saw_g);
}

test "cli: pullRepo cancel during checking preserves untouched pack and pre-existing marker" {
    const expectError = @import("test_expect.zig").expectError;
    const env_c = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const a = std.testing.allocator;
    const io = std.testing.io;

    const StubServer = struct {
        listener: std.Io.net.Server,
        io: std.Io,
        stop_srv: std.atomic.Value(bool) = .init(false),

        fn serve(self: *@This()) void {
            const tree = "[{\"type\":\"file\",\"path\":\"config.json\",\"size\":2,\"oid\":\"aa\"}," ++
                "{\"type\":\"file\",\"path\":\"model.safetensors\",\"size\":5,\"oid\":\"bb\"}]";
            while (!self.stop_srv.load(.acquire)) {
                var stream = self.listener.accept(self.io) catch break;
                defer stream.close(self.io);
                if (self.stop_srv.load(.acquire)) break;
                var req_buf: [2048]u8 = undefined;
                if (std.c.read(stream.socket.handle, &req_buf, req_buf.len) <= 0) continue;
                var wbuf: [1024]u8 = undefined;
                var writer = stream.writer(self.io, &wbuf);
                var hbuf: [256]u8 = undefined;
                const hdr = std.fmt.bufPrint(&hbuf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{tree.len}) catch continue;
                writer.interface.writeAll(hdr) catch continue;
                writer.interface.writeAll(tree) catch continue;
                writer.interface.flush() catch continue;
            }
        }
    };

    const bind_addr = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
    const listener = try bind_addr.listen(io, .{ .reuse_address = true });
    const port = listener.socket.address.ip4.port;
    var stub: StubServer = .{ .listener = listener, .io = io };
    const srv_thread = try std.Thread.spawn(.{}, StubServer.serve, .{&stub});
    defer {
        stub.stop_srv.store(true, .release);
        const wake_addr = std.Io.net.IpAddress.parse("127.0.0.1", port) catch unreachable;
        if (std.Io.net.IpAddress.connect(&wake_addr, io, .{ .mode = .stream })) |ws| ws.close(io) else |_| {}
        srv_thread.join();
        stub.listener.deinit(io);
    }

    const old_ep: ?[:0]u8 = if (std.c.getenv("SUSHI_HF_ENDPOINT")) |e| try a.dupeSentinel(u8, std.mem.span(e), 0) else null;
    defer {
        if (old_ep) |z| {
            _ = env_c.setenv("SUSHI_HF_ENDPOINT", z.ptr, 1);
            a.free(z);
        } else _ = env_c.unsetenv("SUSHI_HF_ENDPOINT");
    }
    var ep_buf: [64:0]u8 = undefined;
    const ep = try std.fmt.bufPrint(&ep_buf, "http://127.0.0.1:{d}", .{port});
    ep_buf[ep.len] = 0;
    _ = env_c.setenv("SUSHI_HF_ENDPOINT", ep_buf[0..ep.len :0].ptr, 1);

    const CancelOnCheck = struct {
        saw_checking: bool = false,
        fn report(_: *anyopaque, _: []const u8) void {}
        fn event(impl: *anyopaque, ev: PullEvent) bool {
            const self: *@This() = @ptrCast(@alignCast(impl));
            if (ev == .checking) {
                self.saw_checking = true;
                return false;
            }
            return true;
        }
    };

    // Untouched installed pack: cancelling during .checking leaves no marker and stays loadable.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "12345" });
        const dest = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dest);
        var state: CancelOnCheck = .{};
        const reporter: Reporter = .{ .impl = &state, .reportFn = &CancelOnCheck.report, .eventFn = &CancelOnCheck.event };
        try expectError(error.PullCancelled, pullRepo(a, io, .{ .repo = "beamster/CheckCancel" }, dest, reporter, false, 1));
        try std.testing.expect(state.saw_checking);
        try expectError(error.FileNotFound, tmp.dir.statFile(io, pack_state.pull_marker, .{}));
        try std.testing.expect(pack_state.of(io, dest).loadable());
    }

    // Previously interrupted pack: cancelling during .checking must not remove the existing marker.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "12345" });
        try tmp.dir.writeFile(io, .{ .sub_path = pack_state.pull_marker, .data = "beamster/CheckCancel" });
        const dest = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dest);
        var state: CancelOnCheck = .{};
        const reporter: Reporter = .{ .impl = &state, .reportFn = &CancelOnCheck.report, .eventFn = &CancelOnCheck.event };
        try expectError(error.PullCancelled, pullRepo(a, io, .{ .repo = "beamster/CheckCancel" }, dest, reporter, false, 1));
        try std.testing.expect(state.saw_checking);
        _ = try tmp.dir.statFile(io, pack_state.pull_marker, .{});
        try std.testing.expect(!pack_state.of(io, dest).loadable());
    }
}

test "cli: pullRepo fetches percent-encoded special filenames with curl -g" {
    const env_c = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const a = std.testing.allocator;
    const io = std.testing.io;
    const special_rel = "mtp/eval #1 [v2]{a}.txt";
    const special_enc = "GET /beamster/Special/resolve/main/mtp/eval%20%231%20%5Bv2%5D%7Ba%7D.txt ";

    const StubServer = struct {
        listener: std.Io.net.Server,
        io: std.Io,
        stop_srv: std.atomic.Value(bool) = .init(false),
        saw_encoded: std.atomic.Value(bool) = .init(false),

        fn serve(self: *@This()) void {
            const tree = "[{\"type\":\"file\",\"path\":\"config.json\",\"size\":2}," ++
                "{\"type\":\"file\",\"path\":\"mtp/eval #1 [v2]{a}.txt\",\"size\":11}]";
            while (!self.stop_srv.load(.acquire)) {
                var stream = self.listener.accept(self.io) catch break;
                defer stream.close(self.io);
                if (self.stop_srv.load(.acquire)) break;
                var req_buf: [2048]u8 = undefined;
                const n_raw = std.c.read(stream.socket.handle, &req_buf, req_buf.len);
                if (n_raw <= 0) continue;
                const req = req_buf[0..@intCast(n_raw)];
                var wbuf: [1024]u8 = undefined;
                var writer = stream.writer(self.io, &wbuf);
                var hbuf: [256]u8 = undefined;
                const body: []const u8 = if (std.mem.indexOf(u8, req, "GET /api/models/beamster/Special/tree/main") != null)
                    tree
                else if (std.mem.indexOf(u8, req, "GET /api/models/beamster/Special ") != null)
                    "{\"sha\":\"deadbeef\"}"
                else if (std.mem.indexOf(u8, req, "GET /beamster/Special/resolve/main/config.json ") != null)
                    "{}"
                else if (std.mem.indexOf(u8, req, special_enc) != null) blk: {
                    self.saw_encoded.store(true, .release);
                    break :blk "hello world";
                } else {
                    writer.interface.writeAll("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n") catch continue;
                    writer.interface.flush() catch continue;
                    continue;
                };
                const hdr = std.fmt.bufPrint(&hbuf, "HTTP/1.1 200 OK\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len}) catch continue;
                writer.interface.writeAll(hdr) catch continue;
                writer.interface.writeAll(body) catch continue;
                writer.interface.flush() catch continue;
            }
        }
    };

    const bind_addr = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
    const listener = try bind_addr.listen(io, .{ .reuse_address = true });
    const port = listener.socket.address.ip4.port;
    var stub: StubServer = .{ .listener = listener, .io = io };
    const srv_thread = try std.Thread.spawn(.{}, StubServer.serve, .{&stub});
    defer {
        stub.stop_srv.store(true, .release);
        const wake_addr = std.Io.net.IpAddress.parse("127.0.0.1", port) catch unreachable;
        if (std.Io.net.IpAddress.connect(&wake_addr, io, .{ .mode = .stream })) |ws| ws.close(io) else |_| {}
        srv_thread.join();
        stub.listener.deinit(io);
    }

    const old_ep: ?[:0]u8 = if (std.c.getenv("SUSHI_HF_ENDPOINT")) |e| try a.dupeSentinel(u8, std.mem.span(e), 0) else null;
    defer {
        if (old_ep) |z| {
            _ = env_c.setenv("SUSHI_HF_ENDPOINT", z.ptr, 1);
            a.free(z);
        } else _ = env_c.unsetenv("SUSHI_HF_ENDPOINT");
    }
    var ep_buf: [64:0]u8 = undefined;
    const ep = try std.fmt.bufPrint(&ep_buf, "http://127.0.0.1:{d}", .{port});
    ep_buf[ep.len] = 0;
    _ = env_c.setenv("SUSHI_HF_ENDPOINT", ep_buf[0..ep.len :0].ptr, 1);

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const dest = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dest);

    try pullRepo(a, io, .{ .repo = "beamster/Special" }, dest, stderr_reporter, false, 1);
    try std.testing.expect(stub.saw_encoded.load(.acquire));
    const got = try tmp.dir.readFileAlloc(io, special_rel, a, .limited(64));
    defer a.free(got);
    try std.testing.expectEqualStrings("hello world", got);
}
