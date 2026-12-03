//! CLI subcommands — `sushi run|pull|list <model>` — Ollama-grade
//! ergonomics for the terminal.
//!
//!   sushi run qwen3.8-flash-next          # download if missing, serve, drop into a REPL
//!   sushi pull qwen3.8-flash-next:2.75bpw  # download only
//!   sushi run mimo-v2.6-flash             # MiMo-V2.6-Flash (128 GB)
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
const test_note = @import("test_note.zig");
const json_text = @import("text/json_text.zig");
const effort_mod = @import("effort.zig");
const model_discovery = @import("model_discovery.zig");
const log = @import("log.zig");
const dflash = @import("dflash.zig");
const status = @import("status.zig");
const repl_tools = @import("repl_tools.zig");
const repl_input = @import("repl_input.zig");
const update = @import("update.zig");
const hf_pull = @import("hf_pull.zig");
const pack_state = @import("pack_state.zig");
const pack_update = @import("pack_update.zig");
const download_progress = @import("download_progress.zig");
const model_settings = @import("model_settings.zig");
const packs = @import("arch/packs.zig");

// ── Unparsed-argument reporting ─────────────────────────────────────────

/// Why main.zig's flag loop could not consume an argument.
///
/// The loop matches every flag by EXACT name and reads its value from the
/// NEXT argv slot, and it used to end with no else branch at all — so a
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
/// no value follows it (the final argv slot, or another flag next) — the only
/// way a known value-taking flag reaches the else branch.
pub fn classifyUnparsedArg(arg: []const u8, is_last: bool) ArgReject {
    const is_flag = std.mem.startsWith(u8, arg, "-");
    if (is_flag and std.mem.indexOfScalar(u8, arg, '=') != null) return .equals_form;
    if (is_flag and is_last) return .missing_value;
    return .unknown;
}

/// A launch flag's whole-number value at or above `min`; null when `text` is not one.
pub fn parseFlagInt(comptime T: type, text: []const u8, min: T) ?T {
    const n = std.fmt.parseInt(T, text, 10) catch return null;
    return if (n < min) null else n;
}

/// A launch flag's finite number; null when `text` is not one.
pub fn parseFlagFloat(text: []const u8) ?f32 {
    const v = std.fmt.parseFloat(f32, text) catch return null;
    return if (std.math.isFinite(v)) v else null;
}

test "launch flag values: a bad value is null, never a default" {
    try testing.expectEqual(@as(?u32, 32), parseFlagInt(u32, "32", 0));
    try testing.expectEqual(@as(?u32, 0), parseFlagInt(u32, "0", 0));
    try testing.expectEqual(@as(?u32, null), parseFlagInt(u32, "0", 1));
    try testing.expectEqual(@as(?u32, null), parseFlagInt(u32, "many", 0));
    try testing.expectEqual(@as(?u32, null), parseFlagInt(u32, "-1", 0));
    try testing.expectEqual(@as(?u32, null), parseFlagInt(u32, "", 0));
    try testing.expectEqual(@as(?i32, -1), parseFlagInt(i32, "-1", -1));
    try testing.expectEqual(@as(?i32, null), parseFlagInt(i32, "-2", -1));
    try testing.expectEqual(@as(?u16, null), parseFlagInt(u16, "70000", 0));
    try testing.expectEqual(@as(?f32, 0.5), parseFlagFloat("0.5"));
    try testing.expectEqual(@as(?f32, null), parseFlagFloat("warm"));
    try testing.expectEqual(@as(?f32, null), parseFlagFloat("inf"));
}

test "--log-level: only the four levels parse" {
    try testing.expect(log.Level.fromString("debug") != null);
    try testing.expect(log.Level.fromString("verbose") == null);
    try testing.expect(log.Level.fromString("") == null);
}

// ── Alias table ─────────────────────────────────────────────────────────

pub const Alias = packs.Alias;

/// The Hugging Face org every `pull` and `run` download comes from.
pub const HF_ORG = download_progress.default_org;

/// The published Sushi packs, each declared in its arch's `packs` slot (`src/<arch>/arch.zig`) with the memory tiers
/// the README and docs/usage.md state; `sushi list` shows them in the arch gate's order.
pub const aliases = packs.aliases;

/// The published packs as the update check sees them.
pub const known_packs = blk: {
    var k: [aliases.len]pack_update.Known = undefined;
    for (aliases, 0..) |a, i| k[i] = .{ .name = a.name, .tag = a.tag, .repo = a.repo, .is_default = a.is_default };
    break :blk k;
};

/// Server start: the daily pack-revision look, off under `--no-update-check`; `auto` is the settings file's choice.
pub fn configurePackUpdates(io: std.Io, on: bool, auto: bool) void {
    pack_update.configure(io, on, auto, &known_packs);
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
    for (aliases) |a| if (std.ascii.eqlIgnoreCase(a.repo, repo)) return a;
    return null;
}

/// The pack of `family` that `sushi list` recommends for a machine with `ram_gb`: the one with the
/// largest `recommend_gb` at or under it. Null below the family's smallest tier.
pub fn recommendedAlias(family: []const u8, ram_gb: u64) ?Alias {
    var best: ?Alias = null;
    for (aliases) |a| {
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
    for (aliases) |a| {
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

/// `sushi pull <model>`: exactly one model and nothing else.
pub fn parsePullArgs(rest: []const []const u8) error{ MissingModel, UnexpectedArgument }![]const u8 {
    if (rest.len == 0) return error.MissingModel;
    if (rest.len > 1) return error.UnexpectedArgument;
    return rest[0];
}

pub const ListOptions = struct {
    hf_cache: bool = false,
};

/// `sushi list [--hf-cache]`
pub fn parseListArgs(rest: []const []const u8) error{UnexpectedArgument}!ListOptions {
    var opts: ListOptions = .{};
    for (rest) |arg| {
        if (std.mem.eql(u8, arg, "--hf-cache")) {
            opts.hf_cache = true;
        } else {
            return error.UnexpectedArgument;
        }
    }
    return opts;
}

/// Whether CLI commands consult the Hugging Face Hub cache: `--hf-cache` flag > `server.hf_cache` > false (off).
pub fn hfCacheEnabled(allocator: std.mem.Allocator, io: std.Io, flag_on: bool) bool {
    if (flag_on) return true;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var file = model_settings.load(allocator, io, model_settings.defaultPath(&path_buf));
    defer file.deinit();
    return model_settings.hfCache(false, model_settings.server(&file).hf_cache).value;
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

fn homeDir() []const u8 {
    return std.mem.span(std.c.getenv("HOME") orelse return "/tmp");
}

// ── HF tree listing ─────────────────────────────────────────────────────

pub const RepoFile = hf_pull.RepoFile;
pub const freeRepoFiles = hf_pull.freeRepoFiles;
pub const parseTreeJson = hf_pull.parseTreeJson;

/// Chat-default file selection (mirrors the app's `FileSelection.chatDefault`):
/// top-level files + the `mtp/` spec-decode sidecar + GLM's DFlash2 assistant
/// folder (the one the loader auto-detects); repo housekeeping and demo assets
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
    if (std.mem.indexOfScalar(u8, path, '/')) |slash| {
        if (std.mem.startsWith(u8, path, "mtp/")) return true;
        if (!dflash.isShippedSubdir(path[0..slash])) return false;
        path = path[slash + 1 ..];
        if (path.len == 0 or path[0] == '.' or std.mem.indexOfScalar(u8, path, '/') != null) return false;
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
            if (std.c._errno().* != @intFromEnum(std.c.E.INTR)) return;
        } else if (info.pid == pid) return;
        var ts = std.c.timespec{ .sec = 0, .nsec = 50_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }
}

/// Runs a spawned curl to its end with the reporter holding its pid. The wait honours the caller's stop flag, so a
/// Stop ends the curl even when nothing else signals it; the pid stays unreaped until the wait below, so the signal
/// can never reach another process. `PullCancelled` when the stop asked for the end.
fn runCurlChild(io: std.Io, child: *std.process.Child, reporter: Reporter) !std.process.Child.Term {
    if (!reporter.event(.{ .child = child.id })) {
        child.kill(io);
        _ = reporter.event(.{ .child = null });
        return error.PullCancelled;
    }
    waitExitedUnreaped(child.id.?, reporter.stop);
    _ = reporter.event(.{ .child = null });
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

const HfEnv = pack_update.HfEnv;
const resolveHfToken = pack_update.resolveHfToken;

var hf_header_seq = std.atomic.Value(u32).init(0);

/// The Authorization header for one curl call, kept in a 0600 file passed as `-H @file`: a token in argv shows in `ps`.
const HfAuth = struct {
    arg: ?[]u8 = null,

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
    try list.appendSlice(allocator, &.{ "curl", "-fL", "--retry", "3", "--retry-delay", "2" });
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

const Fetched = struct { status: u16, body: []u8 };

var curl_out_seq = std.atomic.Value(u32).init(0);

/// Runs one curl to completion with its stdout in a temp file: a listing runs to megabytes, and a pipe nobody drains
/// while the wait runs would block curl. The pid reaches the reporter while it runs, so a stop ends it.
fn curlCapture(allocator: std.mem.Allocator, io: std.Io, argv: []const []const u8, reporter: Reporter) ![]u8 {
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
    switch (term) {
        .exited => |code| if (code != 0) return error.FetchFailed,
        else => return error.FetchFailed,
    }
    return std.Io.Dir.cwd().readFileAlloc(io, out, allocator, .limited(64 * 1024 * 1024)) catch return error.FetchFailed;
}

/// GET an HTTPS document via curl and return its status and body. No `-f`: the status is ours to read.
/// `quick` bounds the wait to a few seconds and skips the retries; a pull's calls also hand curl's pid to the
/// reporter and abort on a stalled peer.
fn curlGet(allocator: std.mem.Allocator, io: std.Io, url: []const u8, quick: bool, reporter: Reporter) !Fetched {
    var argv = std.ArrayList([]const u8).empty;
    defer argv.deinit(allocator);
    try argv.appendSlice(allocator, &.{ "curl", "-sL" });
    if (quick) {
        try argv.appendSlice(allocator, &.{ "--connect-timeout", "3", "--max-time", "6" });
    } else {
        try argv.appendSlice(allocator, &curl_doc_bounds);
        try argv.appendSlice(allocator, &.{ "--retry", "3", "--retry-delay", "2" });
    }
    var auth = HfAuth.initProcess(allocator, io) catch return error.FetchFailed;
    defer auth.deinit(allocator, io);
    try auth.appendArgs(&argv, allocator);
    try argv.appendSlice(allocator, &.{ "-w", "\n%{http_code}", url });
    const stdout = try curlCapture(allocator, io, argv.items, reporter);
    defer allocator.free(stdout);
    const cut = std.mem.lastIndexOfScalar(u8, stdout, '\n') orelse return error.FetchFailed;
    const code = std.fmt.parseInt(u16, std.mem.trim(u8, stdout[cut + 1 ..], " \r\n"), 10) catch return error.FetchFailed;
    return .{ .status = code, .body = try allocator.dupe(u8, stdout[0..cut]) };
}

/// GET a small HTTPS document (the tree listing) via curl; returns its body.
/// Quiet on failure: callers report (the REPL health poll EXPECTS failures while the server boots).
fn curlFetch(allocator: std.mem.Allocator, io: std.Io, url: []const u8, reporter: Reporter) ![]u8 {
    const got = try curlGet(allocator, io, url, false, reporter);
    errdefer allocator.free(got.body);
    return switch (statusKind(got.status)) {
        .ok => got.body,
        .not_found => error.NotFound,
        .failed => error.FetchFailed,
    };
}

/// Download one file to `<dest_dir>/<file>` via curl (`-C -` resume onto a
/// .partial, atomic rename on success). `show_progress` inherits stderr so
/// the terminal gets curl's progress bar; the server-side pull passes false.
/// With `expect`, the partial's content id must match before it is renamed into place, else it is deleted
/// and the error is `DownloadCorrupt`.
fn curlDownload(allocator: std.mem.Allocator, io: std.Io, url: []const u8, dest_path: []const u8, show_progress: bool, expect: ?hf_pull.RepoFile, reporter: Reporter) !void {
    const partial = try std.fmt.allocPrint(allocator, "{s}.partial", .{dest_path});
    defer allocator.free(partial);

    var argv = std.ArrayList([]const u8).empty;
    defer argv.deinit(allocator);
    var auth = HfAuth.initProcess(allocator, io) catch return error.DownloadFailed;
    defer auth.deinit(allocator, io);
    try curlBaseArgs(&argv, allocator, auth);
    if (expect) |e| {
        const discarded = hf_pull.claimPartial(io, partial, e) catch false;
        if (discarded) reporter.say("restarted {s} from zero: its partial was for another revision", .{e.path});
    }
    try argv.appendSlice(allocator, &.{ "--create-dirs", "-C", "-", "-o", partial });
    if (show_progress) {
        try argv.append(allocator, "--progress-bar");
    } else {
        try argv.append(allocator, "-sS");
    }
    try argv.append(allocator, url);

    var child = std.process.spawn(io, .{
        .argv = argv.items,
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = if (show_progress) .inherit else .ignore,
    }) catch return error.DownloadFailed;
    const term = runCurlChild(io, &child, reporter) catch |err| switch (err) {
        error.PullCancelled => return error.PullCancelled,
        else => return error.DownloadFailed,
    };
    switch (term) {
        .exited => |code| if (code != 0) return error.DownloadFailed,
        else => return error.DownloadFailed,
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

/// Download `resolved.repo` into `dest_dir`. A file already on disk is kept only when its content id matches the
/// listing (the manifest of the last pull, or a one-time hash of a folder without one); partials resume, and every
/// download is verified before it is renamed into place. Reports per-file progress.
pub fn pullRepo(allocator: std.mem.Allocator, io: std.Io, resolved: Resolved, dest_dir: []const u8, reporter: Reporter, show_progress: bool) !void {
    reporter.say("pulling manifest for {s}", .{resolved.repo});
    const base = hf_pull.endpoint();
    const tree_url = try hf_pull.hfUrl(allocator, base, "/api/models/{s}/tree/main?recursive=true", .{resolved.repo});
    defer allocator.free(tree_url);
    const tree_json = curlFetch(allocator, io, tree_url, reporter) catch |err| {
        if (err == error.PullCancelled) return error.PullCancelled;
        if (err == error.NotFound) {
            reporter.say("error: {s} was not found on Hugging Face: it may not be published yet (or it is private or gated: set HF_TOKEN or run `hf auth login`)", .{resolved.repo});
        } else {
            reporter.say("error: could not list {s} (it timed out or the connection failed; check the name, your network, or HF_TOKEN / `hf auth login` for gated repos)", .{resolved.repo});
        }
        return error.PullFailed;
    };
    defer allocator.free(tree_json);
    const files = parseTreeJson(allocator, tree_json) catch {
        reporter.say("error: unexpected listing for {s}", .{resolved.repo});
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
    setPullMarker(io, dest_dir, resolved.repo) catch {
        reporter.say("error: cannot write to {s}", .{dest_dir});
        return error.PullFailed;
    };

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const old = hf_pull.readManifest(arena_state.allocator(), io, dest_dir);
    const actions = try allocator.alloc(hf_pull.Action, wanted);
    defer allocator.free(actions);
    var to_hash = std.ArrayList(hf_pull.RepoFile).empty;
    defer to_hash.deinit(allocator);
    var hash_slot = std.ArrayList(usize).empty;
    defer hash_slot.deinit(allocator);
    var dest = std.Io.Dir.openDirAbsolute(io, dest_dir, .{}) catch {
        reporter.say("error: cannot read {s}", .{dest_dir});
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
        curlDownload(allocator, io, url, dest_path, show_progress, f.*, reporter) catch |err| {
            if (err == error.PullCancelled) return err;
            if (err == error.DownloadCorrupt) {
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
    const commit = repoCommit(allocator, io, base, resolved.repo, reporter) catch return error.PullCancelled;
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
fn repoCommit(allocator: std.mem.Allocator, io: std.Io, base: []const u8, repo: []const u8, reporter: Reporter) error{PullCancelled}!?[]u8 {
    const url = hf_pull.hfUrl(allocator, base, "/api/models/{s}", .{repo}) catch return null;
    defer allocator.free(url);
    const got = curlFetch(allocator, io, url, reporter) catch |err| switch (err) {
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
    const root = try modelsRootPath(allocator, homeDir());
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
    try pullRepo(allocator, io, resolved, dest, stderr_reporter, true);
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

pub fn cmdPull(allocator: std.mem.Allocator, io: std.Io, name: []const u8) !void {
    const resolved = checkPullable(name) catch |err| switch (err) {
        error.UnknownModel => {
            log.err("unknown model '{s}'\n", .{name});
            printKnownAliases(io);
            std.process.exit(1);
        },
        error.NotBeamster => refuseOrg(io, name),
    };
    const root = try modelsRootPath(allocator, homeDir());
    defer allocator.free(root);
    const dir = try pullFolder(io, allocator, root, resolved.repo);
    defer allocator.free(dir);
    if (!pack_state.of(io, dir).loadable()) warnBelowTier(resolved.repo);
    try pullRepo(allocator, io, resolved, dir, stderr_reporter, true);
    log.info("model at {s}\n", .{dir});
    log.info("run it: sushi run {s}\n", .{name});
}

fn printKnownAliases(io: std.Io) void {
    _ = io;
    log.err("known short names (or beamster/<repo>):\n", .{});
    for (aliases) |a| {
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

/// What asking Hugging Face about one repo returned: its size, "no such repo" (an HTTP error: a pack
/// that is not published yet), or nothing at all (no network, a timeout).
pub const FetchOutcome = union(enum) { size: u64, not_found, offline };

pub const CatalogRow = struct { alias: Alias, size: ?u64, downloaded: bool, published: bool = true, update: ?pack_update.Available = null };

pub const SizeFetch = *const fn (ctx: *anyopaque, repo: []const u8) FetchOutcome;

/// One outcome per alias, in table order. False when the first repo gets no answer at all: Hugging Face
/// is unreachable, and asking the others would only repeat the wait.
pub fn fetchCatalogSizes(ctx: *anyopaque, fetch: SizeFetch, out: *[aliases.len]FetchOutcome) bool {
    for (aliases, 0..) |a, i| {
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
        try w.print("{s: <30} {s: >9}  {s: <10}  {s}{s}{s}\n", .{
            name,
            size,
            if (row.downloaded) "yes" else "no",
            verdictFor(row.alias, ram_gb).label(),
            if (recommended) "  <- recommended" else "",
            if (row.published) "" else "  (not yet published)",
        });
        if (row.update) |u| {
            try w.writeAll("  ");
            try pack_update.listLine(w, u);
        }
    }
}

pub const offline_note = "note: could not reach huggingface.co; showing the local models only, with no sizes or recommendations\n";

fn fetchSizeViaCurl(ctx: *anyopaque, repo: []const u8) FetchOutcome {
    const env: *const ListEnv = @ptrCast(@alignCast(ctx));
    const url = hf_pull.hfUrl(env.allocator, hf_pull.endpoint(), "/api/models/{s}?blobs=true", .{repo}) catch return .offline;
    defer env.allocator.free(url);
    const got = curlGet(env.allocator, env.io, url, true, stderr_reporter) catch return .offline;
    defer env.allocator.free(got.body);
    return switch (statusKind(got.status)) {
        .ok => .{ .size = parseRepoSize(env.allocator, got.body) catch return .offline },
        .not_found => .not_found,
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

const ListEnv = struct { allocator: std.mem.Allocator, io: std.Io };

/// `sushi list`'s size look for one repo, for the server's Downloads catalog.
pub fn fetchRepoSize(allocator: std.mem.Allocator, io: std.Io, repo: []const u8) FetchOutcome {
    var env = ListEnv{ .allocator = allocator, .io = io };
    return fetchSizeViaCurl(&env, repo);
}

/// One repo's document for the server's Downloads catalog: its size for the page and its files for the space
/// pre-check, which bills the listed bytes a folder already holds instead of the folder's own bytes.
pub const RepoListing = struct { size: u64, files: []hf_pull.RepoFile };

pub const ListingOutcome = union(enum) { listed: RepoListing, not_found, offline };

pub fn fetchRepoListing(allocator: std.mem.Allocator, io: std.Io, repo: []const u8) ListingOutcome {
    var env = ListEnv{ .allocator = allocator, .io = io };
    return fetchListingViaCurl(&env, repo);
}

fn fetchListingViaCurl(ctx: *anyopaque, repo: []const u8) ListingOutcome {
    const env: *const ListEnv = @ptrCast(@alignCast(ctx));
    const url = hf_pull.hfUrl(env.allocator, hf_pull.endpoint(), "/api/models/{s}?blobs=true", .{repo}) catch return .offline;
    defer env.allocator.free(url);
    const got = curlGet(env.allocator, env.io, url, true, stderr_reporter) catch return .offline;
    defer env.allocator.free(got.body);
    switch (statusKind(got.status)) {
        .ok => {},
        .not_found => return .not_found,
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
    if (statusKind(got.status) != .ok) return null;
    return download_progress.parseOrgPacks(allocator, got.body, HF_ORG) catch null;
}

/// A catalog row from what the API said about the repo: a pack it does not return is listed as not yet
/// published, without a size.
pub fn catalogRow(a: Alias, outcome: FetchOutcome, downloaded: bool) CatalogRow {
    return switch (outcome) {
        .size => |bytes| .{ .alias = a, .size = bytes, .downloaded = downloaded },
        .not_found, .offline => .{ .alias = a, .size = null, .downloaded = downloaded, .published = outcome != .not_found },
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
    found: ?pack_update.Available = null,

    fn run(self: *UpdateJob) void {
        switch (pack_update.checkPack(self.arena.allocator(), self.io, &known_packs, self.path)) {
            .available => |a| self.found = a,
            else => {},
        }
    }
};

/// Whether a local model row (`name` as `list` prints it) is one of the catalog packs.
fn isCatalogName(name: []const u8) bool {
    for (aliases) |a| {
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
    const root = try modelsRootPath(allocator, homeDir());
    defer allocator.free(root);
    const use_hf = hfCacheEnabled(allocator, io, opts.hf_cache);
    const hf_root = if (use_hf) model_discovery.hfHubCacheRoot(allocator) catch null else null;
    defer if (hf_root) |hr| allocator.free(hr);

    var out_buf: [4096]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const w = &stdout_w.interface;
    defer w.flush() catch {};

    var env = ListEnv{ .allocator = allocator, .io = io };
    var outcomes: [aliases.len]FetchOutcome = undefined;
    const online = fetchCatalogSizes(&env, &fetchSizeViaCurl, &outcomes);
    const check_packs = online and packChecksOn(allocator, io);
    if (online) {
        var rows: [aliases.len]CatalogRow = undefined;
        var jobs: [aliases.len]?UpdateJob = @splat(null);
        var paths: [aliases.len]?[]u8 = @splat(null);
        var threads: [aliases.len]?std.Thread = @splat(null);
        defer for (&jobs, &paths) |*j, p| {
            if (j.*) |*job| job.arena.deinit();
            if (p) |pp| allocator.free(pp);
        };
        for (aliases, 0..) |a, i| {
            paths[i] = catalogPackPath(io, allocator, root, a.repo) orelse
                if (hf_root) |hr| model_discovery.hfCachePackPath(io, allocator, hr, a.repo) else null;
            rows[i] = catalogRow(a, outcomes[i], paths[i] != null);
        }
        // Each downloaded pack asks Hugging Face for its revision at the same time, so a slow answer costs one wait.
        for (&jobs, &threads, paths) |*j, *t, p| {
            if (!check_packs) break;
            const path = p orelse continue;
            j.* = .{ .io = io, .path = path };
            t.* = std.Thread.spawn(.{}, UpdateJob.run, .{&j.*.?}) catch null;
            if (t.* == null) j.*.?.run();
        }
        for (threads) |t| if (t) |th| th.join();
        for (&rows, jobs) |*row, j| if (j) |job| {
            row.update = job.found;
        };
        try writeCatalog(w, installedGb(status.getTotalMemBytes()), &rows);
        try w.writeAll("\n");
    } else {
        try w.writeAll(offline_note);
    }

    var seen_arena = std.heap.ArenaAllocator.init(allocator);
    defer seen_arena.deinit();
    const sa = seen_arena.allocator();
    var seen: std.StringHashMapUnmanaged(void) = .empty;

    var count: usize = 0;
    var root_opened = false;
    if (std.Io.Dir.openDirAbsolute(io, root, .{ .iterate = true })) |d| {
        var dir = d;
        defer dir.close(io);
        root_opened = true;
        var it = dir.iterate();
        while (it.next(io) catch null) |entry| {
            if (!treeEntryDescends(entry.kind)) continue;
            if (entry.name.len == 0 or entry.name[0] == '.') continue;
            var sub = dir.openDir(io, entry.name, .{ .iterate = true }) catch continue;
            defer sub.close(io);
            if (isModelDir(io, &sub)) {
                try markSeen(sa, &seen, entry.name);
                if (online and isCatalogName(entry.name)) continue;
                try printLocalHeader(w, count);
                try printModelRow(io, allocator, w, &sub, entry.name, root, check_packs);
                count += 1;
                continue;
            }
            // org/ level: one more hop down.
            var sub_it = sub.iterate();
            while (sub_it.next(io) catch null) |sub_entry| {
                if (!treeEntryDescends(sub_entry.kind)) continue;
                var leaf = sub.openDir(io, sub_entry.name, .{ .iterate = true }) catch continue;
                defer leaf.close(io);
                if (!isModelDir(io, &leaf)) continue;
                var name_buf: [512]u8 = undefined;
                const full = std.fmt.bufPrint(&name_buf, "{s}/{s}", .{ entry.name, sub_entry.name }) catch continue;
                try markSeen(sa, &seen, full);
                if (online and isCatalogName(full)) continue;
                try printLocalHeader(w, count);
                try printModelRow(io, allocator, w, &leaf, full, root, check_packs);
                count += 1;
            }
        }
    } else |_| {}

    if (hf_root) |hr| if (!std.mem.eql(u8, hr, root)) {
        // Quiet `[discovery] skip ...` info lines so non-MLX / partial repos in the HF cache don't spam stderr.
        const prev_level = log.getLevel();
        if (@intFromEnum(prev_level) > @intFromEnum(log.Level.warn)) log.setLevel(.warn);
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
            // A build whose archs ship no pack yet (Hy4-Flash alone) has no name to suggest.
            if (packs.aliases.len > 0) try w.print("try: sushi pull {s}\n", .{packs.aliases[0].name});
        } else if (packs.aliases.len > 0) {
            try w.print("(none) — try: sushi pull {s}\n", .{packs.aliases[0].name});
        } else {
            try w.writeAll("(none)\n");
        }
    }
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
    switch (pack_update.checkPack(arena_state.allocator(), io, &known_packs, abs)) {
        .available => |u| {
            try w.writeAll("  ");
            try pack_update.listLine(w, u);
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

    pub fn toolsJson(o: ReplOptions, vision: bool) ?[]const u8 {
        return if (o.tools) repl_tools.definitionsJson(vision, o.edit) else null;
    }
};

fn nonEmpty(s: ?[]const u8) ?[]const u8 {
    const v = s orelse return null;
    return if (v.len > 0) v else null;
}

fn resolveReplApiKeyWithEnv(explicit: ?[]const u8, global_key: ?[]const u8, env_key: ?[]const u8) ?[]const u8 {
    return nonEmpty(explicit) orelse nonEmpty(global_key) orelse nonEmpty(env_key);
}

/// Resolves the API key for local `sushi run` / REPL HTTP requests: explicit option, else server launch
/// `--api-key`/`--api-key-env`, else `SUSHI_API_KEY` environment variable.
pub fn resolveReplApiKey(explicit: ?[]const u8) ?[]const u8 {
    const env_val: ?[]const u8 = if (std.c.getenv("SUSHI_API_KEY")) |v| std.mem.span(v) else null;
    return resolveReplApiKeyWithEnv(explicit, @import("server_state.zig").g_api_key, env_val);
}

/// The one switch for the prompt-lookup drafts in MTP rounds and GLM DFlash2; `--no-mtp` is a separate flag and never implies it.
pub fn isNoMtpLookupFlag(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--no-mtp-lookup");
}

/// `on`/`off` for `--tool` and `/tool`.
pub fn parseToolSwitch(word: []const u8) ?bool {
    if (std.mem.eql(u8, word, "on")) return true;
    if (std.mem.eql(u8, word, "off")) return false;
    return null;
}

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

pub const ThinkFlag = struct { think: Think, consumed: bool };

/// `--think <effort>` requires an explicit effort word.
pub fn parseThinkFlag(next: ?[]const u8) error{Usage}!ThinkFlag {
    if (next) |w| if (effort_mod.parseEffort(w)) |e| return .{ .think = .{ .effort = e }, .consumed = true };
    return error.Usage;
}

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

fn writeEffortOptions(w: *std.Io.Writer, accepted: []const effort_mod.Effort) !void {
    const all = std.enums.values(effort_mod.Effort);
    const list = if (accepted.len > 0) accepted else all;
    for (list, 0..) |e, i| try w.print("{s}{s}", .{ if (i > 0) ", " else "", @tagName(e) });
}

/// Same text as the server's 400 (`request_policy.effortRefusal`).
pub fn writeEffortRefusal(w: *std.Io.Writer, word: []const u8, model_id: []const u8, accepted: []const effort_mod.Effort) !void {
    try w.print("reasoning effort '{s}' is not supported by {s}; use one of: ", .{ word, model_id });
    try writeEffortOptions(w, accepted);
}

/// The server's `[effort]` line, when `/think` re-routed `asked`. False when the word was accepted as itself.
pub fn writeEffortReroute(w: *std.Io.Writer, model_id: []const u8, asked: effort_mod.Effort, accepted: []const effort_mod.EffortArm) !bool {
    if (accepted.len == 0) return false;
    const pick = effort_mod.selectEffortPick(accepted, asked) orelse return false;
    const from = pick.rerouted_from orelse return false;
    try w.print("[effort] " ++ effort_mod.effort_reroute_notice ++ "\n", .{ model_id, @tagName(from), @tagName(pick.effort) });
    return true;
}

fn writeResponseEffortNotice(w: *std.Io.Writer, head: std.http.Client.Response.Head) !void {
    var it = head.iterateHeaders();
    while (it.next()) |h| {
        if (!std.ascii.eqlIgnoreCase(h.name, "x-sushi-effort-notice")) continue;
        const text = std.mem.trim(u8, h.value, " \t");
        if (text.len == 0) return;
        try w.print("[effort] {s}\n", .{text});
        return;
    }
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

/// /v1/chat/completions request body for the REPL conversation so far;
/// `tools` is the OpenAI tools array to offer, null for none.
pub fn buildReplChatBody(allocator: std.mem.Allocator, history: []const Turn, think: Think, tools: ?[]const u8) ![]u8 {
    return buildChatBody(allocator, history, think, tools, null);
}

pub const PromptSampling = struct { max_tokens: u32 = 100, temperature: f32 = 0, top_p: f32 = 1, top_k: u32 = 0 };

fn buildChatBody(allocator: std.mem.Allocator, history: []const Turn, think: Think, tools: ?[]const u8, sampling: ?PromptSampling) ![]u8 {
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
    if (root.get("error")) |e| {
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
    }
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
        if (ms > 0) stats.eval_duration_ns = @intFromFloat(ms * 1e6);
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
    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();
    // Big checkpoints take a while to fault in; poll patiently.
    var waited_ms: u64 = 0;
    var ready = false;
    while (waited_ms < 15 * 60 * 1000) {
        if (client.fetch(.{ .location = .{ .url = health_url }, .keep_alive = false })) |response| {
            if (response.status == .ok) {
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
    try writeReadyBanner(w, vision, port, formatPromptStatus(&state_buf, driver.tools.root, homeDir(), opts.tools));
    var version_buf: [64]u8 = undefined;
    try writeUpdateNotice(w, update.availableVersion(&version_buf), update.homebrewInstall());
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
        try writePrompt(w, formatPromptStatus(&state_buf, driver.tools.root, homeDir(), opts.tools));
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
        runToolTurn(allocator, &history, think, opts.toolsJson(vision), driver.turnDriver()) catch |err| {
            try w.print("\n[error: {s}]\n", .{@errorName(err)});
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
    if (brew) return w.print(">>> sushi {s} is available: run {s}\n", .{ v, update.brew_upgrade });
    try w.print(">>> sushi {s} is available: /update installs it and restarts this chat on the same model\n", .{v});
}

/// `/update`: a fresh check; with a newer release the REPL ends, and main replaces the process with the updater,
/// which restarts `sushi run` on the same model. True when the REPL should end.
fn replUpdate(allocator: std.mem.Allocator, io: std.Io, w: *std.Io.Writer) !bool {
    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var why_buf: [512]u8 = undefined;
    if (update.selfInstallRefusal(io, &path_buf, &why_buf)) |why| {
        try w.print("update: {s}\n", .{why});
        return false;
    }
    const found = update.checkNow(arena_state.allocator(), io, false) catch {
        try w.print("update: could not read the release list\n", .{});
        return false;
    };
    const r = found orelse {
        try w.print("update: no release carries {s}\n", .{update.asset});
        return false;
    };
    if (!update.isNewer(r.version, update.version)) {
        try w.print("sushi {s} is up to date\n", .{update.version});
        return false;
    }
    try w.print("updating to sushi {s}; this chat restarts on the same model\n", .{r.version});
    try w.flush();
    update.relaunch_requested.store(true, .release);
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
        switch (try repl_tools.changeRoot(allocator, io, tools.root, homeDir(), path)) {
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
    const url = switch (try repl_tools.loadUserImage(allocator, tools.io, tools.root, homeDir(), path)) {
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
    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();
    const auth = if (api_key) |k| std.fmt.allocPrint(allocator, "Bearer {s}", .{k}) catch return null else null;
    defer if (auth) |v| allocator.free(v);
    var models_body: std.Io.Writer.Allocating = .init(allocator);
    defer models_body.deinit();
    const res = client.fetch(.{
        .location = .{ .url = models_url },
        .keep_alive = false,
        .redirect_behavior = .unhandled,
        .headers = .{
            .authorization = if (auth) |v| .{ .override = v } else .omit,
        },
        .response_writer = &models_body.writer,
    }) catch return null;
    if (res.status != .ok) return null;
    return parseModelEfforts(allocator, models_body.written()) catch null;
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

fn streamOneTurnWithKey(allocator: std.mem.Allocator, io: std.Io, url: []const u8, body: []const u8, api_key: ?[]const u8, w: *std.Io.Writer) !Reply {
    const auth = if (api_key) |k| try std.fmt.allocPrint(allocator, "Bearer {s}", .{k}) else null;
    defer if (auth) |v| allocator.free(v);
    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();
    var req = try client.request(.POST, try std.Uri.parse(url), .{
        .keep_alive = false,
        .redirect_behavior = .unhandled,
        .headers = .{
            .content_type = .{ .override = "application/json" },
            .accept_encoding = .{ .override = "identity" },
            .authorization = if (auth) |v| .{ .override = v } else .omit,
        },
    });
    defer req.deinit();
    req.transfer_encoding = .{ .content_length = body.len };
    var request_body = try req.sendBodyUnflushed(&.{});
    try request_body.writer.writeAll(body);
    try request_body.end();
    try req.connection.?.flush();
    var head_buffer: [8192]u8 = undefined;
    var response = try req.receiveHead(&head_buffer);
    if (response.head.status == .ok) try writeResponseEffortNotice(w, response.head);
    var out_buf: [64 * 1024]u8 = undefined;
    const r = response.reader(&out_buf);
    if (response.head.status != .ok) {
        const detail = try r.allocRemaining(allocator, .limited(64 * 1024));
        defer allocator.free(detail);
        try w.print("[server error HTTP {d}: ", .{@backingInt(response.head.status)});
        var detail_filter: repl_tools.TermFilter = .{};
        try detail_filter.write(w, detail);
        try w.writeAll("]\n");
        try w.flush();
        return error.ReplHttpStatus;
    }
    return readReplStreamWithLimit(allocator, r, w, max_sse_line_bytes);
}

fn readReplStreamWithLimit(allocator: std.mem.Allocator, r: *std.Io.Reader, w: *std.Io.Writer, max_line_bytes: usize) !Reply {
    var full = std.ArrayList(u8).empty;
    errdefer full.deinit(allocator);
    var calls = std.ArrayList(ToolCall).empty;
    errdefer {
        for (calls.items) |c| c.deinit(allocator);
        calls.deinit(allocator);
    }
    var stats: ReplStats = .{};
    // The thought prints dim so a thinking turn never looks frozen.
    var in_thought = false;
    defer if (in_thought) w.writeAll("\x1b[0m") catch {};
    // The model's text reaches the terminal only through these: a page it read can steer what it emits.
    var thought_filter: repl_tools.TermFilter = .{};
    var answer_filter: repl_tools.TermFilter = .{};
    var line_buf: std.Io.Writer.Allocating = .init(allocator);
    defer line_buf.deinit();

    while (try readSseLine(r, &line_buf, max_line_bytes)) |line| {
        if (line.len == 0) continue;
        const delta = parseReplLine(allocator, line) orelse continue;
        defer delta.deinit(allocator);
        if (delta.err) |e| {
            var err_filter: repl_tools.TermFilter = .{};
            try w.writeAll("[server error: ");
            try err_filter.write(w, e);
            try w.writeAll("]");
            try w.flush();
            break;
        }
        for (delta.tool_calls) |tc| try mergeToolCallDelta(allocator, &calls, tc);
        if (delta.reasoning) |t| {
            if (!in_thought) try w.writeAll("\x1b[2m");
            in_thought = true;
            try thought_filter.write(w, t);
            try w.flush();
        }
        if (delta.content.len > 0) {
            if (in_thought) try w.writeAll("\x1b[0m\n");
            in_thought = false;
            try answer_filter.write(w, delta.content);
            try w.flush();
            try full.appendSlice(allocator, delta.content);
        }
        if (delta.stats.eval_count > 0 or delta.stats.prompt_n > 0) stats = delta.stats;
        if (delta.done) {
            var stats_buf: [160]u8 = undefined;
            const stats_line = formatReplStats(&stats_buf, stats);
            if (stats_line.len > 0) try w.print("\n{s}", .{stats_line});
            break;
        }
    }
    const content = try full.toOwnedSlice(allocator);
    errdefer allocator.free(content);
    return .{ .content = content, .tool_calls = try calls.toOwnedSlice(allocator) };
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

// ── Tests ───────────────────────────────────────────────────────────────

const testing = std.testing;

test "cli: --no-mtp-lookup is its own flag, not --no-mtp" {
    try testing.expect(isNoMtpLookupFlag("--no-mtp-lookup"));
    for ([_][]const u8{ "--no-mtp", "--mtp", "--no-mtp-lookups", "--mtp-lookup" }) |other| {
        try testing.expect(!isNoMtpLookupFlag(other));
    }
}

test "cli: resolveShortName aliases, tags, org/repo, hf.co, unknown" {

    try test_note.needArchs(&.{ "qwen4", "mimo2", "glm5", "dsv41" });
    // Bare alias picks the family default.
    try testing.expectEqualStrings("beamster/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw", resolveShortName("qwen3.8-flash-next").?.repo);
    // Tagged alias, case-insensitive.
    try testing.expectEqualStrings("beamster/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw", resolveShortName("qwen3.8-flash-next:2.75bpw").?.repo);
    // The packs the 2.75bpw one replaced are no longer short names.
    try testing.expect(resolveShortName("qwen3.8-flash-next:2.6bpw") == null);
    try testing.expect(resolveShortName("qwen3.8-flash-next:3bpw") == null);
    try testing.expectEqualStrings("beamster/Qwen3.8-Flash-Next-Sushi-4bpw", resolveShortName("QWEN3.8-FLASH-NEXT:4BPW").?.repo);
    // :latest behaves like bare.
    try testing.expectEqualStrings("beamster/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw", resolveShortName("qwen3.8-flash-next:latest").?.repo);
    // MiMo's one published pack, bare or tagged.
    try testing.expectEqualStrings("beamster/MiMo-V2.6-Flash-Sushi-2.3bpw", resolveShortName("mimo-v2.6-flash").?.repo);
    try testing.expectEqualStrings("beamster/MiMo-V2.6-Flash-Sushi-2.3bpw", resolveShortName("MiMo-V2.6-Flash:2.3bpw").?.repo);
    try testing.expectEqualStrings("beamster/Qwen3.8-Flash-Next-Sushi-2bpw", resolveShortName("qwen3.8-flash-next:2bpw").?.repo);
    try testing.expectEqualStrings("beamster/GLM-5.3-Flash-Sushi-2.4bpw", resolveShortName("glm-5.3-flash").?.repo);
    try testing.expectEqualStrings("beamster/GLM-5.3-Flash-Sushi-2bpw", resolveShortName("glm-5.3-flash:2bpw").?.repo);
    try testing.expectEqualStrings("beamster/GLM-5.3-Flash-Sushi-2.4bpw", resolveShortName("GLM-5.3-Flash:2.4bpw").?.repo);
    try testing.expectEqualStrings("beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw", resolveShortName("deepseek-v4.1-flash").?.repo);
    try testing.expectEqualStrings("beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw", resolveShortName("DeepSeek-V4.1-Flash:1.75bpw").?.repo);
    // Direct org/repo passthrough, tag stripped, hf.co prefixes stripped.
    try testing.expectEqualStrings("org/repo", resolveShortName("org/repo").?.repo);
    try testing.expectEqualStrings("org/repo", resolveShortName("org/repo:latest").?.repo);
    try testing.expectEqualStrings("org/repo", resolveShortName("hf.co/org/repo").?.repo);
    try testing.expectEqualStrings("org/repo", resolveShortName("https://huggingface.co/org/repo").?.repo);
    // Unknown alias-shaped name → null; upstream families are not served.
    try testing.expect(resolveShortName("doesnotexist") == null);
    try testing.expect(resolveShortName("qwen3.8-flash-next:nosuchtag") == null);
    try testing.expect(resolveShortName("unlisted-pack") == null);
}

test "pull: a listed path that leaves the pack folder is never downloaded" {
    for ([_][]const u8{ "mtp/../x", "mtp/../../../x", "../x", "/etc/x", "mtp//x" }) |p| try testing.expect(!wantedFile(p));
    for ([_][]const u8{ "config.json", "mtp/weights.safetensors", "model-00001.safetensors" }) |p| try testing.expect(wantedFile(p));
}

test "pull: only the beamster org, an alias or beamster/<repo>, before anything downloads" {

    try test_note.needArchs(&.{"qwen4"});
    try testing.expectEqualStrings("beamster/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw", (try checkPullable("qwen3.8-flash-next:2.75bpw")).repo);
    try testing.expectEqualStrings("beamster/Some-Pack", (try checkPullable("beamster/Some-Pack")).repo);
    try testing.expectEqualStrings("beamster/Some-Pack", (try checkPullable("hf.co/beamster/Some-Pack:latest")).repo);
    try testing.expectEqualStrings("Beamster/Some-Pack", (try checkPullable("Beamster/Some-Pack")).repo);
    try testing.expectError(error.NotBeamster, checkPullable("someone/else"));
    try testing.expectError(error.NotBeamster, checkPullable("https://huggingface.co/Qwen/Qwen3.8-Flash-Next"));
    try testing.expectError(error.NotBeamster, checkPullable("beamster-fake/pack"));
    try testing.expectError(error.NotBeamster, checkPullable("beamster/a/b"));
    try testing.expectError(error.UnknownModel, checkPullable("unlisted-pack"));
    for ([_][]const u8{
        "beamster/",
        "beamster",
        "beamster/..",
        "beamster/.",
        "beamster/a..b",
        "beamster/foo; rm -rf /",
        "beamster/foo\nbar",
        "beamster/foo\rbar",
        "beamster/foo\"bar",
        "beamster/foo'bar",
        "beamster/foo$(id)",
        "beamster/foo`id`",
        "beamster/a b",
        "beamster/a\x00",
    }) |bad| {
        try testing.expect(!isBeamsterRepo(bad));
        if (std.mem.indexOfScalar(u8, bad, '/') != null) {
            try testing.expectError(error.NotBeamster, checkPullable(bad));
        }
    }
}

test "pull and list reject stray arguments" {
    try testing.expectEqualStrings("m", try parsePullArgs(&.{"m"}));
    try testing.expectError(error.MissingModel, parsePullArgs(&.{}));
    try testing.expectError(error.UnexpectedArgument, parsePullArgs(&.{ "m", "--anything" }));
    try testing.expectEqual(ListOptions{ .hf_cache = false }, try parseListArgs(&.{}));
    try testing.expectEqual(ListOptions{ .hf_cache = true }, try parseListArgs(&.{"--hf-cache"}));
    try testing.expectError(error.UnexpectedArgument, parseListArgs(&.{"--anything"}));
}

test "cli: hy4-flash resolves to its 4bpw pack and hy4-flash:2.25bpw to the other, each recommended by RAM" {
    try test_note.needArchs(&.{"hy4flash"});
    try testing.expectEqualStrings("beamster/Hy4-Flash-Sushi-STQ-4bpw", resolveShortName("hy4-flash").?.repo);
    try testing.expectEqualStrings("beamster/Hy4-Flash-Sushi-STQ-4bpw", resolveShortName("Hy4-Flash:4bpw").?.repo);
    try testing.expectEqualStrings("beamster/Hy4-Flash-Sushi-STQ-2.25bpw", resolveShortName("hy4-flash:2.25bpw").?.repo);
    try testing.expect(resolveShortName("hy4-flash:3bpw") == null);
    try testing.expect(recommendedAlias("hy4-flash", 47) == null);
    try testing.expectEqualStrings("2.25bpw", recommendedAlias("hy4-flash", 48).?.tag);
    try testing.expectEqualStrings("2.25bpw", recommendedAlias("hy4-flash", 95).?.tag);
    try testing.expectEqualStrings("4bpw", recommendedAlias("hy4-flash", 96).?.tag);
    try testing.expectEqualStrings("4bpw", recommendedAlias("hy4-flash", 128).?.tag);
}

test "memory tiers: installed RAM rounds down to whole GB and picks fits or may stream" {

    try test_note.needArchs(&.{ "qwen4", "mimo2", "glm5", "dsv41" });
    const gb: u64 = 1 << 30;
    try testing.expectEqual(@as(u64, 64), installedGb(68_719_476_736));
    try testing.expectEqual(@as(u64, 63), installedGb(64 * gb - 1));
    try testing.expectEqual(@as(u64, 48), installedGb(51_539_607_552));
    try testing.expectEqual(@as(u64, 128), installedGb(128 * gb + 12345));
    const q2 = resolveShortName("qwen3.8-flash-next:2bpw").?.repo;
    const a2 = aliasForRepo(q2).?;
    try testing.expectEqual(Verdict.may_stream, verdictFor(a2, 32));
    try testing.expectEqual(Verdict.may_stream, verdictFor(a2, 47));
    try testing.expectEqual(Verdict.fits, verdictFor(a2, 48));
    const a275 = aliasForRepo(resolveShortName("qwen3.8-flash-next:2.75bpw").?.repo).?;
    const a4 = aliasForRepo(resolveShortName("qwen3.8-flash-next:4bpw").?.repo).?;
    try testing.expectEqual(Verdict.may_stream, verdictFor(a275, 63));
    try testing.expectEqual(Verdict.fits, verdictFor(a275, 64));
    try testing.expectEqual(Verdict.may_stream, verdictFor(a4, 95));
    try testing.expectEqual(Verdict.fits, verdictFor(a4, 96));
    for ([_][]const u8{ "mimo-v2.6-flash", "glm-5.3-flash" }) |name| {
        const a = aliasForRepo(resolveShortName(name).?.repo).?;
        try testing.expectEqual(Verdict.may_stream, verdictFor(a, 96));
        try testing.expectEqual(Verdict.fits, verdictFor(a, 128));
    }
    // The 80 GiB expert-cache launch fits a 96 GB Mac at a 93,000 MB GPU limit; below it the pack may stream.
    const dsv41 = aliasForRepo(resolveShortName("deepseek-v4.1-flash").?.repo).?;
    try testing.expectEqual(Verdict.may_stream, verdictFor(dsv41, 95));
    try testing.expectEqual(Verdict.fits, verdictFor(dsv41, 96));
    const glm2 = aliasForRepo(resolveShortName("glm-5.3-flash:2bpw").?.repo).?;
    try testing.expectEqual(Verdict.may_stream, verdictFor(glm2, 95));
    try testing.expectEqual(Verdict.fits, verdictFor(glm2, 96));
}

test "list recommends one pack per family from the tier table" {

    try test_note.needArchs(&.{ "qwen4", "mimo2", "glm5", "dsv41" });
    const q = "qwen3.8-flash-next";
    try testing.expect(recommendedAlias(q, 16) == null);
    try testing.expectEqualStrings("2bpw", recommendedAlias(q, 32).?.tag);
    try testing.expectEqualStrings("2bpw", recommendedAlias(q, 48).?.tag);
    try testing.expectEqualStrings("2.75bpw", recommendedAlias(q, 64).?.tag);
    try testing.expectEqualStrings("2.75bpw", recommendedAlias(q, 95).?.tag);
    try testing.expectEqualStrings("4bpw", recommendedAlias(q, 96).?.tag);
    try testing.expectEqualStrings("4bpw", recommendedAlias(q, 128).?.tag);
    try testing.expect(recommendedAlias("mimo-v2.6-flash", 96) == null);
    try testing.expectEqualStrings("2.3bpw", recommendedAlias("mimo-v2.6-flash", 128).?.tag);
    try testing.expect(recommendedAlias("glm-5.3-flash", 95) == null);
    try testing.expectEqualStrings("2bpw", recommendedAlias("glm-5.3-flash", 96).?.tag);
    try testing.expectEqualStrings("2bpw", recommendedAlias("glm-5.3-flash", 127).?.tag);
    try testing.expectEqualStrings("2.4bpw", recommendedAlias("glm-5.3-flash", 128).?.tag);
    try testing.expect(recommendedAlias("deepseek-v4.1-flash", 95) == null);
    try testing.expectEqualStrings("1.75bpw", recommendedAlias("deepseek-v4.1-flash", 96).?.tag);
    try testing.expectEqualStrings("1.75bpw", recommendedAlias("deepseek-v4.1-flash", 255).?.tag);
    try testing.expectEqualStrings("2.7bpw", recommendedAlias("deepseek-v4.1-flash", 256).?.tag);
    try testing.expectEqualStrings("beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw", resolveShortName("deepseek-v4.1-flash").?.repo);
    try testing.expectEqualStrings("beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw", resolveShortName("deepseek-v4.1-flash:2.7bpw").?.repo);
}

test "pull warns only below the documented tier, naming --memory-budget-gb" {

    try test_note.needArchs(&.{ "qwen4", "dsv41" });
    var buf: [256]u8 = undefined;
    try testing.expect(tierWarning(&buf, "beamster/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw", 64) == null);
    try testing.expect(tierWarning(&buf, "beamster/unlisted-pack", 8) == null);
    const warn = tierWarning(&buf, "beamster/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw", 48).?;
    try testing.expect(std.mem.indexOf(u8, warn, "documented 64 GB") != null);
    try testing.expect(std.mem.indexOf(u8, warn, "--memory-budget-gb") != null);
    const dsv41_warn = tierWarning(&buf, "beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw", 64).?;
    try testing.expect(std.mem.indexOf(u8, dsv41_warn, "documented 96 GB") != null);
}

const FakeFetch = struct {
    reachable: bool,
    /// The repo the API does not return (an unpublished pack).
    missing: []const u8 = "",

    fn fetch(ctx: *anyopaque, repo: []const u8) FetchOutcome {
        const self: *const FakeFetch = @ptrCast(@alignCast(ctx));
        if (!self.reachable) return .offline;
        if (std.mem.eql(u8, repo, self.missing)) return .not_found;
        return .{ .size = @as(u64, repo.len) << 30 };
    }
};

test "list: Hugging Face unreachable falls back to the local models, with no sizes" {
    var down = FakeFetch{ .reachable = false };
    var outcomes: [aliases.len]FetchOutcome = undefined;
    try testing.expect(!fetchCatalogSizes(&down, &FakeFetch.fetch, &outcomes));
    var up = FakeFetch{ .reachable = true };
    try testing.expect(fetchCatalogSizes(&up, &FakeFetch.fetch, &outcomes));
    for (outcomes) |outcome| try testing.expect(outcome == .size);
}

test "list: a pack the API does not return is listed as not yet published, without a size" {

    try test_note.needArchs(&.{"glm5"});
    var api = FakeFetch{ .reachable = true, .missing = "beamster/GLM-5.3-Flash-Sushi-2bpw" };
    var outcomes: [aliases.len]FetchOutcome = undefined;
    try testing.expect(fetchCatalogSizes(&api, &FakeFetch.fetch, &outcomes));
    var rows: [aliases.len]CatalogRow = undefined;
    for (aliases, 0..) |a, i| rows[i] = catalogRow(a, outcomes[i], false);
    var buf: [2048]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try writeCatalog(&w, 96, &rows);
    var found: usize = 0;
    var lines = std.mem.splitScalar(u8, w.buffered(), '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "glm-5.3-flash:2bpw")) continue;
        found += 1;
        try testing.expect(std.mem.indexOf(u8, line, "(not yet published)") != null);
        try testing.expect(std.mem.indexOf(u8, line, "?") != null);
        try testing.expect(std.mem.indexOf(u8, line, "fits") != null);
    }
    try testing.expectEqual(@as(usize, 1), found);
    try testing.expect(std.mem.indexOf(u8, w.buffered(), "(not yet published)") == std.mem.lastIndexOf(u8, w.buffered(), "(not yet published)"));
}

test "pull: Hugging Face's 401/403/404 mean a missing repo, other failures mean try later" {
    try testing.expect(statusKind(200) == .ok);
    try testing.expect(statusKind(401) == .not_found);
    try testing.expect(statusKind(403) == .not_found);
    try testing.expect(statusKind(404) == .not_found);
    try testing.expect(statusKind(429) == .failed);
    try testing.expect(statusKind(503) == .failed);
}

test "list on a 64 GB Mac: sizes, downloaded, verdicts, and one pack recommended per model, Qwen 2.75bpw and Hy4-Flash 2.25bpw" {

    try test_note.needArchs(&.{"qwen4"});
    var rows: [aliases.len]CatalogRow = undefined;
    for (aliases, 0..) |a, i| rows[i] = .{ .alias = a, .size = (@as(u64, i) + 1) << 30, .downloaded = i == 1 };
    var buf: [2048]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try writeCatalog(&w, installedGb(68_719_476_736), &rows);
    const out = w.buffered();
    try testing.expect(std.mem.indexOf(u8, out, "This Mac: 64 GB") != null);
    var lines = std.mem.splitScalar(u8, out, '\n');
    var recommended: usize = 0;
    var qwen = false;
    var hy4 = false;
    while (lines.next()) |line| {
        if (std.mem.indexOf(u8, line, "<- recommended") == null) continue;
        recommended += 1;
        try testing.expect(std.mem.indexOf(u8, line, "fits") != null);
        if (std.mem.startsWith(u8, line, "qwen3.8-flash-next:2.75bpw")) {
            qwen = true;
            // The second row is the downloaded one.
            try testing.expect(std.mem.indexOf(u8, line, "yes") != null);
        } else if (std.mem.startsWith(u8, line, "hy4-flash:2.25bpw")) hy4 = true;
    }
    try testing.expect(qwen and hy4);
    try testing.expectEqual(@as(usize, 2), recommended);
    try testing.expect(std.mem.indexOf(u8, out, "may stream (--memory-budget-gb)") != null);
}

test "list: a pack size is the sum of its Hugging Face blob sizes" {
    try testing.expectEqual(@as(u64, 600), try parseRepoSize(testing.allocator,
        \\{"siblings":[{"rfilename":"config.json","size":100},{"rfilename":"model.safetensors","size":500},{"rfilename":"x"}]}
    ));
    try testing.expectError(error.InvalidModelInfo, parseRepoSize(testing.allocator, "[]"));
    try testing.expectError(error.InvalidModelInfo, parseRepoSize(testing.allocator, "not json"));
    // The same document's files, as the Downloads space pre-check bills them.
    const files = try parseRepoFiles(testing.allocator,
        \\{"siblings":[{"rfilename":"config.json","size":100},{"rfilename":"model.safetensors","size":500},{"rfilename":"x"}]}
    );
    defer hf_pull.freeRepoFiles(testing.allocator, files);
    try testing.expectEqual(@as(usize, 2), files.len);
    try testing.expectEqualStrings("config.json", files[0].path);
    try testing.expectEqual(@as(u64, 100), files[0].size);
    try testing.expectEqualStrings("model.safetensors", files[1].path);
    try testing.expectEqual(@as(u64, 500), files[1].size);
    try testing.expectError(error.InvalidModelInfo, parseRepoFiles(testing.allocator, "[]"));
}

test "cli: every short name is a published Sushi pack" {
    for (aliases) |a| try testing.expect(isBeamsterRepo(a.repo));
    for (aliases) |a| try testing.expect(std.mem.startsWith(u8, a.repo, "beamster/Qwen3.8-Flash-Next-Sushi-") or
        std.mem.startsWith(u8, a.repo, "beamster/MiMo-V2.6-Flash-Sushi-") or
        std.mem.startsWith(u8, a.repo, "beamster/GLM-5.3-Flash-Sushi-") or
        std.mem.startsWith(u8, a.repo, "beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-") or
        std.mem.startsWith(u8, a.repo, "beamster/Hy4-Flash-Sushi-STQ-"));
}

test "cli: modelDestPath layout" {
    const allocator = testing.allocator;
    const p = try modelDestPath(allocator, "/Users/x", "org/repo");
    defer allocator.free(p);
    try testing.expectEqualStrings("/Users/x/.sushi/models/org/repo", p);
}

test "cli: shouldDownload chat-default selection" {

    try test_note.needArchs(&.{"glm5"});
    try testing.expect(shouldDownload("config.json"));
    try testing.expect(shouldDownload("model.safetensors"));
    try testing.expect(shouldDownload("model-00001-of-00002.safetensors"));
    try testing.expect(shouldDownload("tokenizer.json"));
    try testing.expect(shouldDownload("chat_template.jinja"));
    try testing.expect(shouldDownload("mtp/weights.safetensors"));
    try testing.expect(shouldDownload("GLM-5.3-Flash-DFlash2/model.safetensors"));
    try testing.expect(shouldDownload("GLM-5.3-Flash-DFlash2/config.json"));
    try testing.expect(!shouldDownload("GLM-5.3-Flash-DFlash2/README.md"));
    try testing.expect(!shouldDownload("GLM-5.3-Flash-DFlash2/assets/demo.png"));
    try testing.expect(!shouldDownload("GLM-5.3-Flash-DFlash2-other/model.safetensors"));
    try testing.expect(!shouldDownload("dflash2/model.safetensors")); // the derived runtime cache is never downloaded
    try testing.expect(!shouldDownload(".gitattributes"));
    try testing.expect(!shouldDownload("README.md"));
    try testing.expect(!shouldDownload("assets/demo.png"));
    try testing.expect(!shouldDownload("banner.png"));
    try testing.expect(!shouldDownload("vae/weights.safetensors")); // media subdirs are app-bundle territory
    // A `.bin` the engine READS (qwen4_exp ngram_table) is needed; torch-format
    // shadow weights are a second copy of the same model. Same rule as the app's
    // `DownloadManager.selectNeededFiles` — keep them in sync.
    try testing.expect(shouldDownload("ngram_table.bin"));
    try testing.expect(!shouldDownload("pytorch_model-00001-of-00002.bin"));
    try testing.expect(!shouldDownload("consolidated.pth"));
    try testing.expect(!shouldDownload("flax_model.msgpack"));
}

test "cli: a pull cut short without a .partial file is not a present model" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(root);
    const pack = try std.fmt.allocPrint(testing.allocator, "{s}/pack", .{root});
    defer testing.allocator.free(pack);

    try tmp.dir.createDirPath(io, "pack");
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/model-00001.safetensors", .data = "x" });
    // Packs pulled before the marker existed are complete.
    try testing.expect(pack_state.of(io, pack).loadable());

    try setPullMarker(io, pack, "beamster/X");
    try testing.expect(!pack_state.of(io, pack).loadable());

    try setPullMarker(io, pack, null);
    try testing.expect(pack_state.of(io, pack).loadable());
    try setPullMarker(io, pack, null);
}

test "cli: parseTreeJson uses lfs size and skips directories" {
    const allocator = testing.allocator;
    const files = try parseTreeJson(allocator,
        \\[{"type":"directory","path":"mtp","size":0},
        \\ {"type":"file","path":"config.json","size":1234},
        \\ {"type":"file","path":"model.safetensors","size":135,"lfs":{"size":5300000000,"sha256":"x"}}]
    );
    defer freeRepoFiles(allocator, files);
    try testing.expectEqual(@as(usize, 2), files.len);
    try testing.expectEqualStrings("config.json", files[0].path);
    try testing.expectEqual(@as(u64, 1234), files[0].size);
    try testing.expectEqual(@as(u64, 5_300_000_000), files[1].size);
}

test "cli: buildReplChatBody and parseReplLine speak /v1/chat/completions SSE" {
    const allocator = testing.allocator;
    const history = [_]Turn{
        .{ .role = "user", .content = "hi \"there\"\n" },
        .{ .role = "assistant", .content = "hello" },
    };
    const body = try buildReplChatBody(allocator, &history, .model_default, null);
    defer allocator.free(body);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    defer parsed.deinit();
    const msgs = parsed.value.object.get("messages").?.array.items;
    try testing.expectEqual(@as(usize, 2), msgs.len);
    try testing.expectEqualStrings("hi \"there\"\n", msgs[0].object.get("content").?.string);
    try testing.expect(parsed.value.object.get("stream").?.bool);
    try testing.expect(parsed.value.object.get("stream_options").?.object.get("include_usage").?.bool);

    const d1 = parseReplLine(allocator, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hey\"},\"finish_reason\":null}]}").?;
    defer allocator.free(d1.content);
    try testing.expectEqualStrings("Hey", d1.content);
    try testing.expect(!d1.done);

    const d2 = parseReplLine(allocator, "data: {\"choices\":[],\"usage\":{\"completion_tokens\":50},\"timings\":{\"predicted_n\":50,\"predicted_ms\":2000.0}}").?;
    defer allocator.free(d2.content);
    try testing.expect(!d2.done);
    try testing.expectEqual(@as(u64, 50), d2.stats.eval_count);
    try testing.expectEqual(@as(u64, 2_000_000_000), d2.stats.eval_duration_ns);
    var stats_buf: [128]u8 = undefined;
    try testing.expectEqualStrings("[50 tokens, 25.0 tok/s]", formatReplStats(&stats_buf, d2.stats));

    const cold = parseReplLine(allocator, "data: {\"choices\":[],\"timings\":{\"prompt_n\":4204,\"cached_n\":0,\"prompt_ms\":4934.272,\"prompt_per_second\":852.3,\"predicted_n\":128,\"predicted_ms\":4309.764}}").?;
    defer allocator.free(cold.content);
    try testing.expectEqual(@as(u64, 4204), cold.stats.prompt_n);
    try testing.expectEqualStrings("[prefill 4204 tok, 852.3 tok/s | 128 tokens, 29.7 tok/s]", formatReplStats(&stats_buf, cold.stats));

    const warm = parseReplLine(allocator, "data: {\"choices\":[],\"timings\":{\"prompt_n\":4204,\"cached_n\":4192,\"prompt_ms\":40.0,\"prompt_per_second\":300.0,\"predicted_n\":128,\"predicted_ms\":4309.764}}").?;
    defer allocator.free(warm.content);
    try testing.expectEqualStrings("[prefill 12 tok (4192 cached), 300.0 tok/s | 128 tokens, 29.7 tok/s]", formatReplStats(&stats_buf, warm.stats));
    try testing.expectEqualStrings("", formatReplStats(&stats_buf, d1.stats));

    const d3 = parseReplLine(allocator, "data: [DONE]").?;
    defer allocator.free(d3.content);
    try testing.expect(d3.done);

    const d4 = parseReplLine(allocator, "data: {\"error\":{\"message\":\"boom\",\"type\":\"x\"}}").?;
    defer allocator.free(d4.content);
    defer if (d4.err) |e| allocator.free(e);
    try testing.expect(d4.done);
    try testing.expectEqualStrings("boom", d4.err.?);

    // SSE comments and keepalives carry no event.
    try testing.expect(parseReplLine(allocator, ": keepalive") == null);
}

test "cli: --think requires an effort word" {
    for ([_]?[]const u8{ null, "", "--port", "hello", "invalid" }) |word|
        try testing.expectError(error.Usage, parseThinkFlag(word));
    try testing.expectEqual(ThinkFlag{ .think = .{ .effort = .xhigh }, .consumed = true }, try parseThinkFlag("xhigh"));
    try testing.expectEqual(ThinkFlag{ .think = .{ .effort = .off }, .consumed = true }, try parseThinkFlag("off"));
    try testing.expectEqual(ThinkFlag{ .think = .{ .effort = .off }, .consumed = true }, try parseThinkFlag("none"));
}

test "cli: /think shows, sets an accepted word, and refuses the rest" {
    const qwen = effort_mod.effortArms("qwen4_exp") orelse return;
    const glm = effort_mod.effortArms("glm5_next") orelse return;
    const mimo = effort_mod.effortArms("mimo_v2") orelse return;
    const qwen_listed = [_]effort_mod.Effort{ .off, .low, .medium, .xhigh };
    try testing.expectEqual(@as(?ThinkCommand, null), parseThinkCommand("/thinking about it", qwen));
    var notice: [160]u8 = undefined;
    var nw: std.Io.Writer = .fixed(&notice);
    try testing.expect(try writeEffortReroute(&nw, "Qwen3.8-Flash-Next", .high, qwen));
    try testing.expectEqualStrings("[effort] Qwen3.8-Flash-Next has no `high` effort; served at `xhigh`\n", nw.buffered());
    nw = .fixed(&notice);
    try testing.expect(!try writeEffortReroute(&nw, "Qwen3.8-Flash-Next", .low, qwen));
    try testing.expect(!try writeEffortReroute(&nw, "MiMo", .high, mimo));
    try testing.expectEqual(@as(?ThinkCommand, .{ .set = .{ .effort = .high } }), parseThinkCommand("/think medium", glm));
    try testing.expectEqual(@as(?ThinkCommand, .{ .set = .{ .effort = .max } }), parseThinkCommand("/think xhigh", glm));
    nw = .fixed(&notice);
    try testing.expect(try writeEffortReroute(&nw, "GLM-5.3-Flash", .medium, glm));
    try testing.expectEqualStrings("[effort] GLM-5.3-Flash has no `medium` effort; served at `high`\n", nw.buffered());
    nw = .fixed(&notice);
    try testing.expect(try writeEffortReroute(&nw, "GLM-5.3-Flash", .xhigh, glm));
    try testing.expectEqualStrings("[effort] GLM-5.3-Flash has no `xhigh` effort; served at `max`\n", nw.buffered());
    try testing.expect(!try writeEffortReroute(&nw, "GLM-5.3-Flash", .off, glm));
    try testing.expectEqual(@as(?ThinkCommand, null), parseThinkCommand("hello", qwen));
    try testing.expectEqual(@as(?ThinkCommand, .show), parseThinkCommand("/think", qwen));
    try testing.expectEqual(@as(?ThinkCommand, .{ .set = .{ .effort = .medium } }), parseThinkCommand("/think medium", qwen));
    try testing.expectEqual(@as(?ThinkCommand, .{ .set = .{ .effort = .off } }), parseThinkCommand("/think  off ", qwen));
    try testing.expectEqual(@as(?ThinkCommand, .{ .set = .{ .effort = .xhigh } }), parseThinkCommand("/think high", qwen));
    try testing.expectEqual(@as(?ThinkCommand, .{ .set = .{ .effort = .xhigh } }), parseThinkCommand("/think max", qwen));
    try testing.expectEqualStrings("hgih", parseThinkCommand("/think hgih", qwen).?.refuse);
    // A server that lists no efforts leaves the whole vocabulary to it.
    try testing.expectEqual(@as(?ThinkCommand, .{ .set = .{ .effort = .max } }), parseThinkCommand("/think max", &.{}));

    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try writeEffortRefusal(&w, "high", "Qwen3.8-Flash-Next-EXL3-K4", &qwen_listed);
    try testing.expectEqualStrings("reasoning effort 'high' is not supported by Qwen3.8-Flash-Next-EXL3-K4; use one of: off, low, medium, xhigh", w.buffered());
    w = .fixed(&buf);
    try writeThinkSetting(&w, .{ .effort = .low }, &qwen_listed);
    try testing.expectEqualStrings("thinking: low (options: off, low, medium, xhigh)", w.buffered());
    w = .fixed(&buf);
    try writeThinkSetting(&w, .model_default, &qwen_listed);
    try testing.expectEqualStrings("thinking: model default (options: off, low, medium, xhigh)", w.buffered());
}

test "cli: the REPL chat body carries the thinking setting" {
    const allocator = testing.allocator;
    const history = [_]Turn{.{ .role = "user", .content = "hi" }};
    const Case = struct { think: Think, enable: ?bool, effort: ?[]const u8 };
    for ([_]Case{
        .{ .think = .model_default, .enable = null, .effort = null },
        .{ .think = .on, .enable = true, .effort = null },
        .{ .think = .{ .effort = .low }, .enable = null, .effort = "low" },
        .{ .think = .{ .effort = .off }, .enable = null, .effort = "off" },
    }) |c| {
        const body = try buildReplChatBody(allocator, &history, c.think, null);
        defer allocator.free(body);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        const root = parsed.value.object;
        if (c.enable) |e| try testing.expectEqual(e, root.get("enable_thinking").?.bool) else try testing.expect(root.get("enable_thinking") == null);
        if (c.effort) |e| try testing.expectEqualStrings(e, root.get("reasoning_effort").?.string) else try testing.expect(root.get("reasoning_effort") == null);
    }
}

test "cli: the REPL reads the model's efforts from /v1/models and streams reasoning deltas" {
    const allocator = testing.allocator;
    const info = try parseModelEfforts(allocator,
        \\{"object":"list","data":[{"id":"MiMo","capabilities":["chat","vision"],"reasoning_efforts":["off","low","max"]},{"id":"other"}]}
    );
    defer info.deinit(allocator);
    try testing.expectEqualStrings("MiMo", info.id);
    try testing.expectEqualSlices(effort_mod.Effort, &.{ .off, .low, .max }, info.efforts);
    try testing.expect(info.vision);
    const bare = try parseModelEfforts(allocator, "{\"data\":[{\"id\":\"old\",\"capabilities\":[\"chat\"]}]}");
    defer bare.deinit(allocator);
    try testing.expectEqual(@as(usize, 0), bare.efforts.len);
    try testing.expect(!bare.vision);

    const d = parseReplLine(allocator, "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"hmm\"}}]}").?;
    defer allocator.free(d.content);
    defer if (d.reasoning) |r| allocator.free(r);
    try testing.expectEqualStrings("hmm", d.reasoning.?);
    try testing.expectEqualStrings("", d.content);
}

test "cli: tools and editing are off by default; --tool, --edit, /tool, /edit and /image parse" {
    const defaults: ReplOptions = .{};
    try testing.expect(!defaults.tools);

    try testing.expectEqual(@as(?bool, true), parseToolSwitch("on"));
    try testing.expectEqual(@as(?bool, false), parseToolSwitch("off"));
    try testing.expectEqual(@as(?bool, null), parseToolSwitch("yes"));

    try testing.expectEqual(@as(?ToolCommand, .show), parseToolCommand("/tool"));
    try testing.expectEqual(@as(?ToolCommand, .{ .set = true }), parseToolCommand("/tool on"));
    try testing.expectEqual(@as(?ToolCommand, .{ .set = false }), parseToolCommand("/tool  off "));
    try testing.expectEqualStrings("maybe", parseToolCommand("/tool maybe").?.refuse);
    try testing.expectEqual(@as(?ToolCommand, null), parseToolCommand("/tools on"));
    try testing.expectEqual(@as(?ToolCommand, null), parseToolCommand("/toolbox"));
    try testing.expectEqual(@as(?ToolCommand, null), parseToolCommand("tool on"));

    try testing.expectEqual(@as(?ToolCommand, .show), parseEditCommand("/edit"));
    try testing.expectEqual(@as(?ToolCommand, .{ .set = true }), parseEditCommand("/edit on"));
    try testing.expectEqual(@as(?ToolCommand, .{ .set = false }), parseEditCommand("/edit  off "));
    try testing.expectEqualStrings("maybe", parseEditCommand("/edit maybe").?.refuse);
    try testing.expectEqual(@as(?ToolCommand, null), parseEditCommand("/editor on"));
    try testing.expectEqual(@as(?ToolCommand, null), parseEditCommand("edit on"));
    try testing.expect(!@as(ReplOptions, .{}).edit);
    // The pack the REPL offers grows the write pair only when both switches are on.
    try testing.expectEqual(@as(?[]const u8, null), @as(ReplOptions, .{}).toolsJson(false));
    try testing.expect(std.mem.indexOf(u8, @as(ReplOptions, .{ .tools = true }).toolsJson(false).?, "write_file") == null);
    try testing.expect(std.mem.indexOf(u8, @as(ReplOptions, .{ .tools = true, .edit = true }).toolsJson(false).?, "edit_file") != null);

    try testing.expectEqualStrings("shot.png", parseImageCommand("/image shot.png").?);
    try testing.expectEqualStrings("", parseImageCommand("/image").?);
    try testing.expectEqual(@as(?[]const u8, null), parseImageCommand("/images x"));
    try testing.expectEqual(@as(?[]const u8, null), parseImageCommand("look at shot.png"));
    const allocator = testing.allocator;
    for ([_][2][]const u8{
        .{ "'My Shot.png'", "My Shot.png" },
        .{ "\"My Shot.png\"", "My Shot.png" },
        .{ "My\\ Shot\\ 2.png", "My Shot 2.png" },
        .{ "plain.png", "plain.png" },
    }) |c| {
        const got = try unquotePath(allocator, c[0]);
        defer allocator.free(got);
        try testing.expectEqualStrings(c[1], got);
    }
}

test "cli: the ready banner shows the folder, the tools state, /cd and the browser chat page" {
    for ([_]bool{ false, true }) |vision| {
        var buf: [512]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        try writeReadyBanner(&w, vision, 18800, "~/project · tools off");
        const text = w.buffered();
        try testing.expect(std.mem.indexOf(u8, text, "chat in your browser: http://127.0.0.1:18800/chat\n") != null);
        try testing.expect(std.mem.indexOf(u8, text, "/tool on") != null);
        try testing.expect(std.mem.indexOf(u8, text, "~/project · tools off") != null);
        try testing.expect(std.mem.indexOf(u8, text, "/cd <folder>") != null);
        try testing.expectEqual(vision, std.mem.indexOf(u8, text, "/image") != null);
    }
}

test "cli: the REPL names a newer release and /update, or brew for a Homebrew install, and says nothing without one" {
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try writeUpdateNotice(&w, null, false);
    try testing.expectEqualStrings("", w.buffered());
    try writeUpdateNotice(&w, "1.1.0", false);
    try testing.expectEqualStrings(">>> sushi 1.1.0 is available: /update installs it and restarts this chat on the same model\n", w.buffered());
    w = .fixed(&buf);
    try writeUpdateNotice(&w, "1.1.0", true);
    try testing.expectEqualStrings(">>> sushi 1.1.0 is available: run brew upgrade sushi\n", w.buffered());
}

test "cli: the prompt status shows the tools' folder (~ for home, the tail when long) and the tools state" {
    const Case = struct { root: []const u8, tools: bool, want: []const u8 };
    for ([_]Case{
        .{ .root = "/Users/me", .tools = false, .want = "~ · tools off" },
        .{ .root = "/Users/me/project", .tools = true, .want = "~/project · tools on" },
        .{ .root = "/Users/meg/project", .tools = false, .want = "/Users/meg/project · tools off" },
        .{ .root = "/opt/data", .tools = true, .want = "/opt/data · tools on" },
        .{ .root = "/", .tools = false, .want = "/ · tools off" },
        .{ .root = "/Users/me/work/clients/acme/backend/services/billing", .tools = true, .want = "…/acme/backend/services/billing · tools on" },
        .{ .root = "/Volumes/x/a-single-folder-name-longer-than-the-limit-allows", .tools = false, .want = "…/a-single-folder-name-longer-than-the-limit-allows · tools off" },
    }) |c| {
        var buf: [256]u8 = undefined;
        try testing.expectEqualStrings(c.want, formatPromptStatus(&buf, c.root, "/Users/me", c.tools));
    }
    var buf: [256]u8 = undefined;
    try testing.expectEqualStrings("/Users/me/p · tools off", formatPromptStatus(&buf, "/Users/me/p", "", false));

    var out: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&out);
    try writePrompt(&w, "~/project · tools on");
    try testing.expectEqualStrings("\x1b[2m~/project · tools on\x1b[0m >>> ", w.buffered());
}

test "cli: /cd parses its folder argument" {
    try testing.expectEqualStrings("", parseCdCommand("/cd").?);
    try testing.expectEqualStrings("src", parseCdCommand("/cd  src ").?);
    try testing.expectEqualStrings("~/My Folder", parseCdCommand("/cd ~/My Folder").?);
    try testing.expectEqual(@as(?[]const u8, null), parseCdCommand("/cdx"));
    try testing.expectEqual(@as(?[]const u8, null), parseCdCommand("cd src"));
}

test "cli: /cd moves the file tools' folder, and a refused /cd keeps it" {
    const allocator = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj/my sub");
    var tools: repl_tools.Context = .{ .allocator = allocator, .io = io, .root = try tmp.dir.realPathFileAlloc(io, "proj", allocator), .vision = false };
    defer allocator.free(tools.root);

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try changeToolFolder(allocator, io, &w, &tools, "'my sub'");
    try testing.expect(std.mem.endsWith(u8, tools.root, "/proj/my sub"));
    try changeToolFolder(allocator, io, &w, &tools, "missing");
    try testing.expect(std.mem.endsWith(u8, tools.root, "/proj/my sub"));
    try changeToolFolder(allocator, io, &w, &tools, "..");
    try testing.expect(std.mem.endsWith(u8, tools.root, "/proj"));
    try changeToolFolder(allocator, io, &w, &tools, "");
    try testing.expect(std.mem.endsWith(u8, tools.root, "/proj"));

    const text = w.buffered();
    try testing.expect(std.mem.indexOf(u8, text, "cannot /cd to missing: no such folder\n") != null);
    try testing.expectEqual(@as(usize, 3), std.mem.count(u8, text, "file tools read under "));
}

test "cli: a relative /image follows /cd and stays in the folder; an absolute one may leave it" {
    const allocator = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "proj/shots");
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/shots/pic.png", .data = "\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR" });
    try tmp.dir.writeFile(io, .{ .sub_path = "desk.png", .data = "\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR" });
    const base = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(base);
    const desk_abs = try std.fmt.allocPrint(allocator, "{s}/desk.png", .{base});
    defer allocator.free(desk_abs);
    var tools: repl_tools.Context = .{ .allocator = allocator, .io = io, .root = try tmp.dir.realPathFileAlloc(io, "proj", allocator), .vision = true };
    defer allocator.free(tools.root);
    var pending = std.ArrayList([]const u8).empty;
    defer {
        for (pending.items) |i| allocator.free(i);
        pending.deinit(allocator);
    }

    var buf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try attachImage(allocator, &w, tools, "pic.png", &pending);
    try testing.expectEqual(@as(usize, 0), pending.items.len);
    try changeToolFolder(allocator, io, &w, &tools, "shots");
    try attachImage(allocator, &w, tools, "pic.png", &pending);
    try testing.expectEqual(@as(usize, 1), pending.items.len);
    try attachImage(allocator, &w, tools, "../../proj/shots/pic.png", &pending);
    try testing.expectEqual(@as(usize, 1), pending.items.len);
    try attachImage(allocator, &w, tools, desk_abs, &pending);
    try testing.expectEqual(@as(usize, 2), pending.items.len);

    const text = w.buffered();
    try testing.expect(std.mem.indexOf(u8, text, "cannot attach pic.png: no such file") != null);
    try testing.expect(std.mem.indexOf(u8, text, "attached pic.png; it goes with your next message\n") != null);
    try testing.expect(std.mem.indexOf(u8, text, "cannot attach ../../proj/shots/pic.png: ") != null);
}

test "cli: the chat body carries tools only while they are on, plus tool turns and image parts" {
    const allocator = testing.allocator;
    const images = [_][]const u8{"data:image/png;base64,AAAA"};
    const history = [_]Turn{
        .{ .role = "user", .content = "what is this?", .images = &images },
        .{ .role = "assistant", .content = "", .tool_calls_json = "[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"web_search\",\"arguments\":\"{\\\"query\\\":\\\"x\\\"}\"}}]" },
        .{ .role = "tool", .content = "1. result", .tool_call_id = "call_1" },
    };
    const tools = repl_tools.definitionsJson(false, false);
    for ([_]?[]const u8{ tools, null }) |offered| {
        const body = try buildReplChatBody(allocator, &history, .model_default, offered);
        defer allocator.free(body);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        const root = parsed.value.object;
        if (offered != null) {
            try testing.expectEqual(@as(usize, 5), root.get("tools").?.array.items.len);
        } else {
            try testing.expect(root.get("tools") == null);
        }
        const msgs = root.get("messages").?.array.items;
        const parts = msgs[0].object.get("content").?.array.items;
        try testing.expectEqualStrings("what is this?", parts[0].object.get("text").?.string);
        try testing.expectEqualStrings("data:image/png;base64,AAAA", parts[1].object.get("image_url").?.object.get("url").?.string);
        const call = msgs[1].object.get("tool_calls").?.array.items[0].object;
        try testing.expectEqualStrings("web_search", call.get("function").?.object.get("name").?.string);
        try testing.expectEqualStrings("tool", msgs[2].object.get("role").?.string);
        try testing.expectEqualStrings("call_1", msgs[2].object.get("tool_call_id").?.string);
        try testing.expectEqualStrings("1. result", msgs[2].object.get("content").?.string);
    }
    // A REPL started with tools off sends none.
    const plain = try buildReplChatBody(allocator, history[2..], .model_default, (ReplOptions{}).toolsJson(true));
    defer allocator.free(plain);
    try testing.expect(std.mem.indexOf(u8, plain, "\"tools\"") == null);
}

test "cli: parseReplLine reads streamed tool calls" {
    const allocator = testing.allocator;
    const d = parseReplLine(allocator,
        \\data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_7_0","type":"function","function":{"name":"fetch_url","arguments":"{\"url\":\"https://ziglang.org\"}"}}]}}]}
    ).?;
    defer d.deinit(allocator);
    try testing.expectEqual(@as(usize, 1), d.tool_calls.len);
    try testing.expectEqualStrings("call_7_0", d.tool_calls[0].id);
    try testing.expectEqualStrings("fetch_url", d.tool_calls[0].name);
    try testing.expectEqualStrings("{\"url\":\"https://ziglang.org\"}", d.tool_calls[0].arguments);
}

/// Scripted server + tool runner for the tool loop.
const StubServer = struct {
    allocator: std.mem.Allocator,
    /// Tool calls returned while tools are offered, per round; then a final answer.
    rounds_with_calls: usize,
    call_name: []const u8 = "web_search",
    tool_image: bool = false,
    requests: usize = 0,
    requests_with_tools: usize = 0,
    ran: std.ArrayList(u8) = .empty,
    last_body: ?[]u8 = null,

    fn complete(ptr: *anyopaque, body: []const u8) anyerror!Reply {
        const s: *StubServer = @ptrCast(@alignCast(ptr));
        s.requests += 1;
        if (s.last_body) |b| s.allocator.free(b);
        s.last_body = try s.allocator.dupe(u8, body);
        const offered = std.mem.indexOf(u8, body, "\"tools\":[") != null;
        if (offered) s.requests_with_tools += 1;
        if (offered and s.requests <= s.rounds_with_calls) {
            const calls = try s.allocator.alloc(ToolCall, 1);
            calls[0] = .{
                .id = try std.fmt.allocPrint(s.allocator, "call_{d}", .{s.requests}),
                .name = try s.allocator.dupe(u8, s.call_name),
                .arguments = try s.allocator.dupe(u8, "{\"query\":\"q\"}"),
            };
            return .{ .content = try s.allocator.dupe(u8, ""), .tool_calls = calls };
        }
        return .{ .content = try s.allocator.dupe(u8, "final answer"), .tool_calls = &.{} };
    }

    fn runTool(ptr: *anyopaque, name: []const u8, args: []const u8) anyerror!repl_tools.Output {
        const s: *StubServer = @ptrCast(@alignCast(ptr));
        _ = args;
        try s.ran.appendSlice(s.allocator, name);
        try s.ran.append(s.allocator, ' ');
        return .{
            .text = try s.allocator.dupe(u8, "result text"),
            .image = if (s.tool_image) try s.allocator.dupe(u8, "data:image/png;base64,BBBB") else null,
        };
    }

    fn driver(s: *StubServer) TurnDriver {
        return .{ .ptr = s, .complete = complete, .runTool = runTool };
    }

    fn deinit(s: *StubServer) void {
        s.ran.deinit(s.allocator);
        if (s.last_body) |b| s.allocator.free(b);
    }
};

fn freeHistory(allocator: std.mem.Allocator, history: *std.ArrayList(Turn)) void {
    for (history.items) |t| t.deinit(allocator);
    history.deinit(allocator);
}

fn roles(allocator: std.mem.Allocator, history: []const Turn) ![]u8 {
    var out = std.ArrayList(u8).empty;
    for (history) |t| {
        try out.appendSlice(allocator, t.role);
        try out.append(allocator, ' ');
    }
    return out.toOwnedSlice(allocator);
}

test "cli: the tool loop runs calls client-side until the model answers" {
    const allocator = testing.allocator;
    var stub: StubServer = .{ .allocator = allocator, .rounds_with_calls = 2 };
    defer stub.deinit();
    var history = std.ArrayList(Turn).empty;
    defer freeHistory(allocator, &history);
    try history.append(allocator, .{ .role = "user", .content = try allocator.dupe(u8, "latest zig?") });
    try runToolTurn(allocator, &history, .model_default, repl_tools.definitionsJson(false, false), stub.driver());

    try testing.expectEqual(@as(usize, 3), stub.requests);
    try testing.expectEqual(@as(usize, 3), stub.requests_with_tools);
    try testing.expectEqualStrings("web_search web_search ", stub.ran.items);
    const r = try roles(allocator, history.items);
    defer allocator.free(r);
    try testing.expectEqualStrings("user assistant tool assistant tool assistant ", r);
    try testing.expectEqualStrings("call_1", history.items[2].tool_call_id.?);
    try testing.expectEqualStrings("result text", history.items[2].content);
    try testing.expectEqualStrings("final answer", history.items[5].content);
    try testing.expect(history.items[5].tool_calls_json == null);
}

test "cli: the tool loop stops offering tools after 8 rounds and asks for an answer" {
    const allocator = testing.allocator;
    var stub: StubServer = .{ .allocator = allocator, .rounds_with_calls = 100 };
    defer stub.deinit();
    var history = std.ArrayList(Turn).empty;
    defer freeHistory(allocator, &history);
    try history.append(allocator, .{ .role = "user", .content = try allocator.dupe(u8, "dig forever") });
    try runToolTurn(allocator, &history, .model_default, repl_tools.definitionsJson(false, false), stub.driver());

    try testing.expectEqual(@as(usize, max_tool_rounds + 1), stub.requests);
    try testing.expectEqual(@as(usize, max_tool_rounds), stub.requests_with_tools);
    try testing.expect(std.mem.indexOf(u8, stub.last_body.?, "\"tools\"") == null);
    try testing.expect(std.mem.indexOf(u8, stub.last_body.?, "\"tool_choice\":\"none\"") != null);
    try testing.expectEqualStrings("final answer", history.items[history.items.len - 1].content);
    try testing.expectEqualStrings("user", history.items[history.items.len - 2].role);
    try testing.expectEqualStrings(tool_cap_nudge, history.items[history.items.len - 2].content);
}

test "cli: a tool image reaches the next request as a user image part; tools off sends none" {
    const allocator = testing.allocator;
    var stub: StubServer = .{ .allocator = allocator, .rounds_with_calls = 1, .call_name = "view_image", .tool_image = true };
    defer stub.deinit();
    var history = std.ArrayList(Turn).empty;
    defer freeHistory(allocator, &history);
    try history.append(allocator, .{ .role = "user", .content = try allocator.dupe(u8, "look at cat.png") });
    try runToolTurn(allocator, &history, .model_default, repl_tools.definitionsJson(true, false), stub.driver());
    const r = try roles(allocator, history.items);
    defer allocator.free(r);
    try testing.expectEqualStrings("user assistant tool user assistant ", r);
    try testing.expectEqualStrings("data:image/png;base64,BBBB", history.items[3].images[0]);
    try testing.expect(std.mem.indexOf(u8, stub.last_body.?, "data:image/png;base64,BBBB") != null);

    var off: StubServer = .{ .allocator = allocator, .rounds_with_calls = 5 };
    defer off.deinit();
    var h2 = std.ArrayList(Turn).empty;
    defer freeHistory(allocator, &h2);
    try h2.append(allocator, .{ .role = "user", .content = try allocator.dupe(u8, "hi") });
    try runToolTurn(allocator, &h2, .model_default, null, off.driver());
    try testing.expectEqual(@as(usize, 1), off.requests);
    try testing.expectEqual(@as(usize, 0), off.requests_with_tools);
    try testing.expectEqualStrings("", off.ran.items);
}

test "cli: formatSize" {
    var buf: [32]u8 = undefined;
    try testing.expectEqualStrings("5.2 GB", formatSize(&buf, 5_600_000_000));
    try testing.expectEqualStrings("35 MB", formatSize(&buf, 36_700_160));
    try testing.expectEqualStrings("2 KB", formatSize(&buf, 2048));
}

test "cli: formatMemorySummary reports real, free and total on one line" {
    var buf: [160]u8 = undefined;
    const gb: u64 = 1024 * 1024 * 1024;
    // Post-load line: process footprint ("real"), headroom for a new large
    // allocation ("free"), physical RAM ("total"), each through formatSize.
    const line = try formatMemorySummary(&buf, 20 * gb + gb / 2, 6 * gb + gb / 2, 32 * gb);
    try testing.expectEqualStrings("[mem] real 20.5 GB, free 6.5 GB, total 32.0 GB", line);
    // Sub-GB figures ride formatSize's MB arm instead of reading "0.0 GB".
    const small = try formatMemorySummary(&buf, 512 * 1024 * 1024, gb, 2 * gb);
    try testing.expectEqualStrings("[mem] real 512 MB, free 1.0 GB, total 2.0 GB", small);
}

test "cli: dirBytesOneLevel counts weight subdirs (FLUX bundle showed 6 KB)" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    // Media-bundle shape: small top-level config + the actual weights one
    // level down in transformer/ and vae/ (the pack_state layout).
    try tmp.dir.createDirPath(io, "m/transformer");
    try tmp.dir.createDirPath(io, "m/vae");
    try tmp.dir.writeFile(io, .{ .sub_path = "m/config.json", .data = "{}" }); // 2 bytes
    try tmp.dir.writeFile(io, .{ .sub_path = "m/transformer/w.safetensors", .data = "0123456789" }); // 10
    try tmp.dir.writeFile(io, .{ .sub_path = "m/vae/w.safetensors", .data = "0123" }); // 4

    var m = try tmp.dir.openDir(io, "m", .{ .iterate = true });
    defer m.close(io);
    try testing.expectEqual(@as(u64, 16), dirBytesOneLevel(io, &m));
}

test "cli: a serving boot with no model named falls back to the shared models root" {
    // `sushi serve` and `sushi run <m>` already default the discovery
    // root; the `--serve` FLAG form did not, so a bare `sushi --serve`
    // booted a server that had discovered nothing and could only answer 503 —
    // never what anyone meant by "serve".
    try testing.expect(shouldDefaultModelsRoot(.{ .subcommand = true, .serve_mode = true, .has_explicit_model = false }));
    try testing.expect(shouldDefaultModelsRoot(.{ .subcommand = false, .serve_mode = true, .has_explicit_model = false }));

    // `--model <path> --serve` asked for ONE model. Quietly registering the
    // other 28 on disk is a different server than the one requested.
    try testing.expect(!shouldDefaultModelsRoot(.{ .subcommand = false, .serve_mode = true, .has_explicit_model = true }));
    // `sushi run <model>` names a model AND wants the picker populated —
    // the subcommand's existing behavior, which this must not change.
    try testing.expect(shouldDefaultModelsRoot(.{ .subcommand = true, .serve_mode = true, .has_explicit_model = true }));

    // Not serving at all (one-shot `--prompt`) never scans a root.
    try testing.expect(!shouldDefaultModelsRoot(.{ .subcommand = false, .serve_mode = false, .has_explicit_model = true }));
    try testing.expect(!shouldDefaultModelsRoot(.{ .subcommand = false, .serve_mode = false, .has_explicit_model = false }));
}

test "cli: an unparsed argument is classified, never silently ignored" {
    // `--flag=value`: main.zig's flag loop matches names EXACTLY and takes the
    // value as the NEXT argument, so the '='-joined form is not a near-miss,
    // it is a shape we have never accepted. It used to fall out of the loop in
    // silence — `--model=<path>` booted a healthy-looking headless server that
    // then auto-picked a different model and crashed on it.
    try testing.expectEqual(ArgReject.equals_form, classifyUnparsedArg("--model=/tmp/m", false));
    try testing.expectEqual(ArgReject.equals_form, classifyUnparsedArg("--port=1234", false));
    // Even in last position the '=' hint is the useful one.
    try testing.expectEqual(ArgReject.equals_form, classifyUnparsedArg("--model=/tmp/m", true));

    // A flag in the LAST position fell out because its value is missing —
    // the loop's `flag_value.follows` guard is the only way to reach here.
    try testing.expectEqual(ArgReject.missing_value, classifyUnparsedArg("--model", true));
    try testing.expectEqual(ArgReject.missing_value, classifyUnparsedArg("-h", true));

    // Anything else is simply not a flag we know.
    try testing.expectEqual(ArgReject.unknown, classifyUnparsedArg("--frobnicate", false));
    try testing.expectEqual(ArgReject.unknown, classifyUnparsedArg("stray", false));
    // An '=' outside a flag is not the equals form.
    try testing.expectEqual(ArgReject.unknown, classifyUnparsedArg("a=b", false));
    try testing.expectEqual(ArgReject.unknown, classifyUnparsedArg("a=b", true));

    // Every reason carries actionable advice, and the equals-form one names
    // the shape that actually works.
    for ([_]ArgReject{ .equals_form, .missing_value, .unknown }) |r| {
        try testing.expect(r.hint().len > 0);
    }
    try testing.expect(std.mem.indexOf(u8, ArgReject.equals_form.hint(), "separate argument") != null);
}

test "cli: list tree walk descends into symlinked model dirs" {
    // Moving a big checkpoint to an external drive and symlinking it back is
    // a supported layout (the H3 mirrors live that way): model_discovery's
    // walk accepts .sym_link entries, but `list` had its own private walk
    // that silently skipped them — both MiniMax mirrors vanished from `list`
    // while the server kept serving them. Both loops route through ONE
    // predicate now.
    try testing.expect(treeEntryDescends(.directory));
    try testing.expect(treeEntryDescends(.sym_link));
    try testing.expect(!treeEntryDescends(.file));
}

pub fn isPromptFlag(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--prompt") or std.mem.eql(u8, arg, "-p");
}

pub fn buildPromptBody(allocator: std.mem.Allocator, prompt: []const u8, think: Think, sampling: PromptSampling) ![]u8 {
    return buildChatBody(allocator, &.{.{ .role = "user", .content = prompt }}, think, null, sampling);
}

test "cli: one-shot prompt aliases" {
    try testing.expect(isPromptFlag("--prompt"));
    try testing.expect(isPromptFlag("-p"));
    try testing.expect(!isPromptFlag("--prompt=hi"));
}

test "cli: one-shot request preserves prompt and sampling with every thinking arm" {
    const a = testing.allocator;
    const prompt = "\n  literal \\\" text\t\x00🦀\n";
    const arms = [_]Think{ .model_default, .on, .{ .effort = .off }, .{ .effort = .low }, .{ .effort = .medium }, .{ .effort = .xhigh } };
    for (arms) |think| {
        const body = try buildPromptBody(a, prompt, think, .{ .max_tokens = 37, .temperature = 0.25, .top_p = 0.75, .top_k = 12 });
        defer a.free(body);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const root = parsed.value.object;
        try testing.expectEqualStrings(prompt, root.get("messages").?.array.items[0].object.get("content").?.string);
        try testing.expect(root.get("max_tokens") != null);
        try testing.expectEqual(@as(i64, 37), root.get("max_tokens").?.integer);
        try testing.expectEqual(@as(f64, 0.25), root.get("temperature").?.float);
        try testing.expect(root.get("stream").?.bool);
        try testing.expectEqual(@as(f64, 0.75), root.get("top_p").?.float);
        try testing.expectEqual(@as(i64, 12), root.get("top_k").?.integer);
        switch (think) {
            .model_default => {
                try testing.expect(root.get("enable_thinking") == null);
                try testing.expect(root.get("reasoning_effort") == null);
            },
            .on => try testing.expect(root.get("enable_thinking").?.bool),
            .effort => |e| try testing.expectEqualStrings(@tagName(e), root.get("reasoning_effort").?.string),
        }
    }
}

/// The one-shot client uses the same request and decode policy as the HTTP API.
/// Buffering changes delivery only; both modes consume the same SSE bytes.
pub fn runPrompt(allocator: std.mem.Allocator, io: std.Io, port: u16, body: []const u8, stream: bool, api_key: ?[]const u8) !void {
    const url = try std.fmt.allocPrint(allocator, "http://127.0.0.1:{d}/v1/chat/completions", .{port});
    defer allocator.free(url);
    const auth = if (api_key) |key| try std.fmt.allocPrint(allocator, "Bearer {s}", .{key}) else null;
    defer if (auth) |v| allocator.free(v);
    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();
    var req = try client.request(.POST, try std.Uri.parse(url), .{
        .keep_alive = false,
        .redirect_behavior = .unhandled,
        .headers = .{
            .content_type = .{ .override = "application/json" },
            .accept_encoding = .{ .override = "identity" },
            .authorization = if (auth) |v| .{ .override = v } else .omit,
        },
    });
    defer req.deinit();
    req.transfer_encoding = .{ .content_length = body.len };
    var request_body = try req.sendBodyUnflushed(&.{});
    try request_body.writer.writeAll(body);
    try request_body.end();
    try req.connection.?.flush();
    var head_buffer: [8192]u8 = undefined;
    var response = try req.receiveHead(&head_buffer);
    var out_buf: [16 * 1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &out_buf);
    if (response.head.status == .ok) try writeResponseEffortNotice(&stdout.interface, response.head);
    var read_buffer: [64 * 1024]u8 = undefined;
    const r = response.reader(&read_buffer);
    if (response.head.status != .ok) {
        const detail = try r.allocRemaining(allocator, .limited(64 * 1024));
        defer allocator.free(detail);
        log.err("prompt HTTP {d}: {s}\n", .{ @backingInt(response.head.status), detail });
        return error.PromptHttpStatus;
    }

    var buffered: std.Io.Writer.Allocating = .init(allocator);
    defer buffered.deinit();
    const target = if (stream) &stdout.interface else &buffered.writer;
    defer stdout.interface.flush() catch {};
    try readPromptStream(allocator, r, target);
    if (!stream) try stdout.interface.writeAll(buffered.written());
}

fn readPromptStream(allocator: std.mem.Allocator, r: *std.Io.Reader, w: *std.Io.Writer) !void {
    var in_thought = false;
    var line_buf: std.Io.Writer.Allocating = .init(allocator);
    defer line_buf.deinit();
    while (try readSseLine(r, &line_buf, max_sse_line_bytes)) |line| {
        const delta = parseReplLine(allocator, line) orelse continue;
        defer delta.deinit(allocator);
        if (delta.err) |e| {
            if (!@import("builtin").is_test) log.err("prompt: {s}\n", .{e});
            return error.PromptGenerationFailed;
        }
        if (delta.reasoning) |thought| {
            if (!in_thought) try w.writeAll("<think>\n");
            in_thought = true;
            try w.writeAll(thought);
        }
        if (delta.content.len > 0) {
            if (in_thought) try w.writeAll("\n</think>\n\n");
            in_thought = false;
            try w.writeAll(delta.content);
        }
        try w.flush();
        if (delta.done) return;
    }
    return error.PromptStreamIncomplete;
}

test "cli: one-shot stream preserves reasoning and content without terminal markup" {
    var r: std.Io.Reader = .fixed(
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hmm\"}}]}\n\n" ++
            "data: {\"choices\":[{\"delta\":{\"content\":\"  answer\\n\"}}]}\n\n" ++
            "data: [DONE]\n\n",
    );
    var w: std.Io.Writer.Allocating = .init(testing.allocator);
    defer w.deinit();
    try readPromptStream(testing.allocator, &r, &w.writer);
    try testing.expectEqualStrings("<think>\nhmm\n</think>\n\n  answer\n", w.written());
}

test "cli: one-shot incomplete stream is a failure" {
    var r: std.Io.Reader = .fixed("data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n");
    var w: std.Io.Writer.Allocating = .init(testing.allocator);
    defer w.deinit();
    try testing.expectError(error.PromptStreamIncomplete, readPromptStream(testing.allocator, &r, &w.writer));
}

test "cli: one-shot generation error is a failure even with a done marker" {
    var r: std.Io.Reader = .fixed("data: {\"error\":{\"message\":\"decode failed\"}}\n\ndata: [DONE]\n\n");
    var w: std.Io.Writer.Allocating = .init(testing.allocator);
    defer w.deinit();
    try testing.expectError(error.PromptGenerationFailed, readPromptStream(testing.allocator, &r, &w.writer));
}

test "cli: one-shot and REPL omission keep the model default" {
    const a = testing.allocator;
    const prompt = try buildPromptBody(a, "hello", .model_default, .{});
    defer a.free(prompt);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, prompt, .{});
    defer parsed.deinit();
    const effort = parsed.value.object.get("reasoning_effort");
    try testing.expect(effort == null);
    const repl = try buildReplChatBody(a, &.{.{ .role = "user", .content = "hello" }}, .model_default, null);
    defer a.free(repl);
    const parsed_repl = try std.json.parseFromSlice(std.json.Value, a, repl, .{});
    defer parsed_repl.deinit();
    try testing.expect(parsed_repl.value.object.get("reasoning_effort") == null);
    try testing.expect(parsed_repl.value.object.get("enable_thinking") == null);
}


test "thinking policy CLI: MiMo takes every thinking level as on, Qwen and GLM only their own words" {
    const mimo = effort_mod.effortArms("mimo_v2") orelse return;
    const glm = effort_mod.effortArms("glm5_next") orelse return;
    const qwen = effort_mod.effortArms("qwen4_exp") orelse return;
    try testing.expectEqual(ThinkFlag{ .think = .{ .effort = .on }, .consumed = true }, try parseThinkFlag("on"));
    try testing.expectEqual(ThinkFlag{ .think = .{ .effort = .minimal }, .consumed = true }, try parseThinkFlag("minimal"));
    for ([_][]const u8{ "/think on", "/think minimal", "/think low", "/think medium", "/think high", "/think xhigh", "/think max" }) |line| {
        try testing.expectEqual(@as(?ThinkCommand, .{ .set = .{ .effort = .on } }), parseThinkCommand(line, mimo));
    }
    try testing.expectEqual(@as(?ThinkCommand, .{ .set = .{ .effort = .off } }), parseThinkCommand("/think none", mimo));
    try testing.expectEqual(@as(?effort_mod.Effort, .on), acceptedEffort(.high, mimo));
    try testing.expect(parseThinkCommand("/think off", glm).? == .refuse);
    try testing.expect(parseThinkCommand("/think minimal", glm).? == .refuse);
    try testing.expectEqual(@as(?ThinkCommand, .{ .set = .{ .effort = .xhigh } }), parseThinkCommand("/think high", qwen));
    try testing.expectEqual(@as(?ThinkCommand, .{ .set = .{ .effort = .xhigh } }), parseThinkCommand("/think max", qwen));
    try testing.expect(parseThinkCommand("/think minimal", qwen).? == .refuse);
    try testing.expectEqual(@as(?effort_mod.Effort, null), acceptedEffort(.on, qwen));
}

test "list: a downloaded pack with a newer published revision gets an update line under its row" {
    var rows: [aliases.len]CatalogRow = undefined;
    for (aliases, 0..) |a, i| rows[i] = .{ .alias = a, .size = 1 << 30, .downloaded = true };
    rows[aliases.len - 1].update = .{ .local = "1.0", .latest = "2.0", .command = "sushi pull example-pack" };
    var buf: [4096]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try writeCatalog(&w, 96, &rows);
    const out = w.buffered();
    try testing.expect(std.mem.endsWith(u8, out, "  update available: 2.0 (you have 1.0) — sushi pull example-pack\n"));
    try testing.expectEqual(std.mem.indexOf(u8, out, "update available"), std.mem.lastIndexOf(u8, out, "update available"));
}

test "hf token: env var, then HF_TOKEN_PATH, then HF_HOME/token, then the default file, then none" {
    const a = testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    try tmp.dir.createDirPath(io, "home/.cache/huggingface");
    try tmp.dir.createDirPath(io, "hfhome");
    try tmp.dir.writeFile(io, .{ .sub_path = "home/.cache/huggingface/token", .data = "default-tok\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hfhome/token", .data = "  home-tok \r\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "explicit", .data = "path-tok" });
    const home = try std.fmt.allocPrint(a, "{s}/home", .{root});
    defer a.free(home);
    const hf_home = try std.fmt.allocPrint(a, "{s}/hfhome", .{root});
    defer a.free(hf_home);
    const explicit = try std.fmt.allocPrint(a, "{s}/explicit", .{root});
    defer a.free(explicit);

    const Case = struct { env: HfEnv, want: ?[]const u8 };
    const cases = [_]Case{
        .{ .env = .{ .token = " env-tok\n", .token_path = explicit, .hf_home = hf_home, .home = home }, .want = "env-tok" },
        .{ .env = .{ .token = "", .token_path = explicit, .hf_home = hf_home, .home = home }, .want = "path-tok" },
        .{ .env = .{ .token_path = explicit, .hf_home = hf_home, .home = home }, .want = "path-tok" },
        .{ .env = .{ .hf_home = hf_home, .home = home }, .want = "home-tok" },
        .{ .env = .{ .home = home }, .want = "default-tok" },
    };
    for (cases) |c| {
        const got = try resolveHfToken(a, io, c.env);
        defer if (got) |g| a.free(g);
        try testing.expectEqualStrings(c.want.?, got.?);
    }
    // The first path set is the only one read: a missing file there is no token, not a fall-through.
    const missing = try std.fmt.allocPrint(a, "{s}/nope", .{root});
    defer a.free(missing);
    try testing.expect(try resolveHfToken(a, io, .{ .token_path = missing, .hf_home = hf_home, .home = home }) == null);
    try testing.expect(try resolveHfToken(a, io, .{ .home = root }) == null);
}

test "hf token: an empty or blank token file is no token" {
    const a = testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    try tmp.dir.writeFile(io, .{ .sub_path = "empty", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "blank", .data = " \n\t\n" });
    for ([_][]const u8{ "empty", "blank" }) |name| {
        const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ root, name });
        defer a.free(path);
        try testing.expect(try resolveHfToken(a, io, .{ .token_path = path, .home = root }) == null);
    }
}

test "hf auth: a token becomes a private header file for curl, never an argument, and goes away with it" {
    const a = testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    try tmp.dir.writeFile(io, .{ .sub_path = "token", .data = "secret-tok\n" });
    const token_path = try std.fmt.allocPrint(a, "{s}/token", .{root});
    defer a.free(token_path);

    var auth = try HfAuth.init(a, io, .{ .token_path = token_path, .home = root }, root);
    var argv = std.ArrayList([]const u8).empty;
    defer argv.deinit(a);
    try auth.appendArgs(&argv, a);
    try testing.expectEqual(@as(usize, 2), argv.items.len);
    try testing.expectEqualStrings("-H", argv.items[0]);
    try testing.expect(argv.items[1][0] == '@');
    try testing.expect(std.mem.indexOf(u8, argv.items[1], "secret-tok") == null);
    const header_path = argv.items[1][1..];
    const body = try std.Io.Dir.cwd().readFileAlloc(io, header_path, a, .limited(4096));
    defer a.free(body);
    try testing.expectEqualStrings("Authorization: Bearer secret-tok\n", body);
    const st = try std.Io.Dir.cwd().statFile(io, header_path, .{});
    try testing.expectEqual(@as(u32, 0o600), @as(u32, @intCast(st.permissions.toMode() & 0o777)));
    auth.deinit(a, io);
    try testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, header_path, .{}));

    var anon = try HfAuth.init(a, io, .{ .home = root }, root);
    defer anon.deinit(a, io);
    var none = std.ArrayList([]const u8).empty;
    defer none.deinit(a);
    try anon.appendArgs(&none, a);
    try testing.expectEqual(@as(usize, 0), none.items.len);
}

test "resolveRelativeDir: a relative directory becomes its absolute real path, anything else is left alone" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "pack", .default_dir);

    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd_len = try std.Io.Dir.cwd().realPath(io, &cwd_buf);
    var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &tmp_buf);
    const rel = try std.fs.path.relative(a, cwd_buf[0..cwd_len], null, cwd_buf[0..cwd_len], tmp_buf[0..tmp_len]);
    defer a.free(rel);
    const rel_pack = try std.fs.path.join(a, &.{ rel, "pack" });
    defer a.free(rel_pack);
    try std.testing.expect(!std.fs.path.isAbsolute(rel_pack));

    const abs = resolveRelativeDir(a, io, rel_pack) orelse return error.TestUnexpectedResult;
    defer a.free(abs);
    const want = try std.fs.path.join(a, &.{ tmp_buf[0..tmp_len], "pack" });
    defer a.free(want);
    try std.testing.expectEqualStrings(want, abs);

    try std.testing.expect(resolveRelativeDir(a, io, want) == null);
    try std.testing.expect(resolveRelativeDir(a, io, "qwen3.8-flash-next") == null);
    try std.testing.expect(resolveRelativeDir(a, io, "") == null);
}

test "list: pack update lookups run unless the settings file turns pack_update_check off" {
    var on = try model_settings.parse(std.testing.allocator, "{}");
    defer on.deinit();
    try std.testing.expect(packChecksFor(&on));
    var off = try model_settings.parse(std.testing.allocator, "{\"server\":{\"pack_update_check\":false}}");
    defer off.deinit();
    try std.testing.expect(!packChecksFor(&off));
    var other = try model_settings.parse(std.testing.allocator, "{\"server\":{\"update_check\":false}}");
    defer other.deinit();
    try std.testing.expect(packChecksFor(&other));
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

const StopHarness = struct {
    stop: *std.atomic.Value(bool),
    curl_started: std.atomic.Value(bool) = .init(false),
    done: std.atomic.Value(bool) = .init(false),

    fn report(_: *anyopaque, _: []const u8) void {}

    fn event(impl: *anyopaque, ev: PullEvent) bool {
        const self: *StopHarness = @ptrCast(@alignCast(impl));
        switch (ev) {
            .child => |pid| if (pid != null) self.curl_started.store(true, .release),
            else => {},
        }
        return !self.stop.load(.monotonic);
    }
};

test "cli: a stop ends a pull held in its listing, not only one downloading files" {
    const io = std.testing.io;
    const http_conn = @import("http_conn.zig");
    // A listening socket nobody accepts: curl connects, sends the listing request and waits for an answer.
    var listener = try http_conn.startListener("127.0.0.1", 0);
    var closed = false;
    defer if (!closed) listener.deinit(io);
    var ep_buf: [64]u8 = undefined;
    const endpoint = try std.fmt.bufPrint(&ep_buf, "http://127.0.0.1:{d}", .{listener.socket.address.ip4.port});
    const old_ep: ?[:0]u8 = if (std.c.getenv("SUSHI_HF_ENDPOINT")) |e| try testing.allocator.dupeSentinel(u8, std.mem.span(e), 0) else null;
    defer {
        if (old_ep) |z| {
            _ = setenv("SUSHI_HF_ENDPOINT", z.ptr, 1);
            testing.allocator.free(z);
        } else {
            _ = unsetenv("SUSHI_HF_ENDPOINT");
        }
    }
    var epz: [64:0]u8 = undefined;
    @memcpy(epz[0..endpoint.len], endpoint);
    epz[endpoint.len] = 0;
    _ = setenv("SUSHI_HF_ENDPOINT", epz[0..endpoint.len :0].ptr, 1);

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const dest = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(dest);
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    var stop = std.atomic.Value(bool).init(false);
    var h: StopHarness = .{ .stop = &stop };
    const T = struct {
        fn run(hh: *StopHarness, alloc: std.mem.Allocator, ioo: std.Io, dest_dir: []const u8) void {
            const reporter: Reporter = .{ .impl = hh, .reportFn = &StopHarness.report, .eventFn = &StopHarness.event, .stop = hh.stop };
            _ = pullRepo(alloc, ioo, .{ .repo = "beamster/Stalled" }, dest_dir, reporter, false) catch {};
            hh.done.store(true, .release);
        }
    }.run;
    const t = try std.Thread.spawn(.{}, T, .{ &h, arena.allocator(), io, dest });
    var start_waited_ms: usize = 0;
    var ts = std.c.timespec{ .sec = 0, .nsec = 1_000_000 };
    while (!h.curl_started.load(.acquire) and !h.done.load(.acquire) and start_waited_ms < 2000) : (start_waited_ms += 1) {
        _ = std.c.nanosleep(&ts, null);
    }
    stop.store(true, .monotonic);
    var waited_ms: usize = 0;
    ts = .{ .sec = 0, .nsec = 25_000_000 };
    while (!h.done.load(.acquire) and waited_ms < 2500) : (waited_ms += 25) _ = std.c.nanosleep(&ts, null);
    const honoured = h.done.load(.acquire);
    listener.deinit(io); // the pending connection resets; curl returns so the thread can be joined
    closed = true;
    t.join();
    if (!honoured) {
        std.debug.print("a stop did not end the pull held in its listing\n", .{});
        return error.StopCannotReachListing;
    }
}

test "cli: an orphan .partial of a file the repo dropped does not hide a finished pack" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(root);
    const pack = try std.fmt.allocPrint(testing.allocator, "{s}/pack", .{root});
    defer testing.allocator.free(pack);
    try tmp.dir.createDirPath(io, "pack");
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/model.safetensors", .data = "12345" });
    // A pull cut short on a shard, then a revision that no longer lists it: the pull failed before the manifest
    // was written (it removes the old one first), so no manifest ever named the shard and nothing removed it.
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/dropped.safetensors.partial", .data = "12" });
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const listing = [_]hf_pull.RepoFile{
        .{ .path = @constCast("config.json"), .size = 2 },
        .{ .path = @constCast("model.safetensors"), .size = 5 },
    };
    try hf_pull.writeManifest(arena_state.allocator(), io, pack, .{ .repo = "beamster/X", .files = &listing });
    // The pull succeeded (manifest written, marker cleared): the folder is a complete, loadable checkpoint.
    if (!pack_state.of(io, pack).loadable()) {
        std.debug.print("a complete pack with the orphan .partial of a dropped shard reads unfinished\n", .{});
        return error.OrphanHidesPack;
    }
}

test "cli: a pack in the flat layout is used by its name, not pulled again" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(home);
    // The repo `sushi run <name>` resolves to, which is not always the first alias's.
    const a = aliases[0];
    const repo = resolveShortName(a.name).?.repo;
    const base = repo[std.mem.indexOfScalar(u8, repo, '/').? + 1 ..];
    var sub_buf: [512]u8 = undefined;
    const sub = try std.fmt.bufPrint(&sub_buf, ".sushi/models/{s}", .{base});
    try model_discovery.writePackStub(io, tmp.dir, sub);
    var file_buf: [600]u8 = undefined;
    try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&file_buf, "{s}/model.safetensors", .{sub}), .data = "0123456789" });
    const flat = try std.fmt.allocPrint(testing.allocator, "{s}/.sushi/models/{s}", .{ home, base });
    defer testing.allocator.free(flat);
    // The copy is on disk exactly where `sushi list` finds it (`catalogPackPath`'s flat layout).
    try testing.expect(pack_state.of(io, flat).loadable());
    const org = try modelDestPath(testing.allocator, home, repo);
    defer testing.allocator.free(org);
    try testing.expect(!pack_state.of(io, org).loadable());

    // HOME = the fixture; the endpoint a closed loopback port, so a pull the bug takes cannot reach the network.
    const old_home_z: ?[:0]u8 = if (std.c.getenv("HOME")) |h| try testing.allocator.dupeSentinel(u8, std.mem.span(h), 0) else null;
    defer {
        if (old_home_z) |z| {
            _ = setenv("HOME", z.ptr, 1);
            testing.allocator.free(z);
        } else {
            _ = unsetenv("HOME");
        }
    }
    var home_z: [std.fs.max_path_bytes:0]u8 = undefined;
    const home_n = (try std.fmt.bufPrint(&home_z, "{s}", .{home})).len;
    home_z[home_n] = 0;
    _ = setenv("HOME", home_z[0..home_n :0].ptr, 1);
    const old_ep_z: ?[:0]u8 = if (std.c.getenv("SUSHI_HF_ENDPOINT")) |e| try testing.allocator.dupeSentinel(u8, std.mem.span(e), 0) else null;
    defer {
        if (old_ep_z) |z| {
            _ = setenv("SUSHI_HF_ENDPOINT", z.ptr, 1);
            testing.allocator.free(z);
        } else {
            _ = unsetenv("SUSHI_HF_ENDPOINT");
        }
    }
    _ = setenv("SUSHI_HF_ENDPOINT", "http://127.0.0.1:1", 1);

    const dir = ensureModelAvailable(testing.allocator, io, a.name) catch |err| {
        std.debug.print("sushi run {s} tried to pull although the flat copy is on disk ({t})\n", .{ a.name, err });
        return error.RePulled;
    };
    defer testing.allocator.free(dir);
    if (!std.mem.eql(u8, dir, flat)) {
        std.debug.print("sushi run {s} resolved to {s}, not the copy on disk {s}\n", .{ a.name, dir, flat });
        return error.WrongFolder;
    }
}


test "cli: a partial local pack is not listed as a chat model" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(root);
    // An interrupted pull: config.json is there, the weights are only a `.partial`.
    try model_discovery.writePackStub(io, tmp.dir, "partial");
    try tmp.dir.writeFile(io, .{ .sub_path = "partial/model.safetensors.partial", .data = "xx" });
    try model_discovery.writePackStub(io, tmp.dir, "whole");
    try tmp.dir.writeFile(io, .{ .sub_path = "whole/model.safetensors", .data = "xx" });
    for ([_][]const u8{ "partial", "whole" }) |name| {
        var sub = try tmp.dir.openDir(io, name, .{ .iterate = true });
        defer sub.close(io);
        // The local list prints a row for any folder with a config.json (`isModelDir`).
        try testing.expect(isModelDir(io, &sub));
        var out = std.Io.Writer.Allocating.init(testing.allocator);
        defer out.deinit();
        try printModelRow(io, testing.allocator, &out.writer, &sub, name, root, false);
        const row = out.written();
        try testing.expectEqual(std.mem.eql(u8, name, "whole"), std.mem.indexOf(u8, row, "chat") != null);
        try testing.expectEqual(std.mem.eql(u8, name, "partial"), std.mem.indexOf(u8, row, "sushi pull") != null);
    }
}

test "cli: a pull of a pack stopped in the flat layout resumes in the flat folder" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(root);
    const repo = aliases[0].repo;
    const base = repo[std.mem.indexOfScalar(u8, repo, '/').? + 1 ..];
    const flat = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ root, base });
    defer testing.allocator.free(flat);
    const org = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ root, repo });
    defer testing.allocator.free(org);

    // Nothing on disk: a first pull goes to the org folder.
    const fresh = try pullFolder(io, testing.allocator, root, repo);
    defer testing.allocator.free(fresh);
    try testing.expectEqualStrings(org, fresh);

    // An update of a flat pack, stopped once its record was removed: only the marker is left to say whose it is.
    try model_discovery.writePackStub(io, tmp.dir, base);
    var sb: [600]u8 = undefined;
    try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&sb, "{s}/model.safetensors.partial", .{base}), .data = "01234" });
    try setPullMarker(io, flat, repo);
    try testing.expect(!pack_state.of(io, flat).loadable());
    const stopped = try pullFolder(io, testing.allocator, root, repo);
    defer testing.allocator.free(stopped);
    if (!std.mem.eql(u8, stopped, flat)) {
        std.debug.print("a pull of {s} stopped in {s} resumes in {s}\n", .{ repo, flat, stopped });
        return error.SecondCopy;
    }

    // Another pack's stopped pull under this pack's folder name is not this pack's folder.
    try setPullMarker(io, flat, "someone/else");
    const other = try pullFolder(io, testing.allocator, root, repo);
    defer testing.allocator.free(other);
    try testing.expectEqualStrings(org, other);
}

test "cli: a pack present in both layouts is served from the org folder" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(root);
    const repo = aliases[0].repo;
    const base = repo[std.mem.indexOfScalar(u8, repo, '/').? + 1 ..];
    // Both layouts complete: `<root>/<org>/<repo>` (a pull) and `<root>/<base>` (an `hf download --local-dir`).
    try model_discovery.writePackStub(io, tmp.dir, repo);
    try model_discovery.writePackStub(io, tmp.dir, base);
    var sb: [600]u8 = undefined;
    try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&sb, "{s}/model.safetensors", .{repo}), .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&sb, "{s}/model.safetensors", .{base}), .data = "0123456789" });
    const got = catalogPackPath(io, testing.allocator, root, repo) orelse return error.NotListed;
    defer testing.allocator.free(got);
    const want = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ root, repo });
    defer testing.allocator.free(want);
    if (!std.mem.eql(u8, got, want)) {
        std.debug.print("a twice-installed pack is served from {s}, not the org folder\n", .{got});
        return error.FlatPreferred;
    }
}

const SilentReporter = struct {
    fn say(_: *anyopaque, _: []const u8) void {}
};

var silent_dummy: u8 = 0;

fn silentReporter() Reporter {
    return .{ .impl = &silent_dummy, .reportFn = &SilentReporter.say };
}

test "cli: a pull seals each weights file at its check and no small text file" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "12345" });
    var weights: hf_pull.RepoFile = .{ .path = @constCast("model.safetensors"), .size = 5 };
    var config: hf_pull.RepoFile = .{ .path = @constCast("config.json"), .size = 2 };
    try sealVerified(io, tmp.dir, silentReporter(), &weights);
    try sealVerified(io, tmp.dir, silentReporter(), &config);
    try testing.expect(weights.seal != null);
    try testing.expect(config.seal == null);
    try testing.expectEqual(hf_pull.SealCheck.holds, hf_pull.sealCheck(io, tmp.dir, weights));
    var missing: hf_pull.RepoFile = .{ .path = @constCast("gone.safetensors"), .size = 1 };
    try testing.expectError(error.FileNotFound, sealVerified(io, tmp.dir, silentReporter(), &missing));
}

test "cli: a weights file that no longer stats as its record sealed it is hashed, not skipped" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "m.safetensors", .data = "12345" });
    const st = try tmp.dir.statFile(io, "m.safetensors", .{});
    const listed: hf_pull.RepoFile = .{ .path = @constCast("m.safetensors"), .size = 5, .oid = @constCast("aa"), .lfs = true };
    var sealed = listed;
    sealed.seal = hf_pull.Seal.of(st);
    const old: hf_pull.Manifest = .{ .files = &.{sealed} };
    const dir = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(dir);
    const prior = priorRow(io, tmp.dir, dir, old, "m.safetensors");
    try testing.expectEqual(hf_pull.Action.skip, hf_pull.decide(listed, prior, true, 5));
    // Another file of the same size takes its place: the record's word no longer covers it.
    try tmp.dir.writeFile(io, .{ .sub_path = "m.new", .data = "54321" });
    try tmp.dir.rename("m.new", tmp.dir, "m.safetensors", io);
    try testing.expect(priorRow(io, tmp.dir, dir, old, "m.safetensors") == null);
    try testing.expectEqual(hf_pull.Action.hash, hf_pull.decide(listed, priorRow(io, tmp.dir, dir, old, "m.safetensors"), true, 5));
    try testing.expect(priorRow(io, tmp.dir, dir, old, "other") == null);
    try testing.expect(priorRow(io, tmp.dir, dir, null, "m.safetensors") == null);
}

test "cli: a local row for a folder whose sealed weights changed says changed, and a tokenizer.json.partial keeps a pack partial" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(root);
    try model_discovery.writePackStub(io, tmp.dir, "sealed");
    try tmp.dir.writeFile(io, .{ .sub_path = "sealed/model.safetensors", .data = "12345" });
    const st = try tmp.dir.statFile(io, "sealed/model.safetensors", .{});
    const rows = [_]hf_pull.RepoFile{.{ .path = @constCast("model.safetensors"), .size = 5, .oid = @constCast("aa"), .seal = hf_pull.Seal.of(st) }};
    const pack = try std.fmt.allocPrint(testing.allocator, "{s}/sealed", .{root});
    defer testing.allocator.free(pack);
    try hf_pull.writeManifest(testing.allocator, io, pack, .{ .repo = "beamster/X", .files = &rows });
    try tmp.dir.writeFile(io, .{ .sub_path = "sealed/model.new", .data = "54321" });
    try tmp.dir.rename("sealed/model.new", tmp.dir, "sealed/model.safetensors", io);
    var sub = try tmp.dir.openDir(io, "sealed", .{ .iterate = true });
    defer sub.close(io);
    var out = std.Io.Writer.Allocating.init(testing.allocator);
    defer out.deinit();
    try printModelRow(io, testing.allocator, &out.writer, &sub, "sealed", root, false);
    try testing.expect(std.mem.indexOf(u8, out.written(), "changed") != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "chat") == null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "sushi pull") != null);
}

test "cli: a v1 folder with one replaced shard is hashed, and only that shard downloads again" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(root);
    var rows: [3]hf_pull.RepoFile = undefined;
    const names = [_][]const u8{ "a.safetensors", "b.safetensors", "config.json" };
    var oids: [3][64]u8 = undefined;
    for (names, &rows, &oids) |n, *row, *oid| {
        try tmp.dir.writeFile(io, .{ .sub_path = n, .data = "12345" });
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ root, n });
        var digest: [64]u8 = undefined;
        oid.* = (try hf_pull.digestFile(io, path, true, &digest))[0..64].*;
        row.* = .{ .path = @constCast(n), .size = 5, .oid = &oid.*, .lfs = true };
    }
    // The v1 record vouches for all three; then a shard is swapped for another file of the same size.
    const v1: hf_pull.Manifest = .{ .files = &rows };
    try tmp.dir.writeFile(io, .{ .sub_path = "b.safetensors", .data = "54321" });
    var match: [2]bool = undefined;
    var to_hash: [2]hf_pull.RepoFile = undefined;
    for (rows[0..2], 0..) |f, i| {
        try testing.expectEqual(hf_pull.Action.hash, hf_pull.decide(f, priorRow(io, tmp.dir, root, v1, f.path), true, 5));
        to_hash[i] = f;
    }
    hf_pull.hashMatches(io, root, &to_hash, &match, null);
    try testing.expectEqualSlices(bool, &.{ true, false }, &match);
    // A small text file keeps the record's word.
    try testing.expectEqual(hf_pull.Action.skip, hf_pull.decide(rows[2], priorRow(io, tmp.dir, root, v1, "config.json"), true, 5));
}

test "cli: ensureModelAvailable resolves models in HF_HUB_CACHE without pulling or refusing non-beamster orgs" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(base);

    const home = try std.fmt.allocPrint(testing.allocator, "{s}/home", .{base});
    defer testing.allocator.free(home);
    try tmp.dir.createDirPath(io, "home/.sushi/models");
    try tmp.dir.createDirPath(io, "hf/models--mlx-community--Cached-Test/refs");
    try tmp.dir.createDirPath(io, "hf/models--mlx-community--Cached-Test/snapshots/11223344");
    try tmp.dir.writeFile(io, .{ .sub_path = "hf/models--mlx-community--Cached-Test/refs/main", .data = "11223344\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf/models--mlx-community--Cached-Test/snapshots/11223344/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf/models--mlx-community--Cached-Test/snapshots/11223344/model.safetensors", .data = "0123" });

    const old_home_z: ?[:0]u8 = if (std.c.getenv("HOME")) |h| try testing.allocator.dupeSentinel(u8, std.mem.span(h), 0) else null;
    defer {
        if (old_home_z) |z| {
            _ = setenv("HOME", z.ptr, 1);
            testing.allocator.free(z);
        } else _ = unsetenv("HOME");
    }
    const old_hf_z: ?[:0]u8 = if (std.c.getenv("HF_HUB_CACHE")) |h| try testing.allocator.dupeSentinel(u8, std.mem.span(h), 0) else null;
    defer {
        if (old_hf_z) |z| {
            _ = setenv("HF_HUB_CACHE", z.ptr, 1);
            testing.allocator.free(z);
        } else _ = unsetenv("HF_HUB_CACHE");
    }
    const home_z = try testing.allocator.dupeSentinel(u8, home, 0);
    defer testing.allocator.free(home_z);
    const hf_z = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/hf", .{base}, 0);
    defer testing.allocator.free(hf_z);
    _ = setenv("HOME", home_z.ptr, 1);
    _ = setenv("HF_HUB_CACHE", hf_z.ptr, 1);

    // Off by default until --hf-cache or server.hf_cache opts in.
    try testing.expect(!hfCacheEnabled(testing.allocator, io, false));
    try testing.expect(hfCacheEnabled(testing.allocator, io, true));

    // Explicit --hf-cache resolves the HF cache snapshot directly.
    const via_flag = try ensureModelAvailableWithOptions(testing.allocator, io, "mlx-community/Cached-Test", .{ .use_hf_cache = true });
    defer testing.allocator.free(via_flag);
    try testing.expect(std.mem.endsWith(u8, via_flag, "/hf/models--mlx-community--Cached-Test/snapshots/11223344"));

    // Persisted server.hf_cache: true also opts in with default options.
    try tmp.dir.writeFile(io, .{ .sub_path = "home/.sushi/model-settings.json", .data = "{\"server\":{\"hf_cache\":true}}" });
    try testing.expect(hfCacheEnabled(testing.allocator, io, false));
    const via_settings = try ensureModelAvailableWithOptions(testing.allocator, io, "mlx-community/Cached-Test", .{});
    defer testing.allocator.free(via_settings);
    try testing.expectEqualStrings(via_flag, via_settings);
}

fn bindLoopbackForReplTest() !struct { fd: c_int, port: u16 } {
    const fd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    errdefer _ = std.c.close(fd);
    var addr: std.c.sockaddr.in = .{ .port = 0, .addr = std.mem.nativeToBig(u32, 0x7f000001) };
    var len: std.c.socklen_t = @sizeOf(@TypeOf(addr));
    if (std.c.bind(fd, @ptrCast(&addr), len) != 0) return error.BindFailed;
    if (std.c.listen(fd, 4) != 0) return error.ListenFailed;
    if (std.c.getsockname(fd, @ptrCast(&addr), &len) != 0) return error.SocknameFailed;
    return .{ .fd = fd, .port = std.mem.bigToNative(u16, addr.port) };
}

test "cli: REPL sends Authorization Bearer key to strict local server (L-49)" {
    const a = testing.allocator;
    const io = testing.io;
    const srv = try bindLoopbackForReplTest();
    defer _ = std.c.close(srv.fd);

    const old_key = @import("server_state.zig").g_api_key;
    defer @import("server_state.zig").g_api_key = old_key;
    @import("server_state.zig").g_api_key = "strict-test-key";

    const Handler = struct {
        fd: c_int,
        saw_auth: bool = false,
        fn run(self: *@This()) void {
            const c = std.c.accept(self.fd, null, null);
            if (c < 0) return;
            defer _ = std.c.close(c);
            var buf: [4096]u8 = undefined;
            var total: usize = 0;
            while (total < buf.len) {
                const n = std.c.read(c, buf[total..].ptr, buf.len - total);
                if (n <= 0) break;
                total += @intCast(n);
                if (std.mem.indexOf(u8, buf[0..total], "\r\n\r\n") != null) break;
            }
            const req = buf[0..total];
            self.saw_auth = std.mem.indexOf(u8, req, "Bearer strict-test-key") != null;
            const resp = if (self.saw_auth)
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n"
            else
                "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: 26\r\nConnection: close\r\n\r\n{\"error\":\"missing api key\"}";
            var off: usize = 0;
            while (off < resp.len) {
                const w = std.c.write(c, resp[off..].ptr, resp.len - off);
                if (w <= 0) break;
                off += @intCast(w);
            }
        }
    };
    var handler: Handler = .{ .fd = srv.fd };
    const th = try std.Thread.spawn(.{}, Handler.run, .{&handler});

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/v1/chat/completions", .{srv.port});
    defer a.free(url);
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    const reply = try streamOneTurn(a, io, url, "{\"messages\":[]}", &out.writer);
    defer reply.deinit(a);
    th.join();

    try testing.expect(handler.saw_auth);
    try testing.expectEqualStrings("hi", reply.content);

    // Also verify /v1/models fetch forwards Authorization: Bearer and SUSHI_API_KEY precedence.
    try testing.expectEqualStrings("exp", resolveReplApiKeyWithEnv("exp", "glob", "env").?);
    try testing.expectEqualStrings("glob", resolveReplApiKeyWithEnv(null, "glob", "env").?);
    try testing.expectEqualStrings("env", resolveReplApiKeyWithEnv("", null, "env").?);
    try testing.expect(resolveReplApiKeyWithEnv("", "", "") == null);

    const ModelsHandler = struct {
        fd: c_int,
        saw_auth: bool = false,
        fn run(self: *@This()) void {
            const c = std.c.accept(self.fd, null, null);
            if (c < 0) return;
            defer _ = std.c.close(c);
            var buf: [4096]u8 = undefined;
            var total: usize = 0;
            while (total < buf.len) {
                const n = std.c.read(c, buf[total..].ptr, buf.len - total);
                if (n <= 0) break;
                total += @intCast(n);
                if (std.mem.indexOf(u8, buf[0..total], "\r\n\r\n") != null) break;
            }
            self.saw_auth = std.mem.indexOf(u8, buf[0..total], "Bearer env-strict-key") != null;
            const body = "{\"data\":[{\"id\":\"m1\",\"capabilities\":[\"vision\"]}]}";
            const resp = if (self.saw_auth)
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 49\r\nConnection: close\r\n\r\n" ++ body
            else
                "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            var off: usize = 0;
            while (off < resp.len) {
                const w = std.c.write(c, resp[off..].ptr, resp.len - off);
                if (w <= 0) break;
                off += @intCast(w);
            }
        }
    };
    @import("server_state.zig").g_api_key = null;
    const old_env_z: ?[:0]u8 = if (std.c.getenv("SUSHI_API_KEY")) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (old_env_z) |z| {
            _ = setenv("SUSHI_API_KEY", z.ptr, 1);
            a.free(z);
        } else _ = unsetenv("SUSHI_API_KEY");
    }
    _ = setenv("SUSHI_API_KEY", "env-strict-key", 1);

    var mh: ModelsHandler = .{ .fd = srv.fd };
    const mth = try std.Thread.spawn(.{}, ModelsHandler.run, .{&mh});
    const models_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/v1/models", .{srv.port});
    defer a.free(models_url);
    const info = fetchReplModels(a, io, models_url, resolveReplApiKey(null)) orelse return error.TestExpectedModels;
    defer info.deinit(a);
    mth.join();
    try testing.expect(mh.saw_auth);
    try testing.expectEqualStrings("m1", info.id);
    try testing.expect(info.vision);
}

test "cli: REPL preserves >128 KiB SSE tool-call lines instead of silently dropping at 64 KiB (L-57)" {
    const a = testing.allocator;
    const io = testing.io;
    const srv = try bindLoopbackForReplTest();
    defer _ = std.c.close(srv.fd);

    const payload_len: usize = 140 * 1024;
    const big_payload = try a.alloc(u8, payload_len);
    defer a.free(big_payload);
    @memset(big_payload, 'x');
    const sse_resp = try std.fmt.allocPrint(
        a,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n" ++
            "data: {{\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":\"call_big\",\"function\":{{\"name\":\"write_file\",\"arguments\":\"{{\\\"path\\\":\\\"big.txt\\\",\\\"content\\\":\\\"{s}\\\"}}\"}}}}]}}}}]}}\n\n" ++
            "data: [DONE]\n\n",
        .{big_payload},
    );
    defer a.free(sse_resp);

    const Handler = struct {
        fd: c_int,
        resp: []const u8,
        fn run(self: *const @This()) void {
            const c = std.c.accept(self.fd, null, null);
            if (c < 0) return;
            defer _ = std.c.close(c);
            var req_buf: [2048]u8 = undefined;
            _ = std.c.read(c, &req_buf, req_buf.len);
            var off: usize = 0;
            while (off < self.resp.len) {
                const w = std.c.write(c, self.resp[off..].ptr, self.resp.len - off);
                if (w <= 0) break;
                off += @intCast(w);
            }
        }
    };
    const handler: Handler = .{ .fd = srv.fd, .resp = sse_resp };
    const th = try std.Thread.spawn(.{}, Handler.run, .{&handler});

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/v1/chat/completions", .{srv.port});
    defer a.free(url);
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    const reply = try streamOneTurn(a, io, url, "{\"messages\":[]}", &out.writer);
    defer reply.deinit(a);
    th.join();

    try testing.expectEqual(@as(usize, 1), reply.tool_calls.len);
    try testing.expectEqualStrings("write_file", reply.tool_calls[0].name);
    try testing.expect(reply.tool_calls[0].arguments.len > payload_len);

    // Exceeding the configured SSE line ceiling surfaces error.SseLineTooLong explicitly (never silently drops).
    var over_reader: std.Io.Reader = .fixed("data: 0123456789abcdef0123456789abcdef\n\n");
    var over_out: std.Io.Writer.Allocating = .init(a);
    defer over_out.deinit();
    try testing.expectError(error.SseLineTooLong, readReplStreamWithLimit(a, &over_reader, &over_out.writer, 16));
}
