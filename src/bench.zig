//! `sushi bench`: the release bench client. It drives a server somebody else booted (tests/bench.sh does the
//! hygiene and the boot) with two fixed token-id corpora, a code arm and a prose arm, one after the other: each is
//! a 4k cold request, then 16 windows of 8192 tokens, each restoring the previous request's prompt-end point. Docs: process-measurement.md#release-bench.

const std = @import("std");
const err_name = @import("err_name.zig");
const io_util = @import("io_util.zig");
const log = @import("log.zig");
const cli_error = @import("cli_error.zig");
const gpu_clock = @import("gpu_clock.zig");
const gpu_live = @import("gpu_clock_live.zig");
const energy = @import("energy.zig");
const box = @import("bench_box.zig");
const host_http_call = @import("host_http_call.zig");
const server_api_infer_call = @import("server_api_infer_call.zig");
const mlx = @import("tensor.zig");
const server_state = @import("server_state.zig");
const LoadedModel = @import("model_registry.zig").LoadedModel;
const version_mod = @import("version.zig");
const expectError = @import("test_expect.zig").expectError;
const testing = std.testing;

pub const window: usize = 8192;
pub const first_rung: usize = 4096;
pub const max_rung: usize = 131072;
pub const samples_per_rung: usize = 3;
pub const corpus_seed: u64 = 0x5a5a_c0de;
/// Pride and Prejudice, public domain (Project Gutenberg #1342) with the Project Gutenberg header and footer removed.
const prose_text = @embedFile("fixtures/prose_pride_and_prejudice.txt");
/// A corpus holds the largest rung's prompt plus this margin, so the last window is never short.
const corpus_margin: usize = 928;
/// A request counts as restored when its cached tokens fall this close below the point it should restore
/// (the prompt-end checkpoint trails the prompt end by up to 34 tokens).
const restore_slack: usize = 64;
pub const default_rungs = [_]usize{ 4096, 8192, 16384, 32768, 65536, 131072 };

pub const USAGE =
    \\Usage: sushi bench --model <dir> [bench options] [serve flags]
    \\       sushi bench --url <host:port> --out <dir> --log <server.log> [bench options]
    \\
    \\The release bench, once on a code corpus and once on prose: a cold 4k request, then windows of 8192 tokens
    \\each restoring the previous prompt end, and 3 decode samples at every rung (4k, 8k, 16k, 32k, 64k and 128k).
    \\
    \\--model loads the pack in this process and sends the requests straight to the scheduler: no server, no HTTP.
    \\Every serve flag (--memory-budget-gb, --weight-budget-gb, --kv-quant, --no-mtp, --ctx-size, ...) is accepted and applies as it does
    \\to `sushi serve --model`; the speculative mode, the prefix cache and the kv8 default are the server's. The
    \\prefix cache is a private directory under --out, removed at the end unless --out names the run. The run ends
    \\with a table of prefill, decode and mode by arm and rung.
    \\--url drives a server somebody else booted (tests/bench.sh boots it and takes the box rules) and reads its log.
    \\
    \\Beside the tok/s it reports energy per token: this process's CPU mJ, CPU ms and millions of instructions
    \\(with --model only), and the whole machine's GPU mJ with its mean MHz as a record. A Mac without the library
    \\behind the GPU reading still runs and says so.
    \\
    \\Either way it reads the GPU clock and thermal pressure beside every request, with no sudo, and
    \\stops with an error when the busy clock is throttled (at most 1100 MHz); the pressure level is recorded only.
    \\Where the clock cannot be read it says so and runs unmonitored.
    \\
    \\Options:
    \\  --model <dir>          Pack to load and bench in this process (with --url: the model id to send)
    \\  --url <host:port>      Server to drive instead (default 127.0.0.1:8080 when --model is absent)
    \\  --rungs <list>         Decode rungs, comma separated, `k` = 1024: 4k,16k or 8192 (default
    \\                           4k,8k,16k,32k,64k,128k). Each is 4096 or a multiple of 8192 up to 131072; the
    \\                           ladder runs in 8192-token windows to the largest and decodes only at the listed ones
    \\  --tokens <n>           Tokens decoded per sample (default 256; the prose arm decodes at most 128)
    \\  --code-only            Run the code arm only
    \\  --prose-only           Run the prose arm only
    \\  --out <dir>            Directory for bench.json, the raw samples (default with --model:
    \\                           ~/.sushi/runs/bench-<UTC yyyymmdd-hhmmss>/; required with --url)
    \\  --log <path>           --url only: the server's log, for the speculative mode and the restore time (required)
    \\  --report <path>        Write the docs/bench/v<ver>/<model>.md report here
    \\  --version [<ver>]      Release version for the report title (default: this binary's version)
    \\  --stamp <text>         Header lines for the report (commit, binary, hardware); \n separates lines
    \\  --help                 Show this help
    \\
;

pub const ArmSelect = enum { both, code_only, prose_only };

pub const default_url = "127.0.0.1:8080";

pub const Options = struct {
    help: bool = false,
    url: []const u8 = default_url,
    url_given: bool = false,
    model: []const u8 = "",
    out_dir: []const u8 = "",
    log_path: []const u8 = "",
    report: []const u8 = "",
    version: []const u8 = "",
    stamp: []const u8 = "",
    decode_tokens: u32 = 256,
    rungs: []const usize = &default_rungs,
    arms: ArmSelect = .both,
    serve_args: []const []const u8 = &.{},

    pub fn inProcess(o: Options) bool {
        return !o.url_given and o.model.len > 0;
    }

    pub fn runsArm(o: Options, arm: Arm) bool {
        return switch (o.arms) {
            .both => true,
            .code_only => arm == .code,
            .prose_only => arm == .prose,
        };
    }
};

pub const ParseError = error{ UnknownArgument, MissingValue, BadValue, MissingRequired, ConflictingFlags };

/// The flag a failed parse names, for the message beside the error.
pub var rejected_flag: []const u8 = "";

/// Every flag that takes a value, for the parser and the help-lists-every-flag test.
const value_flags = [_][]const u8{ "--url", "--model", "--out", "--log", "--report", "--version", "--stamp", "--tokens", "--rungs" };

fn fail(flag: []const u8, err: ParseError) ParseError {
    rejected_flag = flag;
    return err;
}

fn validRung(len: usize) bool {
    return len == first_rung or (len >= window and len <= max_rung and len % window == 0);
}

pub fn parseRungs(allocator: std.mem.Allocator, text: []const u8) error{ BadValue, OutOfMemory }![]usize {
    var list: std.ArrayList(usize) = .empty;
    errdefer list.deinit(allocator);
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |raw| {
        const item = std.mem.trim(u8, raw, " ");
        const kilo = item.len > 0 and (item[item.len - 1] == 'k' or item[item.len - 1] == 'K');
        const n = std.fmt.parseInt(usize, if (kilo) item[0 .. item.len - 1] else item, 10) catch return error.BadValue;
        const len = if (kilo) std.math.mul(usize, n, 1024) catch return error.BadValue else n;
        if (!validRung(len)) return error.BadValue;
        try list.append(allocator, len);
    }
    std.mem.sort(usize, list.items, {}, std.sort.asc(usize));
    var kept: usize = 0;
    for (list.items) |v| {
        if (kept > 0 and list.items[kept - 1] == v) continue;
        list.items[kept] = v;
        kept += 1;
    }
    list.shrinkRetainingCapacity(kept);
    return list.toOwnedSlice(allocator);
}

/// With `--url` the bench is an HTTP client, and a flag it does not own is an error. Without it, `--model` names
/// a pack to load here, and every flag the bench does not own is left in `serve_args` for the serve parser.
pub fn parseArgs(allocator: std.mem.Allocator, args: []const []const u8) (ParseError || std.mem.Allocator.Error)!Options {
    rejected_flag = "";
    var o: Options = .{ .version = version_mod.current() };
    var rest: std.ArrayList([]const u8) = .empty;
    var code_only = false;
    var prose_only = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            o.help = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--code-only")) {
            code_only = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--prose-only")) {
            prose_only = true;
            continue;
        }
        // The version is optional: bare, or followed by a flag, it is this binary's.
        if (std.mem.eql(u8, a, "--version") and (i + 1 >= args.len or std.mem.startsWith(u8, args[i + 1], "-"))) continue;
        const idx = for (value_flags, 0..) |f, n| {
            if (std.mem.eql(u8, a, f)) break n;
        } else {
            try rest.append(allocator, a);
            continue;
        };
        i += 1;
        if (i >= args.len) return fail(a, error.MissingValue);
        const v = args[i];
        switch (idx) {
            0 => {
                if (std.mem.indexOfScalar(u8, v, ':') == null or std.mem.indexOfScalar(u8, v, '/') != null) return fail(a, error.BadValue);
                o.url = v;
                o.url_given = true;
            },
            1 => o.model = v,
            2 => o.out_dir = v,
            3 => o.log_path = v,
            4 => o.report = v,
            5 => o.version = v,
            6 => o.stamp = v,
            7 => {
                o.decode_tokens = std.fmt.parseInt(u32, v, 10) catch return fail(a, error.BadValue);
                if (o.decode_tokens < 2) return fail(a, error.BadValue);
            },
            8 => o.rungs = parseRungs(allocator, v) catch |e| return if (e == error.OutOfMemory) e else fail(a, error.BadValue),
            else => unreachable,
        }
    }
    if (code_only and prose_only) return fail("--code-only with --prose-only", error.ConflictingFlags);
    o.arms = if (code_only) .code_only else if (prose_only) .prose_only else .both;
    if (o.help) return o;
    if (o.inProcess()) {
        if (o.log_path.len > 0) return fail("--log", error.ConflictingFlags);
        var serve: std.ArrayList([]const u8) = .empty;
        try serve.appendSlice(allocator, &.{ "--model", o.model });
        try serve.appendSlice(allocator, rest.items);
        o.serve_args = serve.items;
    } else {
        if (rest.items.len > 0) return fail(rest.items[0], error.UnknownArgument);
        if (o.out_dir.len == 0) return fail("--out", error.MissingRequired);
        if (o.log_path.len == 0) return fail("--log", error.MissingRequired);
    }
    return o;
}

pub fn corpusTokens(rungs: []const usize) usize {
    return rungs[rungs.len - 1] + corpus_margin;
}

// ── The corpus ──────────────────────────────────────────────────────────

const Rng = struct {
    s: u64,

    fn next(self: *Rng) u64 {
        self.s +%= 0x9e3779b97f4a7c15;
        var z = self.s;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        return z ^ (z >> 31);
    }

    fn below(self: *Rng, n: usize) usize {
        return @intCast(self.next() % n);
    }

    fn pick(self: *Rng, comptime list: []const []const u8) []const u8 {
        return list[self.below(list.len)];
    }
};

const nouns = [_][]const u8{ "order", "invoice", "session", "token", "cart", "user", "ledger", "queue", "cache", "route", "tenant", "webhook", "report", "schedule", "policy", "metric", "stream", "batch", "index", "profile" };
const verbs = [_][]const u8{ "load", "save", "parse", "merge", "drop", "fetch", "retry", "emit", "build", "verify", "resolve", "flush", "rotate", "sync", "encode" };
const ts_types = [_][]const u8{ "string", "number", "boolean", "Date", "Uint8Array", "Record<string, unknown>", "string[]", "number | null" };

fn cap(buf: []u8, word: []const u8) []const u8 {
    @memcpy(buf[0..word.len], word);
    buf[0] = std.ascii.toUpper(buf[0]);
    return buf[0..word.len];
}

/// A seeded stream of synthetic TypeScript modules in an agent session's style: imports, interfaces,
/// a service class, helpers. The same seed gives the same bytes on every box.
pub const Corpus = struct {
    rng: Rng,
    module: usize = 0,

    pub fn init(seed: u64) Corpus {
        return .{ .rng = .{ .s = seed } };
    }

    /// Whole modules up to about 24 KB; the caller frees.
    pub fn nextChunk(self: *Corpus, allocator: std.mem.Allocator) ![]u8 {
        var out: std.Io.Writer.Allocating = .init(allocator);
        errdefer out.deinit();
        while (out.written().len < 24 * 1024) {
            try self.writeModule(&out.writer);
            try out.writer.writeAll("\n\n");
        }
        return out.toOwnedSlice();
    }

    fn writeModule(self: *Corpus, w: *std.Io.Writer) !void {
        const r = &self.rng;
        const n = self.module;
        self.module += 1;
        const noun = r.pick(&nouns);
        const other = r.pick(&nouns);
        var nb: [32]u8 = undefined;
        var ob: [32]u8 = undefined;
        const Noun = cap(&nb, noun);
        const Other = cap(&ob, other);
        try w.print("// src/{s}/{s}-{d}.ts\n", .{ noun, noun, n });
        try w.print("import {{ {s}Record{d}, {s}Options }} from \"../{s}/{s}-{d}\";\n", .{ Other, r.below(900), Other, other, other, r.below(900) });
        try w.writeAll("import type { Logger } from \"../core/logger\";\n\n");
        try w.print("export interface {s}Record{d} {{\n  id: string;\n", .{ Noun, n });
        for (0..3 + r.below(4)) |_| try w.print("  {s}{s}: {s};\n", .{ r.pick(&verbs), r.pick(&nouns), r.pick(&ts_types) });
        try w.writeAll("}\n\n");
        try w.print("export class {s}Service{d} {{\n  private readonly cache = new Map<string, {s}Record{d}>();\n", .{ Noun, n, Noun, n });
        try w.print("  constructor(private readonly log: Logger, private readonly limit = {d}) {{}}\n", .{16 + r.below(4096)});
        for (0..3 + r.below(3)) |_| {
            const verb = r.pick(&verbs);
            var vb: [32]u8 = undefined;
            const Verb = cap(&vb, verb);
            try w.print("\n  async {s}{s}(id: string, attempt = {d}): Promise<{s}Record{d} | undefined> {{\n", .{ verb, Noun, r.below(5), Noun, n });
            try w.print("    const hit = this.cache.get(id);\n    if (hit && attempt < {d}) return hit;\n", .{1 + r.below(9)});
            try w.print("    try {{\n      const next = await {s}{s}(id, {{ timeoutMs: {d} }});\n", .{ verb, Other, 50 * (1 + r.below(200)) });
            try w.print("      this.cache.set(id, next);\n      this.log.info(`{s}{s} ${{id}} size=${{this.cache.size}}`);\n      return next;\n", .{ Verb, Noun });
            try w.print("    }} catch (err) {{\n      if (attempt >= {d}) throw new Error(`{s} failed for ${{id}}: ${{String(err)}}`);\n", .{ 2 + r.below(6), verb });
            try w.print("      return this.{s}{s}(id, attempt + 1);\n    }}\n  }}\n", .{ verb, Noun });
        }
        try w.writeAll("}\n\n");
        try w.print("export function {s}Key{d}(parts: string[]): string {{\n  return parts.map((p) => p.trim().toLowerCase()).filter(Boolean).join(\"{s}\");\n}}", .{ noun, n, r.pick(&.{ ":", "/", "-", "|" }) });
    }
};

/// The text of the prose arm in pieces of at most about 24 KB, each ending at a blank line, so the server tokenizes
/// the same bytes on every box.
pub const ProseChunks = struct {
    text: []const u8,
    pos: usize = 0,

    pub fn next(self: *ProseChunks) ?[]const u8 {
        if (self.pos >= self.text.len) return null;
        const limit = 24 * 1024;
        var end = @min(self.pos + limit, self.text.len);
        if (end < self.text.len) {
            if (std.mem.lastIndexOf(u8, self.text[self.pos..end], "\n\n")) |at| end = self.pos + at + 2;
        }
        const piece = self.text[self.pos..end];
        self.pos = end;
        return piece;
    }
};

pub const Arm = enum { code, prose };

// ── The plan ────────────────────────────────────────────────────────────

pub const Kind = enum { ladder, repeat };

pub const Request = struct {
    prompt_len: usize,
    max_tokens: u32,
    kind: Kind,
    /// The prompt length whose end point this request should restore; 0 = cold.
    base: usize,
    /// What the request before it generated: a live state holds those tokens past `base`.
    tail: u32 = 0,
};

fn isRung(rungs: []const usize, len: usize) bool {
    return std.mem.indexOfScalar(usize, rungs, len) != null;
}

/// The 4k cold request, then every 8192-token window; a rung is followed by its two repeats at once so
/// a checkpoint cap cannot thin the point a repeat restores.
/// The prose arm decodes half the code arm's tokens a sample: its rounds are the slowest of the run.
pub const prose_decode_tokens: u32 = 128;

pub fn armDecodeTokens(arm: Arm, decode_tokens: u32) u32 {
    return if (arm == .prose) @min(decode_tokens, prose_decode_tokens) else decode_tokens;
}

pub fn plan(allocator: std.mem.Allocator, decode_tokens: u32, rungs: []const usize) ![]Request {
    var list: std.ArrayList(Request) = .empty;
    errdefer list.deinit(allocator);
    var prev: usize = 0;
    var len: usize = first_rung;
    var step: usize = 0;
    while (true) : (step += 1) {
        const decode = isRung(rungs, len);
        const tail: u32 = if (list.items.len > 0) list.items[list.items.len - 1].max_tokens else 0;
        try list.append(allocator, .{ .prompt_len = len, .max_tokens = if (decode) decode_tokens else 1, .kind = .ladder, .base = prev, .tail = tail });
        if (decode) for (1..samples_per_rung) |_| try list.append(allocator, .{ .prompt_len = len, .max_tokens = decode_tokens, .kind = .repeat, .base = len, .tail = decode_tokens });
        prev = len;
        if (len >= rungs[rungs.len - 1]) break;
        len = window * (step + 1);
    }
    return list.toOwnedSlice(allocator);
}

// ── Samples ─────────────────────────────────────────────────────────────

pub const Sample = struct {
    arm: Arm = .code,
    prompt_len: usize,
    kind: Kind,
    base: usize,
    tail: u32 = 0,
    max_tokens: u32,
    prompt_n: u32,
    cached_n: u32,
    completion_n: u32,
    prompt_ms: f64,
    predicted_ms: f64,
    wall_ms: f64,
    restore_ms: f64,
    restore_logged: bool,
    mode: []const u8,
    /// Median active GPU clock of the request's busy samples (0 = none) and its worst thermal pressure (null = not monitored).
    gpu_mhz: f64 = 0,
    gpu_pressure: ?gpu_clock.Pressure = null,
    /// The server ended the request through its repetition-loop stop, so fewer tokens than asked is expected.
    loop_stop: bool = false,
    /// Kernels the engine compiled inside the request: its time then holds their compiles.
    compiled: u32 = 0,
    /// What the request spent, cut at the end of its prefill; null when the run did not measure energy.
    energy: ?SampleEnergy = null,

    pub fn newTokens(s: Sample) u32 {
        return s.prompt_n -| s.cached_n;
    }

    /// The server's prefill time is its compute: the restore is timed apart (`restore_ms`) and never in it.
    pub fn prefillMs(s: Sample) f64 {
        return s.prompt_ms;
    }

    pub fn prefillTps(s: Sample) f64 {
        const ms = s.prefillMs();
        return if (ms > 0) @as(f64, @floatFromInt(s.newTokens())) * 1000.0 / ms else 0;
    }

    pub fn decodeTps(s: Sample) f64 {
        return if (s.predicted_ms > 0) @as(f64, @floatFromInt(s.completion_n)) * 1000.0 / s.predicted_ms else 0;
    }

    /// Request wall time up to the first token: everything but the decode after it.
    pub fn ttftMs(s: Sample) f64 {
        return @max(s.wall_ms - s.predicted_ms, 0);
    }
};

// ── Energy per token ────────────────────────────────────────────────────

/// One phase's own-process CPU, raw and per token. Null is a reading that is not there, never 0.
pub const Cut = struct {
    tokens: u32 = 0,
    cpu_nj: ?u64 = null,
    cpu_ns: ?u64 = null,
    instructions: ?u64 = null,
    cpu_mj_per_token: ?f64 = null,
    cpu_ms_per_token: ?f64 = null,
    instructions_per_token: ?f64 = null,
};

/// The GPU's energy is the whole machine's, so it belongs to a phase only when the request had just that one.
pub const GpuPhase = enum { prefill, decode, mixed };

pub const SampleEnergy = struct {
    prefill: Cut = .{},
    decode: Cut = .{},
    gpu_phase: GpuPhase = .mixed,
    gpu_nj: ?u64 = null,
    gpu_mj_per_token: ?f64 = null,
    gpu_mean_mhz: ?f64 = null,
};

/// Why a reading is missing: once per run when it could not be opened (an empty reason means it was taken), and a count
/// of the requests that lost it mid-run.
pub const EnergyNote = struct {
    measured: bool = false,
    cpu_unavailable: []const u8 = "",
    gpu_unavailable: []const u8 = "",
    clock_unavailable: []const u8 = "",
    requests: u32 = 0,
    cpu_failed: u32 = 0,
    gpu_failed: u32 = 0,
    clock_failed: u32 = 0,
};

pub const Bounds = struct { prefill_from: u64, boundary: u64 };

fn msToNs(ms: f64) u64 {
    return if (ms > 0) @intFromFloat(@round(ms * 1e6)) else 0;
}

/// The request's phases, anchored on its end: decode is the scheduler's decode time, prefill the time before it.
fn bounds(t0: u64, t_end: u64, prefill_ns: u64, predicted_ns: u64) Bounds {
    const boundary = @max(t_end -| predicted_ns, t0);
    return .{ .prefill_from = @max(boundary -| prefill_ns, t0), .boundary = boundary };
}

fn cutOf(win: ?energy.Cpu, tokens: u32) Cut {
    const w = win orelse return .{ .tokens = tokens };
    const per = energy.perToken(w, tokens);
    return .{
        .tokens = tokens,
        .cpu_nj = w.nj,
        .cpu_ns = w.ns,
        .instructions = w.instructions,
        .cpu_mj_per_token = if (per) |p| p.cpu_mj else null,
        .cpu_ms_per_token = if (per) |p| p.cpu_ms else null,
        .instructions_per_token = if (per) |p| p.instructions else null,
    };
}

fn gpuPhase(s: Sample) GpuPhase {
    if (s.max_tokens <= 1) return .prefill;
    return if (s.kind == .repeat) .decode else .mixed;
}

/// The energy readers of a run. Each is optional on its own: a missing one leaves its reason in `note` and its cells
/// n/a, and nothing else stops.
const Meter = struct {
    io: std.Io,
    cpu: ?*energy.CpuTimeline = null,
    gpu: energy.Gpu,
    clock: ?gpu_live.Reader = null,
    note: EnergyNote,
    /// Which readings the request in flight lost.
    lost: struct { cpu: bool = false, gpu: bool = false, clock: bool = false } = .{},

    const Mark = struct { t_ns: u64, gpu_nj: ?u64 };
    const End = struct { t0: u64, t_end: u64, gpu_nj: ?u64, mhz: ?f64 };

    /// `in_process`: the model is loaded in this process, so its CPU is the one `proc_pid_rusage` reads.
    fn start(gpa: std.mem.Allocator, io: std.Io, in_process: bool) Meter {
        var m: Meter = .{ .io = io, .gpu = energy.openGpuLive(), .note = .{ .measured = true } };
        switch (m.gpu) {
            .unavailable => |why| m.note.gpu_unavailable = why,
            .source => {},
        }
        m.clock = gpu_live.Reader.open();
        if (m.clock == null) m.note.clock_unavailable = "the IOReport GPU clock could not be read";
        if (!in_process) {
            m.note.cpu_unavailable = "the server is another process; --model loads it in this one";
        } else if (energy.CpuTimeline.start(gpa, io)) |tl| {
            m.cpu = tl;
        } else |_| {
            m.note.cpu_unavailable = "proc_pid_rusage gave no energy or instruction counters";
        }
        return m;
    }

    fn stop(m: *Meter) void {
        if (m.cpu) |c| c.stop();
    }

    fn readGpu(m: *Meter) ?u64 {
        return switch (m.gpu) {
            .source => |g| g.read(g.ctx),
            .unavailable => null,
        };
    }

    fn begin(m: *Meter) Mark {
        m.lost = .{};
        if (m.cpu) |c| {
            if (!c.begin()) m.lost.cpu = true;
        }
        if (m.clock) |*r| {
            if (r.sample() == null) m.lost.clock = true;
        }
        const gpu = m.readGpu();
        return .{ .t_ns = energy.nowNs(m.io), .gpu_nj = gpu };
    }

    /// Called the moment the request returns.
    fn end(m: *Meter, mark: Mark) End {
        const t_end = energy.nowNs(m.io);
        const after = m.readGpu();
        var mhz: ?f64 = null;
        if (m.clock) |*r| {
            if (r.sample()) |v| {
                if (v > 0) mhz = @floatFromInt(v);
            } else m.lost.clock = true;
        }
        if (m.cpu) |c| {
            if (!c.mark()) m.lost.cpu = true;
        }
        const spent: ?u64 = if (mark.gpu_nj != null and after != null and after.? >= mark.gpu_nj.?) after.? - mark.gpu_nj.? else null;
        if (m.gpu == .source and spent == null) m.lost.gpu = true;
        return .{ .t0 = mark.t_ns, .t_end = t_end, .gpu_nj = spent, .mhz = mhz };
    }

    /// The CPU spent in one phase of the request; null without a timeline, where it does not cover the phase, and
    /// for a phase that spent tokens in no time.
    fn phase(m: *Meter, from_ns: u64, to_ns: u64, tokens: u32) ?energy.Cpu {
        const c = m.cpu orelse return null;
        if (tokens > 0 and to_ns <= from_ns) return null;
        return c.window(from_ns, to_ns) orelse {
            m.lost.cpu = true;
            return null;
        };
    }

    /// The request's energy split by the scheduler's own phase times.
    fn attribute(m: *Meter, e: End, s: Sample) SampleEnergy {
        const b = bounds(e.t0, e.t_end, msToNs(s.prefillMs()), msToNs(s.predicted_ms));
        var out: SampleEnergy = .{ .gpu_phase = gpuPhase(s), .gpu_nj = e.gpu_nj, .gpu_mean_mhz = e.mhz };
        out.prefill = cutOf(m.phase(b.prefill_from, b.boundary, s.newTokens()), s.newTokens());
        out.decode = cutOf(m.phase(b.boundary, e.t_end, s.completion_n), s.completion_n);
        const tokens: u32 = switch (out.gpu_phase) {
            .prefill => s.newTokens(),
            .decode => s.completion_n,
            .mixed => 0,
        };
        if (e.gpu_nj) |nj| out.gpu_mj_per_token = energy.gpuMjPerToken(nj, tokens);
        m.note.requests += 1;
        if (m.lost.cpu) m.note.cpu_failed += 1;
        if (m.lost.gpu) m.note.gpu_failed += 1;
        if (m.lost.clock) m.note.clock_failed += 1;
        return out;
    }
};

pub const Problem = enum { restore_missed, no_restore_line, short_decode, gpu_throttled, compiled_in_request };

pub fn check(s: Sample) ?Problem {
    if (gpu_clock.verdict(s.gpu_mhz, s.gpu_pressure) != .ok) return .gpu_throttled;
    if (s.compiled > 0) return .compiled_in_request;
    if (s.base == 0) {
        if (s.cached_n != 0) return .restore_missed;
    } else if (s.cached_n + restore_slack < s.base or s.cached_n > s.base + s.tail) return .restore_missed;
    if (!s.restore_logged) return .no_restore_line;
    if (s.max_tokens > 1 and s.completion_n < s.max_tokens and !s.loop_stop) return .short_decode;
    return null;
}

pub fn median(vals: []const f64) f64 {
    var buf: [16]f64 = undefined;
    const n = @min(vals.len, buf.len);
    if (n == 0) return 0;
    @memcpy(buf[0..n], vals[0..n]);
    std.mem.sort(f64, buf[0..n], {}, std.sort.asc(f64));
    return if (n % 2 == 1) buf[n / 2] else (buf[n / 2 - 1] + buf[n / 2]) / 2;
}

// ── Wire formats ────────────────────────────────────────────────────────

pub fn promptBody(allocator: std.mem.Allocator, model: []const u8, ids: []const u32, max_tokens: u32) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    const w = &out.writer;
    try w.writeAll("{");
    if (model.len > 0) {
        try w.writeAll("\"model\":");
        try std.json.Stringify.value(model, .{}, w);
        try w.writeAll(",");
    }
    try w.print("\"max_tokens\":{d},\"temperature\":0,\"ignore_eos\":true,\"stream\":false,\"prompt\":[", .{max_tokens});
    for (ids, 0..) |id, i| {
        if (i > 0) try w.writeAll(",");
        try w.print("{d}", .{id});
    }
    try w.writeAll("]}");
    return out.toOwnedSlice();
}

pub const Completion = struct {
    prompt_n: u32,
    cached_n: u32,
    completion_n: u32,
    prompt_ms: f64,
    predicted_ms: f64,
    loop_stop: bool = false,
};

fn jsonNum(v: ?std.json.Value) ?f64 {
    const x = v orelse return null;
    return switch (x) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

/// `choices[0].finish_details.type == "repetition_loop"`, the shape server.zig's `finishDetailsField` emits.
fn loopStopped(root: std.json.ObjectMap) bool {
    const choices = root.get("choices") orelse return false;
    if (choices != .array or choices.array.items.len == 0 or choices.array.items[0] != .object) return false;
    const d = choices.array.items[0].object.get("finish_details") orelse return false;
    if (d != .object) return false;
    const ty = d.object.get("type") orelse return false;
    return ty == .string and std.mem.eql(u8, ty.string, "repetition_loop");
}

pub fn parseCompletion(allocator: std.mem.Allocator, body: []const u8) !Completion {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadCompletion;
    const t = parsed.value.object.get("timings") orelse return error.NoTimings;
    if (t != .object) return error.NoTimings;
    const o = t.object;
    return .{
        .loop_stop = loopStopped(parsed.value.object),
        .prompt_n = @intFromFloat(jsonNum(o.get("prompt_n")) orelse return error.NoTimings),
        .cached_n = @intFromFloat(jsonNum(o.get("cached_n")) orelse return error.NoTimings),
        .completion_n = @intFromFloat(jsonNum(o.get("predicted_n")) orelse return error.NoTimings),
        .prompt_ms = jsonNum(o.get("prompt_ms")) orelse return error.NoTimings,
        .predicted_ms = jsonNum(o.get("predicted_ms")) orelse return error.NoTimings,
    };
}

pub const Restore = struct { matched: usize, total: usize, ms: f64 };

/// The last `... reused N of M prompt tokens from T, prefilling K; lookup and restore X ms` line of a log segment.
pub fn parseRestore(segment: []const u8) ?Restore {
    const key = " reused ";
    const at = std.mem.lastIndexOf(u8, segment, key) orelse return null;
    const line_end = std.mem.indexOfScalarPos(u8, segment, at, '\n') orelse segment.len;
    const line = segment[at + key.len .. line_end];
    var it = std.mem.tokenizeAny(u8, line, " ,;");
    const matched = std.fmt.parseInt(usize, it.next() orelse return null, 10) catch return null;
    if (!std.mem.eql(u8, it.next() orelse return null, "of")) return null;
    const total = std.fmt.parseInt(usize, it.next() orelse return null, 10) catch return null;
    const marker = "lookup and restore ";
    const m = std.mem.indexOf(u8, line, marker) orelse return null;
    var ms_it = std.mem.tokenizeScalar(u8, line[m + marker.len ..], ' ');
    const ms = std.fmt.parseFloat(f64, ms_it.next() orelse return null) catch return null;
    return .{ .matched = matched, .total = total, .ms = ms };
}

/// The kernels a log segment says the engine compiled inside a request.
pub fn parseCompiles(segment: []const u8) u32 {
    return @intCast(std.mem.count(u8, segment, "[engine] compiled inside a request"));
}

/// The speculative mode of the last `[spec-stats] mode=<m>` line of a log segment.
pub fn parseSpecMode(segment: []const u8) ?[]const u8 {
    const key = "[spec-stats] mode=";
    const at = std.mem.lastIndexOf(u8, segment, key) orelse return null;
    const rest = segment[at + key.len ..];
    var n: usize = 0;
    while (n < rest.len and std.ascii.isAlphanumeric(rest[n])) n += 1;
    return if (n == 0) null else rest[0..n];
}

// ── The report ──────────────────────────────────────────────────────────

pub const Report = struct {
    model: []const u8,
    version: []const u8,
    stamp: []const u8,
    decode_tokens: u32,
    samples: []const Sample,
    clock: gpu_clock.RunSummary = .{},
    /// Why the run stopped early; empty for a complete run.
    aborted: []const u8 = "",
    cooldown: ?box.Cooldown = null,
    /// Requests went to the scheduler in this process, not over HTTP.
    in_process: bool = false,
    energy: EnergyNote = .{},
};

fn writeThousands(w: *std.Io.Writer, v: f64) !void {
    const n: u64 = @intFromFloat(@round(@max(v, 0)));
    var buf: [24]u8 = undefined;
    const digits = std.fmt.bufPrint(&buf, "{d}", .{n}) catch unreachable;
    for (digits, 0..) |c, i| {
        if (i > 0 and (digits.len - i) % 3 == 0) try w.writeAll(",");
        try w.writeByte(c);
    }
}

fn writeRungLabel(w: *std.Io.Writer, len: usize) !void {
    try w.print("{d}k", .{len / 1024});
}

const RungRow = struct {
    len: usize,
    n: usize = 0,
    tps: [samples_per_rung]f64 = @splat(0),
    cached: [samples_per_rung]u32 = @splat(0),
    modes: [samples_per_rung][]const u8 = @splat(""),
    mhz: [samples_per_rung]f64 = @splat(0),
    pressure: [samples_per_rung]?gpu_clock.Pressure = @splat(null),
    energy: [samples_per_rung]?SampleEnergy = @splat(null),
};

/// The worst of the pressure levels, null when none was read.
fn worstPressure(levels: []const ?gpu_clock.Pressure) ?gpu_clock.Pressure {
    var worst: ?gpu_clock.Pressure = null;
    for (levels) |l| {
        const p = l orelse continue;
        if (worst == null or @backingInt(p) > @backingInt(worst.?)) worst = p;
    }
    return worst;
}

fn writeGpuCells(w: *std.Io.Writer, mhz: f64, pressure: ?gpu_clock.Pressure) !void {
    if (mhz > 0) try w.print(" {d:.0} |", .{mhz}) else try w.writeAll(" · |");
    if (pressure) |p| try w.print(" {s} |", .{gpu_clock.pressureLabel(p)}) else try w.writeAll(" · |");
}

fn armHasGpu(samples: []const Sample, arm: Arm) bool {
    for (samples) |s| if (s.arm == arm and s.gpu_pressure != null) return true;
    return false;
}

fn modeLabel(row: RungRow) []const u8 {
    const first = if (row.modes[0].len == 0) "none" else row.modes[0];
    for (row.modes[1..row.n]) |m| {
        const mm = if (m.len == 0) "none" else m;
        if (!std.mem.eql(u8, mm, first)) return "mixed";
    }
    return first;
}

fn rungRows(allocator: std.mem.Allocator, samples: []const Sample, arm: Arm) !std.ArrayList(RungRow) {
    var rows: std.ArrayList(RungRow) = .empty;
    errdefer rows.deinit(allocator);
    for (samples) |s| {
        if (s.arm != arm or s.max_tokens <= 1) continue;
        if (rows.items.len == 0 or rows.items[rows.items.len - 1].len != s.prompt_len) try rows.append(allocator, .{ .len = s.prompt_len });
        const row = &rows.items[rows.items.len - 1];
        if (row.n >= samples_per_rung) continue;
        row.tps[row.n] = s.decodeTps();
        row.cached[row.n] = s.cached_n;
        row.modes[row.n] = s.mode;
        row.mhz[row.n] = s.gpu_mhz;
        row.pressure[row.n] = s.gpu_pressure;
        row.energy[row.n] = s.energy;
        row.n += 1;
    }
    return rows;
}

// ── Energy cells ────────────────────────────────────────────────────────

fn medianOpt(vals: []const ?f64) ?f64 {
    var seen: [samples_per_rung]f64 = undefined;
    var n: usize = 0;
    for (vals) |v| if (v) |x| {
        if (n == seen.len) break;
        seen[n] = x;
        n += 1;
    };
    return if (n == 0) null else median(seen[0..n]);
}

fn cellText(buf: []u8, v: ?f64, scale: f64, comptime fmt: []const u8) []const u8 {
    const x = v orelse return "n/a";
    return std.fmt.bufPrint(buf, fmt, .{x / scale}) catch "n/a";
}

fn writePadded(w: *std.Io.Writer, text: []const u8, width: usize) !void {
    var pad = width -| text.len;
    while (pad > 0) : (pad -= 1) try w.writeByte(' ');
    try w.writeAll(text);
}

/// The three CPU cells of a phase, the ones a change is judged by: mJ, ms and millions of instructions per token.
fn writeCpuCells(w: *std.Io.Writer, mj: ?f64, ms: ?f64, instr: ?f64, md: bool) !void {
    var b: [3][32]u8 = undefined;
    const t = [3][]const u8{ cellText(&b[0], mj, 1, "{d:.2}"), cellText(&b[1], ms, 1, "{d:.3}"), cellText(&b[2], instr, 1e6, "{d:.3}") };
    for (t, [3]usize{ 8, 8, 9 }) |text, width| {
        if (md) try w.print(" {s} |", .{text}) else try writePadded(w, text, width + 1);
    }
}

/// The GPU record cells: energy per token and the mean clock over the same request.
fn writeGpuRecord(w: *std.Io.Writer, mj: ?f64, mhz: ?f64, md: bool) !void {
    var b: [2][32]u8 = undefined;
    const t = [2][]const u8{ cellText(&b[0], mj, 1, "{d:.1}"), cellText(&b[1], mhz, 1, "{d:.0}") };
    for (t, [2]usize{ 8, 5 }) |text, width| {
        if (md) try w.print(" {s} |", .{text}) else try writePadded(w, text, width + 1);
    }
}

fn prefillGpu(e: ?SampleEnergy) struct { mj: ?f64, mhz: ?f64 } {
    const x = e orelse return .{ .mj = null, .mhz = null };
    return if (x.gpu_phase == .prefill) .{ .mj = x.gpu_mj_per_token, .mhz = x.gpu_mean_mhz } else .{ .mj = null, .mhz = null };
}

/// A rung's decode energy: the median over its samples; the GPU record only from samples that were decode alone.
const DecodeEnergy = struct { mj: ?f64, ms: ?f64, instr: ?f64, gpu_mj: ?f64, gpu_mhz: ?f64 };

fn decodeEnergy(row: RungRow) DecodeEnergy {
    var mj: [samples_per_rung]?f64 = @splat(null);
    var ms = mj;
    var instr = mj;
    var gmj = mj;
    var gmhz = mj;
    for (row.energy[0..row.n], 0..) |maybe, i| {
        const e = maybe orelse continue;
        mj[i] = e.decode.cpu_mj_per_token;
        ms[i] = e.decode.cpu_ms_per_token;
        instr[i] = e.decode.instructions_per_token;
        if (e.gpu_phase == .decode) {
            gmj[i] = e.gpu_mj_per_token;
            gmhz[i] = e.gpu_mean_mhz;
        }
    }
    return .{ .mj = medianOpt(&mj), .ms = medianOpt(&ms), .instr = medianOpt(&instr), .gpu_mj = medianOpt(&gmj), .gpu_mhz = medianOpt(&gmhz) };
}

const energy_legend = "Energy per token (p = prefill, d = decode): CPU mJ, CPU ms and Minstr (millions of instructions) are this process's own work, " ++
    "cut where the prefill ends; the GPU cells are the whole machine's GPU energy over a request that is only a prefill, or a decode repeat " ++
    "(its restore and short prefill included), beside its mean GPU MHz. " ++
    "GPU energy per token rises with the GPU clock and is a record, not a quality or efficiency score.";

fn writeEnergyNotes(w: *std.Io.Writer, note: EnergyNote) !void {
    try w.writeAll(energy_legend);
    try w.writeAll("\n");
    if (note.cpu_unavailable.len > 0) try w.print("CPU energy unavailable: {s}.\n", .{note.cpu_unavailable});
    if (note.gpu_unavailable.len > 0) try w.print("GPU energy unavailable: {s}.\n", .{note.gpu_unavailable});
    if (note.clock_unavailable.len > 0) try w.print("GPU clock unavailable: {s}.\n", .{note.clock_unavailable});
    if (note.cpu_failed > 0) try w.print("CPU energy read failed on {d} of {d} requests.\n", .{ note.cpu_failed, note.requests });
    if (note.gpu_failed > 0) try w.print("GPU energy read failed on {d} of {d} requests.\n", .{ note.gpu_failed, note.requests });
    if (note.clock_failed > 0) try w.print("GPU clock read failed on {d} of {d} requests.\n", .{ note.clock_failed, note.requests });
}

fn writeDecodeCells(w: *std.Io.Writer, row: ?RungRow, gpu: bool) !void {
    const r = row orelse {
        try w.writeAll(" · | · | · | · | · |");
        if (gpu) try w.writeAll(" · | · |");
        return;
    };
    for (0..samples_per_rung) |i| {
        if (i < r.n) try w.print(" {d:.1} |", .{r.tps[i]}) else try w.writeAll(" · |");
    }
    try w.print(" {d:.1} | {s} |", .{ median(r.tps[0..r.n]), modeLabel(r) });
    if (gpu) {
        var seen: [samples_per_rung]f64 = undefined;
        var n: usize = 0;
        for (r.mhz[0..r.n]) |m| if (m > 0) {
            seen[n] = m;
            n += 1;
        };
        try writeGpuCells(w, median(seen[0..n]), worstPressure(r.pressure[0..r.n]));
    }
}

fn findRow(rows: []const RungRow, len: usize) ?RungRow {
    for (rows) |r| if (r.len == len) return r;
    return null;
}

fn writeWindows(w: *std.Io.Writer, samples: []const Sample, arm: Arm, measured: bool) !void {
    const gpu = armHasGpu(samples, arm);
    try w.print("\n## Prefill by window, {s} (tok/s)\n\n| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s |{s}{s}\n|---|---:|---:|---:|---:|---:|{s}{s}\n", .{
        @tagName(arm),
        if (gpu) " GPU MHz | Pressure |" else "",
        if (measured) " CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |" else "",
        if (gpu) "---:|---|" else "",
        if (measured) "---:|---:|---:|---:|---:|" else "",
    });
    for (samples) |s| {
        if (s.arm != arm or s.kind != .ladder) continue;
        try w.writeAll("| ");
        try writeThousands(w, @floatFromInt(s.cached_n));
        try w.writeAll(" to ");
        try writeThousands(w, @floatFromInt(s.prompt_n));
        try w.writeAll(" | ");
        try writeThousands(w, @floatFromInt(s.cached_n));
        try w.writeAll(" | ");
        try writeThousands(w, @floatFromInt(s.newTokens()));
        try w.writeAll(" | ");
        try writeThousands(w, s.prefillTps());
        try w.print(" | {d:.0} | {d:.2} |", .{ s.restore_ms, s.ttftMs() / 1000.0 });
        if (gpu) try writeGpuCells(w, s.gpu_mhz, s.gpu_pressure);
        if (measured) {
            const e = s.energy;
            const p = if (e) |x| x.prefill else Cut{};
            try writeCpuCells(w, p.cpu_mj_per_token, p.cpu_ms_per_token, p.instructions_per_token, true);
            const g = prefillGpu(e);
            try writeGpuRecord(w, g.mj, g.mhz, true);
        }
        try w.writeAll("\n");
    }
}

fn writeDecodeEnergy(w: *std.Io.Writer, name: []const u8, rows: []const RungRow) !void {
    try w.print("\nDecode energy per token, {s} arm (median of the rung's samples):\n\n| Rung | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |\n|---|---:|---:|---:|---:|---:|\n", .{name});
    for (rows) |row| {
        const d = decodeEnergy(row);
        try w.writeAll("| ");
        try writeRungLabel(w, row.len);
        try w.writeAll(" |");
        try writeCpuCells(w, d.mj, d.ms, d.instr, true);
        try writeGpuRecord(w, d.gpu_mj, d.gpu_mhz, true);
        try w.writeAll("\n");
    }
}

fn writeSummaryRows(w: *std.Io.Writer, name: []const u8, rows: []const RungRow, samples: []const Sample, arm: Arm) !void {
    try w.print("| **{s}** | Prefill |", .{name});
    for (rows) |row| {
        try w.writeAll(" ");
        for (samples) |s| if (s.arm == arm and s.kind == .ladder and s.prompt_len == row.len) try writeThousands(w, s.prefillTps());
        try w.writeAll(" |");
    }
    try w.writeAll("\n|  | Decode |");
    for (rows) |row| try w.print(" {d:.1} |", .{median(row.tps[0..row.n])});
    try w.writeAll("\n");
}

fn problemText(p: Problem) []const u8 {
    return switch (p) {
        .restore_missed => "restored fewer tokens than the previous prompt end holds",
        .no_restore_line => "no restore was reported for it, so the restore time was not taken out",
        .short_decode => "decoded fewer tokens than asked",
        .gpu_throttled => "the GPU clock or thermal pressure failed the abort rule (see the GPU columns)",
        .compiled_in_request => "the engine compiled a kernel inside it, which the load's warm should have made",
    };
}

/// The end-of-run table of an in-process bench: for each arm and decode rung, the window that ends at the rung
/// (what it restored, its prefill rate and time to first token) beside the rung's median decode and its mode.
pub fn renderTable(allocator: std.mem.Allocator, samples: []const Sample) ![]u8 {
    return renderTableNote(allocator, samples, .{});
}

pub fn renderTableNote(allocator: std.mem.Allocator, samples: []const Sample, note: EnergyNote) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    const w = &out.writer;
    try w.writeAll("arm    rung   restored  prefill tok/s  ttft s  decode tok/s  mode");
    if (note.measured) try w.writeAll("   | p:CPU mJ/t CPU ms/t Minstr/t | d:CPU mJ/t CPU ms/t Minstr/t | p:GPU mJ/t   MHz | d:GPU mJ/t   MHz");
    try w.writeAll("\n");
    for ([_]Arm{ .code, .prose }) |arm| {
        var rows = try rungRows(allocator, samples, arm);
        defer rows.deinit(allocator);
        for (rows.items) |row| {
            const ladder = for (samples) |s| {
                if (s.arm == arm and s.kind == .ladder and s.prompt_len == row.len) break s;
            } else continue;
            var rung: [16]u8 = undefined;
            var prefill: [24]u8 = undefined;
            var pw = std.Io.Writer.fixed(&prefill);
            try writeThousands(&pw, ladder.prefillTps());
            try w.print("{s:<6} {s:<5}  {d:>8}  {s:>13}  {d:>6.2}  {d:>12.1}  {s}", .{
                @tagName(arm),
                try std.fmt.bufPrint(&rung, "{d}k", .{row.len / 1024}),
                ladder.cached_n,
                pw.buffered(),
                ladder.ttftMs() / 1000.0,
                median(row.tps[0..row.n]),
                modeLabel(row),
            });
            if (note.measured) {
                const p = if (ladder.energy) |e| e.prefill else Cut{};
                const d = decodeEnergy(row);
                const g = prefillGpu(ladder.energy);
                try w.writeAll("   |");
                try writeCpuCells(w, p.cpu_mj_per_token, p.cpu_ms_per_token, p.instructions_per_token, false);
                try w.writeAll(" |");
                try writeCpuCells(w, d.mj, d.ms, d.instr, false);
                try w.writeAll(" |");
                try writeGpuRecord(w, g.mj, g.mhz, false);
                try w.writeAll(" |");
                try writeGpuRecord(w, d.gpu_mj, d.gpu_mhz, false);
            }
            try w.writeAll("\n");
        }
    }
    if (note.measured) {
        try w.writeAll("\n");
        try writeEnergyNotes(w, note);
    }
    var any = false;
    for (samples) |s| {
        const p = check(s) orelse continue;
        if (!any) try w.writeAll("\nNot a valid measurement:\n");
        any = true;
        try w.print("- {s}, {d} tokens ({s}): {s}\n", .{ @tagName(s.arm), s.prompt_len, @tagName(s.kind), problemText(p) });
    }
    return out.toOwnedSlice();
}

pub fn render(allocator: std.mem.Allocator, rep: Report) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    const w = &out.writer;

    var code = try rungRows(allocator, rep.samples, .code);
    defer code.deinit(allocator);
    var prose = try rungRows(allocator, rep.samples, .prose);
    defer prose.deinit(allocator);
    const has_prose = prose.items.len > 0;

    try w.print("# {s} bench", .{rep.model});
    if (rep.version.len > 0) try w.print(" (Sushi {s})", .{rep.version});
    try w.writeAll("\n\n");
    var lines = std.mem.splitSequence(u8, rep.stamp, "\\n");
    while (lines.next()) |l| if (l.len > 0) try w.print("{s}\n\n", .{l});
    if (rep.aborted.len > 0) try w.print("**Aborted, not a measurement:** {s}\n\n", .{rep.aborted});
    try gpu_clock.writeRunHeader(w, rep.clock);
    try w.print(
        "Protocol: {s}, greedy, `ignore_eos`, {d} decoded tokens a sample ({d} on prose). The code arm is one fixed seeded TypeScript corpus; " ++
            "the prose arm is Pride and Prejudice (public domain), where speculative acceptance is lower. " ++
            "Each arm runs in turn on the same {s}: the 4k request is cold; each later request restores the previous prompt-end point. A decode rung's samples 2 and 3 run right after its ladder request, and the first request counts. " ++
            "The server's own prefill time, the restore time (logged apart) taken out; TTFT is the request wall time minus its decode time. The server's default speculative mode stays on.",
        .{
            if (rep.in_process) "token ids submitted to the scheduler in this process" else "token ids on `/v1/completions`",
            rep.decode_tokens,
            armDecodeTokens(.prose, rep.decode_tokens),
            if (rep.in_process) "loaded model" else "server",
        },
    );
    if (rep.cooldown) |c| {
        try w.print(" The server idled {d} s between the arms (", .{c.waited_s});
        if (c.start_c) |s| try w.print("die {d:.0} C to {d:.0} C", .{ s, c.end_c orelse s }) else try w.writeAll("die not read");
        try w.writeAll(").");
    }
    try w.writeAll("\n\n");

    const code_gpu = armHasGpu(rep.samples, .code);
    const prose_gpu = armHasGpu(rep.samples, .prose);
    try w.writeAll("## Decode (tok/s)\n\n| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode |");
    if (code_gpu) try w.writeAll(" Code MHz | Code pressure |");
    if (has_prose) try w.writeAll(" Prose 1 | Prose 2 | Prose 3 | Prose median | Prose mode |");
    if (prose_gpu) try w.writeAll(" Prose MHz | Prose pressure |");
    if (has_prose) try w.writeAll(" Prose / code |");
    try w.writeAll("\n|---|---:|---:|---:|---:|---|");
    if (code_gpu) try w.writeAll("---:|---|");
    if (has_prose) try w.writeAll("---:|---:|---:|---:|---|");
    if (prose_gpu) try w.writeAll("---:|---|");
    if (has_prose) try w.writeAll("---:|");
    try w.writeAll("\n");
    for (code.items) |row| {
        try w.writeAll("| ");
        try writeRungLabel(w, row.len);
        try w.writeAll(" |");
        try writeDecodeCells(w, row, code_gpu);
        if (has_prose) {
            const p = findRow(prose.items, row.len);
            try writeDecodeCells(w, p, prose_gpu);
            const cm = median(row.tps[0..row.n]);
            if (p != null and cm > 0) try w.print(" {d:.2} |", .{median(p.?.tps[0..p.?.n]) / cm}) else try w.writeAll(" · |");
        }
        try w.writeAll("\n");
    }

    const measured = rep.energy.measured;
    try writeWindows(w, rep.samples, .code, measured);
    if (has_prose) try writeWindows(w, rep.samples, .prose, measured);
    if (measured) {
        try w.writeAll("\n## Decode energy per token\n\n");
        try writeEnergyNotes(w, rep.energy);
        try writeDecodeEnergy(w, "code", code.items);
        if (has_prose) try writeDecodeEnergy(w, "prose", prose.items);
    }

    try w.writeAll("\n## Summary rows\n\nPrefill is the window that ends at the rung; decode is the median of the samples. The code rows are the ones to compare across releases.\n\n| Sushi |  |");
    for (code.items) |row| {
        try w.writeAll(" ");
        try writeRungLabel(w, row.len);
        try w.writeAll(" |");
    }
    try w.writeAll("\n|---|---|");
    for (code.items) |_| try w.writeAll("---:|");
    try w.writeAll("\n");
    try writeSummaryRows(w, rep.model, code.items, rep.samples, .code);
    if (has_prose) {
        const pname = try std.fmt.allocPrint(allocator, "{s} (prose)", .{rep.model});
        defer allocator.free(pname);
        try writeSummaryRows(w, pname, prose.items, rep.samples, .prose);
    }

    var any = false;
    for (rep.samples) |s| {
        const p = check(s) orelse continue;
        if (!any) try w.writeAll("\n## Warnings\n\nA row with a warning is not a valid measurement.\n\n");
        any = true;
        try w.print("- {s}, {d} tokens ({s}): {s}\n", .{ @tagName(s.arm), s.prompt_len, @tagName(s.kind), problemText(p) });
    }

    var noted = false;
    for (rep.samples) |s| {
        if (!s.loop_stop or s.completion_n >= s.max_tokens) continue;
        if (!noted) try w.writeAll("\n## Notes\n\nThe server's loop stop cut a greedy repetition loop. The sample counts: its tok/s is a real decode.\n\n");
        noted = true;
        try w.print("- {s}, {d} tokens ({s}): the loop stop ended it at {d} tokens\n", .{ @tagName(s.arm), s.prompt_len, @tagName(s.kind), s.completion_n });
    }
    return out.toOwnedSlice();
}

// ── The run ─────────────────────────────────────────────────────────────

fn post(allocator: std.mem.Allocator, io: std.Io, url: []const u8, body: []const u8) ![]u8 {
    const res = try host_http_call.http_fetch(allocator, io, .{
        .method = .POST,
        .url = url,
        .payload = body,
        .content_type = "application/json",
    });
    if (res.status != 200) {
        defer res.deinit(allocator);
        log.err("sushi bench: {s} answered HTTP {d}: {s}\n", .{ url, res.status, res.body });
        return error.BenchHttpStatus;
    }
    return res.body;
}

fn get(allocator: std.mem.Allocator, io: std.Io, url: []const u8) ![]u8 {
    const res = try host_http_call.http_fetch(allocator, io, .{
        .method = .GET,
        .url = url,
    });
    if (res.status != 200) {
        res.deinit(allocator);
        return error.BenchHttpStatus;
    }
    return res.body;
}

fn readLog(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(1 << 30));
}

fn tokenizeChunk(allocator: std.mem.Allocator, io: std.Io, base: []const u8, text: []const u8, ids: *std.ArrayList(u32)) !void {
    const url = try std.fmt.allocPrint(allocator, "{s}/tokenize", .{base});
    const body = try std.json.Stringify.valueAlloc(allocator, .{ .content = text }, .{});
    const resp = try post(allocator, io, url, body);
    const parsed = try std.json.parseFromSlice(struct { tokens: []const u32 }, allocator, resp, .{ .ignore_unknown_fields = true });
    try ids.appendSlice(allocator, parsed.value.tokens);
}

fn writeFile(io: std.Io, path: []const u8, body: []const u8) !void {
    if (std.fs.path.dirname(path)) |dir| try io_util.makeDirPath(io, dir);
    var f = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    var buf: [16 * 1024]u8 = undefined;
    var fw = f.writer(io, &buf);
    try fw.interface.writeAll(body);
    try fw.interface.flush();
}

fn printOut(io: std.Io, text: []const u8) !void {
    var buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &buf);
    try w.interface.writeAll(text);
    try w.interface.flush();
}

/// One timed request. Its times are read before the energy meter takes its end readings, so those never count as
/// time to first token.
const Span = struct {
    io: std.Io,
    meter: *Meter,
    mark: Meter.Mark,
    wall: io_util.Stopwatch,
    started_ms: i64,

    const Done = struct { started_ms: i64, ended_ms: i64, wall_ms: f64, spent: Meter.End };

    fn open(io: std.Io, meter: *Meter) Span {
        const mark = meter.begin();
        return .{ .io = io, .meter = meter, .mark = mark, .wall = io_util.Stopwatch.init(io), .started_ms = io_util.nowMsMonotonic(io) };
    }

    fn close(self: *Span) Done {
        const ended_ms = io_util.nowMsMonotonic(self.io);
        const wall_ms = @as(f64, @floatFromInt(self.wall.read())) / std.time.ns_per_ms;
        const spent = self.meter.end(self.mark);
        return .{ .started_ms = self.started_ms, .ended_ms = ended_ms, .wall_ms = wall_ms, .spent = spent };
    }
};

/// One request of the plan: send the prompt, then read what the server logged for it (the restore line always
/// lands, the speculative mode only on a decode) a moment after the response.
fn runRequest(a: std.mem.Allocator, io: std.Io, url: []const u8, model: []const u8, log_path: []const u8, ids: []const u32, req: Request, arm: Arm, log_len: *usize, sampler: ?*gpu_clock.Sampler, meter: *Meter) !Sample {
    const body = try promptBody(a, model, ids[0..req.prompt_len], req.max_tokens);
    var span = Span.open(io, meter);
    const resp = try post(a, io, url, body);
    const timed = span.close();
    const started_ms = timed.started_ms;
    const ended_ms = timed.ended_ms;
    const wall_ms = timed.wall_ms;
    const spent = timed.spent;
    const c = try parseCompletion(a, resp);

    var restore: ?Restore = null;
    var mode: ?[]const u8 = null;
    var compiled: u32 = 0;
    var tries: usize = 0;
    while (tries < 20) : (tries += 1) {
        const text = try readLog(a, io, log_path);
        const seg = text[@min(log_len.*, text.len)..];
        restore = parseRestore(seg);
        mode = parseSpecMode(seg);
        compiled = parseCompiles(seg);
        if (restore != null and (mode != null or req.max_tokens <= 1)) break;
        std.Io.sleep(io, .fromMilliseconds(500), .real) catch {};
    }
    log_len.* = (try readLog(a, io, log_path)).len;

    var gpu: gpu_clock.Summary = .{};
    if (sampler) |s| {
        // The sample that covers the request's last moments is printed at the end of its interval.
        _ = s.waitPast(ended_ms, 2 * gpu_clock.interval_ms);
        gpu = try s.summarizeWindow(a, started_ms, ended_ms);
    }

    var sample: Sample = .{
        .arm = arm,
        .prompt_len = req.prompt_len,
        .kind = req.kind,
        .base = req.base,
        .tail = req.tail,
        .max_tokens = req.max_tokens,
        .prompt_n = c.prompt_n,
        .cached_n = c.cached_n,
        .completion_n = c.completion_n,
        .prompt_ms = c.prompt_ms,
        .predicted_ms = c.predicted_ms,
        .wall_ms = wall_ms,
        .restore_ms = if (restore) |r| r.ms else 0,
        .restore_logged = restore != null,
        .mode = mode orelse "",
        .gpu_mhz = gpu.mhz,
        .gpu_pressure = gpu.pressure,
        .loop_stop = c.loop_stop,
        .compiled = compiled,
    };
    sample.energy = meter.attribute(spent, sample);
    return sample;
}

fn startSampler(gpa: std.mem.Allocator, io: std.Io) ?*gpu_clock.Sampler {
    const s = gpu_clock.Sampler.start(gpa, io) catch |e| {
        log.warn("[bench] the GPU clock is not monitored: cannot read it ({s})\n", .{@errorName(e)});
        return null;
    };
    if (!s.waitFirst(5000)) {
        s.stop();
        log.warn("[bench] the GPU clock is not monitored: the clock gave no reading\n", .{});
        return null;
    }
    return s;
}

fn throttleMessage(a: std.mem.Allocator, s: Sample) ![]u8 {
    return std.fmt.allocPrint(a, "the GPU was throttled during the {s} {d}-token {s} request: median {d:.0} MHz (abort at {d:.0} MHz or under), thermal pressure {s}", .{
        @tagName(s.arm), s.prompt_len, @tagName(s.kind), s.gpu_mhz, gpu_clock.throttle_mhz, gpu_clock.pressureLabel(s.gpu_pressure orelse .nominal),
    });
}

const Backend = struct {
    ptr: *anyopaque,
    tokenizeFn: *const fn (ptr: *anyopaque, a: std.mem.Allocator, text: []const u8, ids: *std.ArrayList(u32)) anyerror!void,
    requestFn: *const fn (ptr: *anyopaque, a: std.mem.Allocator, ids: []const u32, req: Request, arm: Arm, sampler: ?*gpu_clock.Sampler, meter: *Meter) anyerror!Sample,
};

const Outcome = struct {
    samples: []const Sample,
    clock: gpu_clock.RunSummary,
    aborted: []const u8,
    cooldown: ?box.Cooldown,
    energy: EnergyNote = .{},
};

/// The arms the options select, each with its whole schedule, through one backend.
fn runArms(gpa: std.mem.Allocator, a: std.mem.Allocator, io: std.Io, opts: Options, model: []const u8, backend: Backend, in_process: bool) !Outcome {
    var samples: std.ArrayList(Sample) = .empty;
    const sampler = startSampler(gpa, io);
    defer if (sampler) |s| s.stop();
    var meter = Meter.start(gpa, io, in_process);
    defer meter.stop();
    var aborted: []const u8 = "";
    var cooldown: ?box.Cooldown = null;
    var first = true;
    const need = corpusTokens(opts.rungs);
    arms: for ([_]Arm{ .code, .prose }) |arm| {
        if (!opts.runsArm(arm)) continue;
        if (!first) {
            const c = box.cooldown(a, io);
            if (c.start_c) |t| log.info("[bench] arms cooldown: {d:.0} C -> {d:.0} C in {d} s\n", .{ t, c.end_c orelse t, c.waited_s }) else log.info("[bench] arms cooldown: {d} s (no fanctl)\n", .{c.waited_s});
            cooldown = c;
        }
        first = false;
        var ids: std.ArrayList(u32) = .empty;
        switch (arm) {
            .code => {
                var corpus = Corpus.init(corpus_seed);
                while (ids.items.len < need) try backend.tokenizeFn(backend.ptr, a, try corpus.nextChunk(a), &ids);
            },
            .prose => {
                var chunks: ProseChunks = .{ .text = prose_text };
                while (ids.items.len < need) {
                    const piece = chunks.next() orelse {
                        log.err("sushi bench: the prose corpus holds {d} tokens, short of the {d} the ladder needs\n", .{ ids.items.len, need });
                        return error.BenchProseTooShort;
                    };
                    try backend.tokenizeFn(backend.ptr, a, piece, &ids);
                }
            },
        }
        log.info("[bench] {s} corpus: {d} tokens, model {s}\n", .{ @tagName(arm), ids.items.len, model });
        const reqs = try plan(a, armDecodeTokens(arm, opts.decode_tokens), opts.rungs);
        for (reqs) |req| {
            const s = try backend.requestFn(backend.ptr, a, ids.items, req, arm, sampler, &meter);
            try samples.append(a, s);
            log.info("[bench] {s} {d} {s}: restored {d}, new {d}, prefill {d:.0} tok/s, ttft {d:.2} s, decode {d:.1} tok/s, mode {s}, gpu {d:.0} MHz {s}{s}\n", .{
                @tagName(arm),                          s.prompt_len, @tagName(s.kind),                                                      s.cached_n,                               s.newTokens(), s.prefillTps(), s.ttftMs() / 1000.0, s.decodeTps(),
                if (s.mode.len > 0) s.mode else "none", s.gpu_mhz,    if (s.gpu_pressure) |p| gpu_clock.pressureLabel(p) else "unmonitored", if (check(s) != null) " WARNING" else "",
            });
            if (check(s) == .gpu_throttled) {
                aborted = try throttleMessage(a, s);
                break :arms;
            }
        }
    }
    return .{ .samples = samples.items, .clock = if (sampler) |s| try s.summarizeAll(a) else .{}, .aborted = aborted, .cooldown = cooldown, .energy = meter.note };
}

const HttpBackend = struct {
    io: std.Io,
    base: []const u8,
    url: []const u8,
    model: []const u8,
    log_path: []const u8,
    log_len: usize,

    fn tokenize(ptr: *anyopaque, a: std.mem.Allocator, text: []const u8, ids: *std.ArrayList(u32)) anyerror!void {
        const self: *HttpBackend = @ptrCast(@alignCast(ptr));
        try tokenizeChunk(a, self.io, self.base, text, ids);
    }

    fn request(ptr: *anyopaque, a: std.mem.Allocator, ids: []const u32, req: Request, arm: Arm, sampler: ?*gpu_clock.Sampler, meter: *Meter) anyerror!Sample {
        const self: *HttpBackend = @ptrCast(@alignCast(ptr));
        return runRequest(a, self.io, self.url, self.model, self.log_path, ids, req, arm, &self.log_len, sampler, meter);
    }

    fn backend(self: *HttpBackend) Backend {
        return .{ .ptr = self, .tokenizeFn = tokenize, .requestFn = request };
    }
};

/// A request through `completions.completeIds`: the scheduler's own timings, the restore time and the
/// speculative mode read off the slot instead of the server's log.
const LocalBackend = struct {
    io: std.Io,
    lm: *LoadedModel,

    fn tokenize(ptr: *anyopaque, a: std.mem.Allocator, text: []const u8, ids: *std.ArrayList(u32)) anyerror!void {
        const self: *LocalBackend = @ptrCast(@alignCast(ptr));
        const piece = try self.lm.tokenizer.?.encodeRequest(a, text);
        defer a.free(piece);
        try ids.appendSlice(a, piece);
    }

    fn request(ptr: *anyopaque, a: std.mem.Allocator, ids: []const u32, req: Request, arm: Arm, sampler: ?*gpu_clock.Sampler, meter: *Meter) anyerror!Sample {
        const self: *LocalBackend = @ptrCast(@alignCast(ptr));
        var span = Span.open(self.io, meter);
        const late = mlx.engine.latePipelines();
        const r = server_api_infer_call.completeIds(a, self.lm, ids[0..req.prompt_len], req.max_tokens) catch |err| {
            log.err("sushi bench: the {s} {d}-token request failed: {s}\n", .{ @tagName(arm), req.prompt_len, @errorName(err) });
            if (err == error.PromptExceedsContext) log.err("sushi bench: the context is shorter than the ladder: pass --ctx-size, or fewer rungs\n", .{});
            return err;
        };
        const timed = span.close();
        const started_ms = timed.started_ms;
        const ended_ms = timed.ended_ms;
        const wall_ms = timed.wall_ms;
        const spent = timed.spent;
        defer r.deinit(a);

        var gpu: gpu_clock.Summary = .{};
        if (sampler) |s| {
            _ = s.waitPast(ended_ms, 2 * gpu_clock.interval_ms);
            gpu = try s.summarizeWindow(a, started_ms, ended_ms);
        }
        var sample: Sample = .{
            .arm = arm,
            .prompt_len = req.prompt_len,
            .kind = req.kind,
            .base = req.base,
            .tail = req.tail,
            .max_tokens = req.max_tokens,
            .prompt_n = r.prompt_tokens,
            .cached_n = r.cached_tokens,
            .completion_n = r.completion_tokens,
            .prompt_ms = nsToMs(r.prefill_ns),
            .predicted_ms = nsToMs(r.decode_ns),
            .wall_ms = wall_ms,
            .restore_ms = nsToMs(r.restore_ns orelse 0),
            .restore_logged = r.restore_ns != null,
            .mode = if (r.spec_mode == .none) "" else @tagName(r.spec_mode),
            .gpu_mhz = gpu.mhz,
            .gpu_pressure = gpu.pressure,
            .loop_stop = std.mem.eql(u8, r.finish_reason, "stop") and if (r.finish_details) |d| std.mem.eql(u8, d, "repetition_loop") else false,
            .compiled = @intCast(mlx.engine.latePipelines() - late),
        };
        sample.energy = meter.attribute(spent, sample);
        return sample;
    }

    fn backend(self: *LocalBackend) Backend {
        return .{ .ptr = self, .tokenizeFn = tokenize, .requestFn = request };
    }
};

fn nsToMs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / std.time.ns_per_ms;
}

fn rawJson(a: std.mem.Allocator, opts: Options, model: []const u8, url: ?[]const u8, out: Outcome) ![]u8 {
    return std.json.Stringify.valueAlloc(a, .{
        .model = model,
        .url = url,
        .decode_tokens = opts.decode_tokens,
        .rungs = opts.rungs,
        .arms = @tagName(opts.arms),
        .corpus_seed = corpus_seed,
        .stamp = opts.stamp,
        .aborted = out.aborted,
        .energy = out.energy,
        .samples = out.samples,
    }, .{ .whitespace = .indent_2 });
}

pub const Launch = union(enum) { done, in_process: *InProcess };

/// Parses the arguments. `--url` mode is the HTTP client and runs here to its end; `--model` mode hands back the
/// run, which main starts through the serve path.
pub fn start(gpa: std.mem.Allocator, io: std.Io, args: []const []const u8) !Launch {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    var keep_arena = false;
    defer if (!keep_arena) arena_state.deinit();
    const opts = parseArgs(arena_state.allocator(), args) catch |err| {
        log.err("sushi bench: {s}{s}{s}\n\n{s}", .{ rejected_flag, if (rejected_flag.len > 0) ": " else "", cli_error.describe(err), USAGE });
        std.process.exit(1);
    };
    if (opts.help) {
        try printOut(io, USAGE);
        return .done;
    }
    if (opts.inProcess()) {
        keep_arena = true;
        const run = try gpa.create(InProcess);
        run.* = .{ .gpa = gpa, .io = io, .arena = arena_state, .opts = opts };
        return .{ .in_process = run };
    }
    try runClient(gpa, arena_state.allocator(), io, opts);
    return .done;
}

fn runClient(gpa: std.mem.Allocator, a: std.mem.Allocator, io: std.Io, opts: Options) !void {
    const base = try std.fmt.allocPrint(a, "http://{s}", .{opts.url});

    _ = get(a, io, try std.fmt.allocPrint(a, "{s}/health", .{base})) catch {
        log.err("sushi bench: no server answers at {s}\n", .{base});
        return error.BenchServerDown;
    };
    var model = opts.model;
    if (model.len == 0) {
        const body = try get(a, io, try std.fmt.allocPrint(a, "{s}/v1/models", .{base}));
        const parsed = try std.json.parseFromSlice(struct { data: []const struct { id: []const u8 } }, a, body, .{ .ignore_unknown_fields = true });
        if (parsed.value.data.len == 0) return error.BenchNoModel;
        model = parsed.value.data[0].id;
    }

    var http: HttpBackend = .{
        .io = io,
        .base = base,
        .url = try std.fmt.allocPrint(a, "{s}/v1/completions", .{base}),
        .model = model,
        .log_path = opts.log_path,
        .log_len = (try readLog(a, io, opts.log_path)).len,
    };
    const out = try runArms(gpa, a, io, opts, model, http.backend(), false);

    const rep: Report = .{
        .model = model,
        .version = opts.version,
        .stamp = opts.stamp,
        .decode_tokens = opts.decode_tokens,
        .samples = out.samples,
        .clock = out.clock,
        .aborted = out.aborted,
        .cooldown = out.cooldown,
        .energy = out.energy,
    };
    try writeFile(io, try std.fs.path.join(a, &.{ opts.out_dir, "bench.json" }), try rawJson(a, opts, model, opts.url, out));
    const md = try render(a, rep);
    try printOut(io, md);
    if (out.aborted.len > 0) {
        // The partial report stays in the run directory: a docs/bench report is a finished measurement.
        try writeFile(io, try std.fs.path.join(a, &.{ opts.out_dir, "bench-aborted.md" }), md);
        log.err("sushi bench: aborted, {s}\n", .{out.aborted});
        return error.BenchGpuThrottled;
    }
    if (opts.report.len > 0) try writeFile(io, opts.report, md);
    for (out.samples) |s| if (check(s) != null) return error.BenchInvalidSamples;
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

/// `sushi bench --model`: the serve path loads the model and, with no listener, starts `embeddedClient`,
/// which runs the bench against the scheduler and ends the run.
pub const InProcess = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    arena: std.heap.ArenaAllocator,
    opts: Options,
    out_dir: []const u8 = "",
    cache_dir: []const u8 = "",
    err: ?anyerror = null,
    err_name_buf: [128]u8 = @splat(0),
    err_name_len: usize = 0,

    fn recordErr(self: *InProcess, err: anyerror) void {
        self.err = err;
        const name = err_name.format(err);
        const n = @min(name.len, self.err_name_buf.len);
        @memcpy(self.err_name_buf[0..n], name[0..n]);
        self.err_name_len = n;
    }

    pub fn checkErr(self: *const InProcess) anyerror!void {
        const err = self.err orelse return;
        if (err == error.EngineFailed and self.err_name_len > 0) {
            err_name.setLast(self.err_name_buf[0..self.err_name_len]);
        }
        return err;
    }

    /// The directory the run's files go to: `--out`, else a fresh `~/.sushi/runs/bench-<UTC timestamp>/`.
    /// The prefix cache lives beside them as a private directory, removed at the end unless `--out` named the run.
    pub fn prepare(self: *InProcess) !void {
        const a = self.arena.allocator();
        self.out_dir = if (self.opts.out_dir.len > 0) self.opts.out_dir else blk: {
            const home = std.c.getenv("HOME") orelse return error.NoHome;
            break :blk try std.fmt.allocPrint(a, "{s}/.sushi/runs/bench-{s}", .{ std.mem.span(home), stampName(std.Io.Timestamp.now(self.io, .real).toSeconds()) });
        };
        const rel = try std.fs.path.join(a, &.{ self.out_dir, "cache" });
        std.Io.Dir.cwd().deleteTree(self.io, rel) catch {};
        try io_util.makeDirPath(self.io, rel);
        const abs = try std.Io.Dir.cwd().realPathFileAlloc(self.io, rel, a);
        self.cache_dir = abs;
        if (setenv("SUSHI_PREFIX_CACHE_DIR", abs.ptr, 1) != 0) return error.SetenvFailed;
    }

    /// The server log of the run, unless `--log-file` says otherwise.
    pub fn logPath(self: *InProcess) ![]const u8 {
        return std.fs.path.join(self.arena.allocator(), &.{ self.out_dir, "server.log" });
    }

    /// The serve parser's argv: the program name, `--serve` (one model, no discovery), then what the bench left.
    pub fn argv(self: *InProcess, prog: []const u8) ![]const []const u8 {
        const a = self.arena.allocator();
        var list: std.ArrayList([]const u8) = .empty;
        try list.appendSlice(a, &.{ prog, "--serve" });
        try list.appendSlice(a, self.opts.serve_args);
        return list.items;
    }

    pub fn finish(self: *InProcess) void {
        if (self.cache_dir.len > 0 and self.opts.out_dir.len == 0) std.Io.Dir.cwd().deleteTree(self.io, self.cache_dir) catch {};
        self.arena.deinit();
        self.gpa.destroy(self);
    }
};

var current: ?*InProcess = null;

pub fn setCurrent(run: *InProcess) void {
    current = run;
}

pub fn embeddedClient() anyerror!std.Thread {
    return std.Thread.spawn(.{}, inProcessMain, .{current.?});
}

fn inProcessMain(run: *InProcess) void {
    defer server_state.requestShutdown();
    runLocal(run) catch |err| {
        run.recordErr(err);
    };
}

fn runLocal(run: *InProcess) !void {
    const a = run.arena.allocator();
    const io = run.io;
    const sch = server_state.shared().global_scheduler orelse return error.BenchNoScheduler;
    const lm = try sch.ensureLoaded("", null);
    defer sch.release(lm);
    var local: LocalBackend = .{ .io = io, .lm = lm };
    const out = try runArms(run.gpa, a, io, run.opts, lm.id, local.backend(), true);

    const rep: Report = .{
        .model = lm.id,
        .version = run.opts.version,
        .stamp = run.opts.stamp,
        .decode_tokens = run.opts.decode_tokens,
        .samples = out.samples,
        .clock = out.clock,
        .aborted = out.aborted,
        .cooldown = out.cooldown,
        .in_process = true,
        .energy = out.energy,
    };
    try writeFile(io, try std.fs.path.join(a, &.{ run.out_dir, "bench.json" }), try rawJson(a, run.opts, lm.id, null, out));
    try printOut(io, try renderTableNote(a, out.samples, out.energy));
    if (out.aborted.len > 0) {
        try writeFile(io, try std.fs.path.join(a, &.{ run.out_dir, "bench-aborted.md" }), try render(a, rep));
        log.err("sushi bench: aborted, {s}\n", .{out.aborted});
        return error.BenchGpuThrottled;
    }
    if (run.opts.report.len > 0) try writeFile(io, run.opts.report, try render(a, rep));
    for (out.samples) |s| if (check(s) != null) return error.BenchInvalidSamples;
}

/// `YYYYMMDD-HHMMSS` in UTC.
fn stampName(epoch_s: i64) [15]u8 {
    const es: std.time.epoch.EpochSeconds = .{ .secs = @intCast(epoch_s) };
    const day = es.getEpochDay().calculateYearDay();
    const md = day.calculateMonthDay();
    const ds = es.getDaySeconds();
    var buf: [15]u8 = undefined;
    _ = std.fmt.bufPrint(&buf, "{d:0>4}{d:0>2}{d:0>2}-{d:0>2}{d:0>2}{d:0>2}", .{
        day.year, md.month.numeric(), md.day_index + 1, ds.getHoursIntoDay(), ds.getMinutesIntoHour(), ds.getSecondsIntoMinute(),
    }) catch unreachable;
    return buf;
}

// ── Tests ───────────────────────────────────────────────────────────────

fn parseTest(args: []const []const u8) !Options {
    return parseArgs(std.heap.page_allocator, args);
}

test "bench args: url mode needs --out and --log, takes every report flag, and refuses the rest" {
    const o = try parseTest(&.{ "--out", "/tmp/o", "--log", "/tmp/l", "--tokens", "256", "--url", "127.0.0.1:9", "--version", "1.4.0" });
    try testing.expect(!o.inProcess());
    try testing.expectEqual(@as(u32, 256), o.decode_tokens);
    try testing.expectEqualStrings("127.0.0.1:9", o.url);
    try testing.expectEqual(@as(usize, default_rungs.len), o.rungs.len);
    try testing.expectEqual(ArmSelect.both, o.arms);
    const bare = try parseTest(&.{ "--out", "o", "--log", "l" });
    try testing.expectEqual(@as(u32, 256), bare.decode_tokens);
    try testing.expectEqualStrings(default_url, bare.url);
    try testing.expect(!bare.inProcess());
    // A model id beside --url is the id to send, not a pack to load.
    try testing.expect(!(try parseTest(&.{ "--url", "h:1", "--model", "id", "--out", "o", "--log", "l" })).inProcess());
    try expectError(error.UnknownArgument, parseTest(&.{ "--out", "o", "--log", "l", "--fast" }));
    try expectError(error.UnknownArgument, parseTest(&.{ "--out", "o", "--log", "l", "--decode-tokens", "8" }));
    try expectError(error.MissingValue, parseTest(&.{ "--out", "o", "--log" }));
    try expectError(error.BadValue, parseTest(&.{ "--out", "o", "--log", "l", "--tokens", "1" }));
    try expectError(error.BadValue, parseTest(&.{ "--out", "o", "--log", "l", "--tokens", "x" }));
    try expectError(error.BadValue, parseTest(&.{ "--out", "o", "--log", "l", "--url", "http://h:1" }));
    try expectError(error.MissingRequired, parseTest(&.{ "--url", "h:1" }));
    try expectError(error.MissingRequired, parseTest(&.{ "--url", "h:1", "--out", "o" }));
    try testing.expect((try parseTest(&.{"--help"})).help);
}

test "bench args: --model alone loads in this process, leaves --out optional and hands the serve flags on in order" {
    const o = try parseTest(&.{ "--model", "/m/pack", "--rungs", "4k", "--ssd-budget-gb", "48", "--tokens", "64", "--no-mtp", "--code-only" });
    try testing.expect(o.inProcess());
    try testing.expectEqualStrings("", o.out_dir);
    try testing.expectEqual(@as(u32, 64), o.decode_tokens);
    try testing.expectEqual(ArmSelect.code_only, o.arms);
    try testing.expectEqualSlices(usize, &.{4096}, o.rungs);
    const want = [_][]const u8{ "--model", "/m/pack", "--ssd-budget-gb", "48", "--no-mtp" };
    try testing.expectEqual(want.len, o.serve_args.len);
    for (want, o.serve_args) |w, got| try testing.expectEqualStrings(w, got);
    const out = try parseTest(&.{ "--out", "/r/x", "--model", "/m/pack" });
    try testing.expectEqualStrings("/r/x", out.out_dir);
    const mem_budget = try parseTest(&.{ "--model", "/m/pack", "--rungs", "4k", "--memory-budget-gb", "45.5", "--no-mtp" });
    const want_mem = [_][]const u8{ "--model", "/m/pack", "--memory-budget-gb", "45.5", "--no-mtp" };
    try testing.expectEqual(want_mem.len, mem_budget.serve_args.len);
    for (want_mem, mem_budget.serve_args) |w, got| try testing.expectEqualStrings(w, got);

    const dual_budget = try parseTest(&.{ "--model", "/m/pack", "--rungs", "4k", "--memory-budget-gb", "53", "--weight-budget-gb", "40.5", "--no-mtp" });
    const want_dual = [_][]const u8{ "--model", "/m/pack", "--memory-budget-gb", "53", "--weight-budget-gb", "40.5", "--no-mtp" };
    try testing.expectEqual(want_dual.len, dual_budget.serve_args.len);
    for (want_dual, dual_budget.serve_args) |w, got| try testing.expectEqualStrings(w, got);
    // The server's log is a client-mode input.
    try expectError(error.ConflictingFlags, parseTest(&.{ "--model", "/m/pack", "--log", "l" }));
    try testing.expect((try parseTest(&.{ "--model", "/m/pack", "--help" })).help);
}

test "bench args: --rungs takes a k suffix, sorts, and refuses a rung the ladder cannot land on" {
    const a = std.heap.page_allocator;
    try testing.expectEqualSlices(usize, &.{ 4096, 16384 }, try parseRungs(a, "4k,16k"));
    try testing.expectEqualSlices(usize, &.{8192}, try parseRungs(a, "8192"));
    try testing.expectEqualSlices(usize, &.{ 4096, 131072 }, try parseRungs(a, "128K,4k"));
    try testing.expectEqualSlices(usize, &.{ 8192, 24576 }, try parseRungs(a, "24k,8k,24576"));
    for ([_][]const u8{ "", "4k,", "x", "0", "2k", "5k", "12k", "136k", "131073", "4096k", "k", "-4k" }) |bad| {
        try expectError(error.BadValue, parseRungs(a, bad));
    }
    try expectError(error.BadValue, parseTest(&.{ "--model", "m", "--rungs", "6k" }));
    try expectError(error.MissingValue, parseTest(&.{ "--model", "m", "--rungs" }));
}

test "bench args: the report's version is this binary's unless --version names another, and --version needs no value" {
    const own = version_mod.current();
    try testing.expectEqualStrings(own, (try parseTest(&.{ "--model", "m" })).version);
    try testing.expectEqualStrings("9.9.9", (try parseTest(&.{ "--model", "m", "--version", "9.9.9" })).version);
    try testing.expectEqualStrings(own, (try parseTest(&.{ "--model", "m", "--version" })).version);
    // A flag after a bare --version is that flag, not the version.
    const o = try parseTest(&.{ "--model", "m", "--version", "--rungs", "4k" });
    try testing.expectEqualStrings(own, o.version);
    try testing.expectEqualSlices(usize, &.{4096}, o.rungs);
    const client = try parseTest(&.{ "--version", "--out", "o", "--log", "l" });
    try testing.expectEqualStrings(own, client.version);
    try testing.expectEqualStrings("o", client.out_dir);
}

test "bench args: the two arm flags exclude each other, and an arm flag picks its arm" {
    const code = try parseTest(&.{ "--model", "m", "--code-only" });
    try testing.expect(code.runsArm(.code) and !code.runsArm(.prose));
    const prose = try parseTest(&.{ "--model", "m", "--prose-only" });
    try testing.expect(!prose.runsArm(.code) and prose.runsArm(.prose));
    const both = try parseTest(&.{ "--model", "m" });
    try testing.expect(both.runsArm(.code) and both.runsArm(.prose));
    try expectError(error.ConflictingFlags, parseTest(&.{ "--model", "m", "--code-only", "--prose-only" }));
    try expectError(error.ConflictingFlags, parseTest(&.{ "--out", "o", "--log", "l", "--prose-only", "--code-only" }));
    try testing.expect((try parseTest(&.{ "--out", "o", "--log", "l", "--prose-only" })).runsArm(.prose));
}

test "bench: --help lists every flag the parser accepts" {
    for (value_flags) |f| try testing.expect(std.mem.indexOf(u8, USAGE, f) != null);
    for ([_][]const u8{ "--code-only", "--prose-only", "--rungs", "--tokens", "--help" }) |f| try testing.expect(std.mem.indexOf(u8, USAGE, f) != null);
    try testing.expect(std.mem.indexOf(u8, USAGE, "--decode-tokens") == null);
}

test "bench corpus: the same seed gives the same bytes, a chunk is whole modules" {
    const a = testing.allocator;
    var c1 = Corpus.init(corpus_seed);
    var c2 = Corpus.init(corpus_seed);
    var c3 = Corpus.init(corpus_seed + 1);
    const x = try c1.nextChunk(a);
    defer a.free(x);
    const y = try c2.nextChunk(a);
    defer a.free(y);
    const z = try c3.nextChunk(a);
    defer a.free(z);
    try testing.expectEqualStrings(x, y);
    try testing.expect(!std.mem.eql(u8, x, z));
    try testing.expect(x.len >= 24 * 1024 and x.len < 40 * 1024);
    try testing.expect(std.mem.indexOf(u8, x, "export class") != null);
    try testing.expect(std.mem.endsWith(u8, x, "\n\n"));
    const next = try c1.nextChunk(a);
    defer a.free(next);
    try testing.expect(!std.mem.eql(u8, x, next));
}

test "bench plan: the default ladder is a cold 4k, 16 windows, two repeats after each of the six decode rungs" {
    const reqs = try plan(testing.allocator, 512, &default_rungs);
    defer testing.allocator.free(reqs);
    try testing.expectEqual(@as(usize, 1 + 16 + 6 * 2), reqs.len);
    try testing.expectEqual(@as(usize, 4096), reqs[0].prompt_len);
    try testing.expectEqual(@as(usize, 0), reqs[0].base);
    try testing.expectEqual(@as(u32, 512), reqs[0].max_tokens);
    // The 4k repeats come before the first window, which restores the 4k request's point.
    try testing.expectEqual(Kind.repeat, reqs[1].kind);
    try testing.expectEqual(@as(usize, 4096), reqs[2].base);
    try testing.expectEqual(@as(usize, 8192), reqs[3].prompt_len);
    try testing.expectEqual(@as(usize, 4096), reqs[3].base);
    // A non-rung window decodes one token and restores the window before it.
    const w3 = for (reqs) |r| {
        if (r.prompt_len == 3 * window) break r;
    } else unreachable;
    try testing.expectEqual(@as(u32, 1), w3.max_tokens);
    try testing.expectEqual(2 * window, w3.base);
    const last = reqs[reqs.len - 1];
    try testing.expectEqual(@as(usize, 131072), last.prompt_len);
    try testing.expectEqual(Kind.repeat, last.kind);
    var ladder: usize = 0;
    for (reqs) |r| {
        if (r.kind == .ladder) ladder += 1;
        try testing.expect(r.prompt_len <= max_rung);
    }
    try testing.expectEqual(@as(usize, 1 + 16), ladder);
}

test "bench plan: the ladder ends at the largest listed rung and decodes only at the listed ones" {
    const a = testing.allocator;
    const reqs = try plan(a, 8, &.{ 4096, 24576 });
    defer a.free(reqs);
    // 4k with its two repeats, windows 8192 and 16384 (one token each), 24k with its two repeats.
    try testing.expectEqual(@as(usize, 3 + 2 + 3), reqs.len);
    const want = [_]struct { len: usize, tokens: u32, base: usize }{
        .{ .len = 4096, .tokens = 8, .base = 0 },
        .{ .len = 4096, .tokens = 8, .base = 4096 },
        .{ .len = 4096, .tokens = 8, .base = 4096 },
        .{ .len = 8192, .tokens = 1, .base = 4096 },
        .{ .len = 16384, .tokens = 1, .base = 8192 },
        .{ .len = 24576, .tokens = 8, .base = 16384 },
        .{ .len = 24576, .tokens = 8, .base = 24576 },
        .{ .len = 24576, .tokens = 8, .base = 24576 },
    };
    for (want, reqs) |w, r| {
        try testing.expectEqual(w.len, r.prompt_len);
        try testing.expectEqual(w.tokens, r.max_tokens);
        try testing.expectEqual(w.base, r.base);
    }
    try testing.expectEqual(Kind.ladder, reqs[5].kind);
    try testing.expectEqual(Kind.repeat, reqs[6].kind);
}

test "bench plan: a lone 4k rung is one cold request and its two repeats, a lone big rung walks the whole ladder to it" {
    const a = testing.allocator;
    const one = try plan(a, 8, &.{4096});
    defer a.free(one);
    try testing.expectEqual(@as(usize, 3), one.len);
    for (one) |r| try testing.expectEqual(@as(usize, 4096), r.prompt_len);
    const big = try plan(a, 8, &.{32768});
    defer a.free(big);
    // 4k, then 8k 16k 24k 32k: five ladder requests, decoded only at the end.
    try testing.expectEqual(@as(usize, 5 + 2), big.len);
    for (big[0..4]) |r| try testing.expectEqual(@as(u32, 1), r.max_tokens);
    try testing.expectEqual(@as(u32, 8), big[4].max_tokens);
    try testing.expectEqual(@as(usize, 32768), big[big.len - 1].prompt_len);
}

test "bench corpus: it holds the largest rung and a margin, the full ladder's 132,000 tokens as before" {
    try testing.expectEqual(@as(usize, 132_000), corpusTokens(&default_rungs));
    try testing.expectEqual(@as(usize, 4096 + 928), corpusTokens(&.{4096}));
    try testing.expectEqual(@as(usize, 16384 + 928), corpusTokens(&.{ 4096, 16384 }));
}

test "bench table: one row a decode rung with the window that ends at it, the decode median and the mode" {
    const a = testing.allocator;
    const mk = struct {
        fn s(arm: Arm, len: usize, kind: Kind, base: usize, max: u32, cached: u32, prompt_ms: f64, decode_ms: f64, mode: []const u8) Sample {
            return .{ .arm = arm, .prompt_len = len, .kind = kind, .base = base, .max_tokens = max, .prompt_n = @intCast(len), .cached_n = cached, .completion_n = if (max > 1) 512 else 1, .prompt_ms = prompt_ms, .predicted_ms = decode_ms, .wall_ms = prompt_ms + decode_ms, .restore_ms = 0, .restore_logged = true, .mode = mode };
        }
    }.s;
    const samples = [_]Sample{
        mk(.code, 4096, .ladder, 0, 512, 0, 2000, 10_000, "dspark"),
        mk(.code, 4096, .repeat, 4096, 512, 4065, 40, 8_000, "dspark"),
        mk(.code, 4096, .repeat, 4096, 512, 4065, 40, 16_000, "dspark"),
        mk(.code, 8192, .ladder, 4096, 1, 4065, 3000, 50, ""),
        mk(.prose, 4096, .ladder, 0, 512, 0, 4000, 20_000, "mtp"),
        mk(.prose, 4096, .repeat, 4096, 512, 4065, 40, 20_000, "mtp"),
        mk(.prose, 4096, .repeat, 4096, 512, 4065, 40, 20_000, "none"),
    };
    const t = try renderTable(a, &samples);
    defer a.free(t);
    var lines = std.mem.splitScalar(u8, t, '\n');
    const head = lines.next().?;
    for ([_][]const u8{ "arm", "rung", "restored", "prefill tok/s", "ttft s", "decode tok/s", "mode" }) |col| try testing.expect(std.mem.indexOf(u8, head, col) != null);
    // 4096 new tokens in 2.0 s is 2,048 tok/s; 512 tokens in 10 s, 8 s, 16 s is a 51.2 tok/s median.
    const code4 = lines.next().?;
    try testing.expect(std.mem.indexOf(u8, code4, "code") != null);
    try testing.expect(std.mem.indexOf(u8, code4, "4k") != null);
    try testing.expect(std.mem.indexOf(u8, code4, "2,048") != null);
    try testing.expect(std.mem.indexOf(u8, code4, "51.2") != null);
    try testing.expect(std.mem.indexOf(u8, code4, "dspark") != null);
    // The 8k window decodes one token, so it has no decode row; the prose arm follows.
    const prose4 = lines.next().?;
    try testing.expect(std.mem.indexOf(u8, prose4, "prose") != null);
    try testing.expect(std.mem.indexOf(u8, prose4, "25.6") != null);
    try testing.expect(std.mem.indexOf(u8, prose4, "mixed") != null);
    try testing.expectEqualStrings("", lines.next().?);
    try testing.expect(lines.next() == null);
}

test "bench samples: a restore may run past the previous prompt end by the tokens that request generated, and no further" {
    var s: Sample = .{
        .prompt_len = 32768,
        .kind = .ladder,
        .base = 24576,
        .tail = 1,
        .max_tokens = 1,
        .prompt_n = 32768,
        .cached_n = 24577,
        .completion_n = 1,
        .prompt_ms = 5000,
        .predicted_ms = 50,
        .wall_ms = 5100,
        .restore_ms = 1000,
        .restore_logged = true,
        .mode = "",
    };
    try testing.expect(check(s) == null);
    s.cached_n = 24578;
    try testing.expectEqual(Problem.restore_missed, check(s).?);
}

test "bench samples: the prefill rate is the new tokens over the server's prefill time, which holds no restore, and a missed restore is flagged" {
    var s: Sample = .{
        .prompt_len = 16384,
        .kind = .ladder,
        .base = 8192,
        .max_tokens = 1,
        .prompt_n = 16384,
        .cached_n = 8161,
        .completion_n = 1,
        .prompt_ms = 4000,
        .predicted_ms = 50,
        .wall_ms = 5100,
        .restore_ms = 1000,
        .restore_logged = true,
        .mode = "",
    };
    try testing.expectEqual(@as(u32, 8223), s.newTokens());
    try testing.expectApproxEqAbs(@as(f64, 2055.75), s.prefillTps(), 0.01);
    try testing.expectApproxEqAbs(@as(f64, 5050), s.ttftMs(), 0.01);
    try testing.expect(check(s) == null);
    s.cached_n = 4000;
    try testing.expectEqual(Problem.restore_missed, check(s).?);
    s.cached_n = 8161;
    s.restore_logged = false;
    try testing.expectEqual(Problem.no_restore_line, check(s).?);
    s.restore_logged = true;
    s.max_tokens = 512;
    try testing.expectEqual(Problem.short_decode, check(s).?);
    s.loop_stop = true;
    try testing.expect(check(s) == null);
    s.loop_stop = false;
    s.max_tokens = 1;
    s.base = 0;
    try testing.expectEqual(Problem.restore_missed, check(s).?);
    s.base = 8192;
    try testing.expect(check(s) == null);
    s.compiled = 2;
    try testing.expectEqual(Problem.compiled_in_request, check(s).?);
}

test "bench log: the kernels a request compiled are counted off its log segment" {
    try testing.expectEqual(@as(u32, 0), parseCompiles("[engine] compiled sushi_take\n  <- 4096+256 tokens\n"));
    try testing.expectEqual(@as(u32, 2), parseCompiles("x\n[engine] compiled inside a request (9 ms): a\n[spec-stats] mode=dspark\n[engine] compiled inside a request (118 ms): b\n"));
}

test "bench median: odd, even and empty" {
    try testing.expectEqual(@as(f64, 3), median(&.{ 5, 1, 3 }));
    try testing.expectEqual(@as(f64, 2.5), median(&.{ 4, 1 }));
    try testing.expectEqual(@as(f64, 0), median(&.{}));
}

test "bench wire: a prompt body is valid JSON with greedy ignore_eos token ids" {
    const a = testing.allocator;
    const body = try promptBody(a, "m\"x", &.{ 1, 22, 333 }, 512);
    defer a.free(body);
    const p = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer p.deinit();
    const o = p.value.object;
    try testing.expectEqualStrings("m\"x", o.get("model").?.string);
    try testing.expectEqual(@as(i64, 512), o.get("max_tokens").?.integer);
    try testing.expect(o.get("ignore_eos").?.bool);
    try testing.expectEqual(@as(usize, 3), o.get("prompt").?.array.items.len);
    const bare = try promptBody(a, "", &.{7}, 1);
    defer a.free(bare);
    try testing.expect(std.mem.indexOf(u8, bare, "\"model\"") == null);
}

test "bench wire: a completion's timings, and a reply without them is refused" {
    const a = testing.allocator;
    const c = try parseCompletion(a, "{\"usage\":{},\"timings\":{\"prompt_n\":8223,\"cached_n\":31,\"prompt_ms\":4000.5,\"predicted_n\":512,\"predicted_ms\":8000.0,\"tokenize_ms\":1.0}}");
    try testing.expectEqual(@as(u32, 8223), c.prompt_n);
    try testing.expectEqual(@as(u32, 31), c.cached_n);
    try testing.expectEqual(@as(u32, 512), c.completion_n);
    try testing.expectApproxEqAbs(@as(f64, 4000.5), c.prompt_ms, 0.001);
    try expectError(error.NoTimings, parseCompletion(a, "{\"usage\":{}}"));
    try testing.expect(!c.loop_stop);
}

test "bench plan: the prose arm decodes at most 128 tokens a sample, the code arm what was asked" {
    try testing.expectEqual(@as(u32, 256), armDecodeTokens(.code, 256));
    try testing.expectEqual(@as(u32, 128), armDecodeTokens(.prose, 256));
    try testing.expectEqual(@as(u32, 64), armDecodeTokens(.prose, 64));
}

test "bench wire: a loop stop is read from the choice's finish_details" {
    const a = testing.allocator;
    const timings = "\"timings\":{\"prompt_n\":8223,\"cached_n\":31,\"prompt_ms\":4000.5,\"predicted_n\":390,\"predicted_ms\":6000.0}";
    const loop = try parseCompletion(a, "{\"choices\":[{\"index\":0,\"text\":\"x\",\"finish_reason\":\"stop\",\"finish_details\":{\"type\":\"repetition_loop\"}}]," ++ timings ++ "}");
    try testing.expect(loop.loop_stop);
    try testing.expectEqual(@as(u32, 390), loop.completion_n);
    const plain = try parseCompletion(a, "{\"choices\":[{\"index\":0,\"text\":\"x\",\"finish_reason\":\"stop\"}]," ++ timings ++ "}");
    try testing.expect(!plain.loop_stop);
}

test "bench log: the restore line the scheduler writes and the last spec mode parse back" {
    const prefix_cache = @import("prefix_cache_client.zig");
    var buf: [192]u8 = undefined;
    const line = try prefix_cache.restoreLogLine(&buf, "[prefix]", 8161, 16384, "SSD", 42);
    const seg = try std.fmt.allocPrint(testing.allocator, "noise\n{s}\n  [spec-stats] mode=mtp attempts=1\n  [spec-stats] mode=dspark attempts=2 x\n", .{line});
    defer testing.allocator.free(seg);
    const r = parseRestore(seg).?;
    try testing.expectEqual(@as(usize, 8161), r.matched);
    try testing.expectEqual(@as(usize, 16384), r.total);
    try testing.expectEqual(@as(f64, 42), r.ms);
    try testing.expectEqualStrings("dspark", parseSpecMode(seg).?);
    try testing.expect(parseRestore("nothing here\n") == null);
    try testing.expect(parseSpecMode("nothing here\n") == null);
    const dsv = try prefix_cache.restoreLogLine(&buf, "[dsv41-prefix]", 0, 4096, "nothing", 0);
    try testing.expectEqual(@as(usize, 0), parseRestore(dsv).?.matched);
}

test "bench report: decode rows, the window table, the summary row and the warnings" {
    const a = testing.allocator;
    const mk = struct {
        fn s(len: usize, kind: Kind, base: usize, max: u32, cached: u32, tps_ms: f64) Sample {
            return .{ .prompt_len = len, .kind = kind, .base = base, .max_tokens = max, .prompt_n = @intCast(len), .cached_n = cached, .completion_n = if (max > 1) 512 else 1, .prompt_ms = 4000, .predicted_ms = tps_ms, .wall_ms = 4500 + tps_ms, .restore_ms = 0, .restore_logged = true, .mode = "dspark" };
        }
    }.s;
    const samples = [_]Sample{
        mk(4096, .ladder, 0, 512, 0, 10_000),
        mk(4096, .repeat, 4096, 512, 4065, 8_000),
        mk(4096, .repeat, 4096, 512, 4065, 16_000),
        mk(8192, .ladder, 4096, 512, 4065, 10_000),
    };
    const md = try render(a, .{ .model = "Pack-X", .version = "1.4.0", .stamp = "commit abc\\nM5 Max", .decode_tokens = 512, .samples = &samples });
    defer a.free(md);
    try testing.expect(std.mem.indexOf(u8, md, "# Pack-X bench (Sushi 1.4.0)") != null);
    try testing.expect(std.mem.indexOf(u8, md, "commit abc\n\nM5 Max") != null);
    // 512 tokens in 10 s, 8 s and 16 s is 51.2, 64.0 and 32.0 tok/s; the median is 51.2.
    try testing.expect(std.mem.indexOf(u8, md, "| 4k | 51.2 | 64.0 | 32.0 | 51.2 | dspark |") != null);
    try testing.expect(std.mem.indexOf(u8, md, "| 4,065 to 8,192 | 4,065 | 4,127 | 1,032 |") != null);
    try testing.expect(std.mem.indexOf(u8, md, "| **Pack-X** | Prefill |") != null);
    try testing.expect(std.mem.indexOf(u8, md, "## Warnings") == null);
    try testing.expect(std.mem.indexOf(u8, md, "Prose") == null);
    var bad = samples;
    bad[3].cached_n = 0;
    const md2 = try render(a, .{ .model = "Pack-X", .version = "", .stamp = "", .decode_tokens = 512, .samples = &bad });
    defer a.free(md2);
    try testing.expect(std.mem.indexOf(u8, md2, "## Warnings") != null);
    try testing.expect(std.mem.indexOf(u8, md, "## Notes") == null);

    var looped = samples;
    looped[1].completion_n = 390;
    looped[1].loop_stop = true;
    const md3 = try render(a, .{ .model = "Pack-X", .version = "", .stamp = "", .decode_tokens = 512, .samples = &looped });
    defer a.free(md3);
    try testing.expect(std.mem.indexOf(u8, md3, "## Warnings") == null);
    try testing.expect(std.mem.indexOf(u8, md3, "## Notes") != null);
    try testing.expect(std.mem.indexOf(u8, md3, "the loop stop ended it at 390 tokens") != null);
}

test "bench prose: the embedded novel is clean, whole, and cut into paragraph-aligned pieces" {
    try testing.expect(prose_text.len > 600 * 1024);
    // The Project Gutenberg header, footer and trademark terms are not part of the corpus.
    try testing.expect(std.mem.indexOf(u8, prose_text, "Gutenberg") == null);
    try testing.expect(std.mem.indexOf(u8, prose_text, "It is a truth universally acknowledged") != null);
    try testing.expect(std.mem.indexOfScalar(u8, prose_text, '\r') == null);
    var chunks: ProseChunks = .{ .text = prose_text };
    var total: usize = 0;
    var n: usize = 0;
    var rebuilt = std.ArrayList(u8).empty;
    defer rebuilt.deinit(testing.allocator);
    while (chunks.next()) |piece| : (n += 1) {
        try testing.expect(piece.len > 0 and piece.len <= 24 * 1024);
        total += piece.len;
        try rebuilt.appendSlice(testing.allocator, piece);
        // A cut lands on a blank line unless it is the last piece.
        if (total < prose_text.len) try testing.expect(std.mem.endsWith(u8, piece, "\n\n"));
    }
    try testing.expectEqual(prose_text.len, total);
    try testing.expectEqualStrings(prose_text, rebuilt.items);
    try testing.expect(n > 25);
    try testing.expect(chunks.next() == null);
}

test "bench report: a prose arm sits beside the code arm and gets its own summary rows" {
    const a = testing.allocator;
    const mk = struct {
        fn s(arm: Arm, len: usize, kind: Kind, base: usize, max: u32, cached: u32, decode_ms: f64) Sample {
            return .{ .arm = arm, .prompt_len = len, .kind = kind, .base = base, .max_tokens = max, .prompt_n = @intCast(len), .cached_n = cached, .completion_n = if (max > 1) 512 else 1, .prompt_ms = 4000, .predicted_ms = decode_ms, .wall_ms = 4500 + decode_ms, .restore_ms = 0, .restore_logged = true, .mode = "dspark" };
        }
    }.s;
    const samples = [_]Sample{
        mk(.code, 4096, .ladder, 0, 512, 0, 10_000),
        mk(.code, 4096, .repeat, 4096, 512, 4065, 10_000),
        mk(.code, 4096, .repeat, 4096, 512, 4065, 10_000),
        mk(.prose, 4096, .ladder, 0, 512, 0, 20_000),
        mk(.prose, 4096, .repeat, 4096, 512, 4065, 20_000),
        mk(.prose, 4096, .repeat, 4096, 512, 4065, 20_000),
        mk(.prose, 8192, .ladder, 4096, 1, 4065, 50),
    };
    const md = try render(a, .{ .model = "Pack-X", .version = "", .stamp = "", .decode_tokens = 512, .samples = &samples });
    defer a.free(md);
    // 512 tokens in 10 s is 51.2 tok/s on code and 25.6 on prose: a ratio of 0.50.
    try testing.expect(std.mem.indexOf(u8, md, "| 4k | 51.2 | 51.2 | 51.2 | 51.2 | dspark | 25.6 | 25.6 | 25.6 | 25.6 | dspark | 0.50 |") != null);
    try testing.expect(std.mem.indexOf(u8, md, "## Prefill by window, code") != null);
    try testing.expect(std.mem.indexOf(u8, md, "## Prefill by window, prose") != null);
    try testing.expect(std.mem.indexOf(u8, md, "| **Pack-X** | Prefill |") != null);
    try testing.expect(std.mem.indexOf(u8, md, "| **Pack-X (prose)** | Prefill |") != null);
    // The code row keeps its place ahead of the prose row.
    try testing.expect(std.mem.indexOf(u8, md, "| **Pack-X** |").? < std.mem.indexOf(u8, md, "| **Pack-X (prose)** |").?);
    var bad = samples;
    bad[6].cached_n = 0;
    const md2 = try render(a, .{ .model = "Pack-X", .version = "", .stamp = "", .decode_tokens = 512, .samples = &bad });
    defer a.free(md2);
    try testing.expect(std.mem.indexOf(u8, md2, "- prose, 8192 tokens (ladder)") != null);
}

test "bench report: GPU clock columns beside the tok/s, the header line, and an abort notice" {
    const a = testing.allocator;
    const mk = struct {
        fn s(arm: Arm, len: usize, kind: Kind, base: usize, max: u32, cached: u32, decode_ms: f64, mhz: f64, p: gpu_clock.Pressure) Sample {
            return .{ .arm = arm, .prompt_len = len, .kind = kind, .base = base, .max_tokens = max, .prompt_n = @intCast(len), .cached_n = cached, .completion_n = if (max > 1) 512 else 1, .prompt_ms = 4000, .predicted_ms = decode_ms, .wall_ms = 4500 + decode_ms, .restore_ms = 0, .restore_logged = true, .mode = "dspark", .gpu_mhz = mhz, .gpu_pressure = p };
        }
    }.s;
    const samples = [_]Sample{
        mk(.code, 4096, .ladder, 0, 512, 0, 10_000, 1600, .nominal),
        mk(.code, 4096, .repeat, 4096, 512, 4065, 10_000, 1580, .nominal),
        mk(.code, 4096, .repeat, 4096, 512, 4065, 10_000, 1620, .nominal),
        mk(.code, 8192, .ladder, 4096, 1, 4065, 50, 1050, .heavy),
    };
    try testing.expectEqual(Problem.gpu_throttled, check(samples[3]).?);
    try testing.expect(check(samples[0]) == null);
    // Heavy pressure with the clock held is a measurement, not a throttled request.
    try testing.expect(check(mk(.prose, 4096, .repeat, 4096, 512, 4065, 10_000, 1539, .heavy)) == null);
    const msg = try throttleMessage(a, samples[3]);
    defer a.free(msg);
    try testing.expectEqualStrings("the GPU was throttled during the code 8192-token ladder request: median 1050 MHz (abort at 1100 MHz or under), thermal pressure Heavy", msg);
    const clock: gpu_clock.RunSummary = .{ .monitored = true, .min_mhz = 1050, .median_mhz = 1590, .busy_samples = 40, .seen = 0b101 };
    const md = try render(a, .{ .model = "Pack-X", .version = "", .stamp = "", .decode_tokens = 512, .samples = &samples, .clock = clock, .aborted = msg });
    defer a.free(md);
    try testing.expect(std.mem.indexOf(u8, md, "**Aborted, not a measurement:** the GPU was throttled during the code 8192-token") != null);
    try testing.expect(std.mem.indexOf(u8, md, "GPU clock, sampled every 500 ms: median 1590 MHz, minimum 1050 MHz over 40 busy samples; thermal pressure seen: Nominal, Heavy.") != null);
    try testing.expect(std.mem.indexOf(u8, md, "| Rung | Code 1 | Code 2 | Code 3 | Code median | Code mode | Code MHz | Code pressure |") != null);
    try testing.expect(std.mem.indexOf(u8, md, "| 4k | 51.2 | 51.2 | 51.2 | 51.2 | dspark | 1600 | Nominal |") != null);
    try testing.expect(std.mem.indexOf(u8, md, "| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | GPU MHz | Pressure |") != null);
    try testing.expect(std.mem.indexOf(u8, md, "| 4,065 to 8,192 | 4,065 | 4,127 | 1,032 | 0 | 4.50 | 1050 | Heavy |\n") != null);
    try testing.expect(std.mem.indexOf(u8, md, "- code, 8192 tokens (ladder): the GPU clock or thermal pressure failed the abort rule") != null);
    // Without a reading nothing is added: no columns, and the header says it was not monitored.
    var plain = samples;
    for (&plain) |*s| {
        s.gpu_mhz = 0;
        s.gpu_pressure = null;
    }
    const md2 = try render(a, .{ .model = "Pack-X", .version = "", .stamp = "", .decode_tokens = 512, .samples = &plain });
    defer a.free(md2);
    try testing.expect(std.mem.indexOf(u8, md2, "GPU clock: not monitored") != null);
    try testing.expect(std.mem.indexOf(u8, md2, "Code MHz") == null);
    try testing.expect(std.mem.indexOf(u8, md2, "GPU MHz") == null);
    try testing.expect(std.mem.indexOf(u8, md2, "## Warnings") == null);
}

test "bench report: the protocol line names the cooldown between the arms" {
    const a = testing.allocator;
    const md = try render(a, .{ .model = "Pack-X", .version = "", .stamp = "", .decode_tokens = 512, .samples = &.{}, .cooldown = .{ .waited_s = 140, .start_c = 87, .end_c = 49 } });
    defer a.free(md);
    try testing.expect(std.mem.indexOf(u8, md, "The server idled 140 s between the arms (die 87 C to 49 C).") != null);
    const blind = try render(a, .{ .model = "Pack-X", .version = "", .stamp = "", .decode_tokens = 512, .samples = &.{}, .cooldown = .{ .waited_s = 180 } });
    defer a.free(blind);
    try testing.expect(std.mem.indexOf(u8, blind, "The server idled 180 s between the arms (die not read).") != null);
    const none = try render(a, .{ .model = "Pack-X", .version = "", .stamp = "", .decode_tokens = 512, .samples = &.{} });
    defer a.free(none);
    try testing.expect(std.mem.indexOf(u8, none, "between the arms") == null);
}

fn energySample(arm: Arm, len: usize, kind: Kind, base: usize, max: u32, cached: u32, e: SampleEnergy) Sample {
    return .{ .arm = arm, .prompt_len = len, .kind = kind, .base = base, .max_tokens = max, .prompt_n = @intCast(len), .cached_n = cached, .completion_n = if (max > 1) 512 else 1, .prompt_ms = 2000, .predicted_ms = 10_000, .wall_ms = 12_000, .restore_ms = 0, .restore_logged = true, .mode = "dspark", .energy = e };
}

fn cut(mj: f64, ms: f64, instr: f64) Cut {
    return .{ .tokens = 512, .cpu_nj = 1, .cpu_ns = 1, .instructions = 1, .cpu_mj_per_token = mj, .cpu_ms_per_token = ms, .instructions_per_token = instr };
}

fn energyLadder(a: std.mem.Allocator, note: EnergyNote) ![]u8 {
    const samples = [_]Sample{
        energySample(.code, 4096, .ladder, 0, 512, 0, .{ .prefill = cut(3.0, 0.5, 2_500_000), .decode = cut(12.6, 3.5, 40_000_000), .gpu_phase = .mixed }),
        energySample(.code, 4096, .repeat, 4096, 512, 4065, .{ .decode = cut(12.0, 3.4, 39_000_000), .gpu_phase = .decode, .gpu_nj = 1, .gpu_mj_per_token = 1262, .gpu_mean_mhz = 1500 }),
        energySample(.code, 4096, .repeat, 4096, 512, 4065, .{ .decode = cut(13.0, 3.6, 41_000_000), .gpu_phase = .decode, .gpu_nj = 1, .gpu_mj_per_token = 1270, .gpu_mean_mhz = 1520 }),
    };
    return renderTableNote(a, &samples, note);
}

test "bench energy: a request is cut at the end of its prefill, anchored on its end and clamped to its start" {
    try testing.expectEqual(@as(u64, 4_000_000_000), msToNs(4000));
    try testing.expectEqual(@as(u64, 0), msToNs(-5));
    // 10 s request: decode the last 4 s, prefill the 5 s before that, 1 s of restore and queue ahead of both.
    const b = bounds(100, 100 + 10_000_000_000, msToNs(5000), msToNs(4000));
    try testing.expectEqual(@as(u64, 100 + 6_000_000_000), b.boundary);
    try testing.expectEqual(@as(u64, 100 + 1_000_000_000), b.prefill_from);
    const long = bounds(100, 100 + 10_000_000_000, msToNs(20_000), msToNs(4000));
    try testing.expectEqual(@as(u64, 100), long.prefill_from);
    const slow = bounds(100, 100 + 1_000_000_000, msToNs(500), msToNs(9000));
    try testing.expectEqual(@as(u64, 100), slow.boundary);
}

test "bench energy: per-token cells divide the phase's CPU by its tokens, and a missing window is null, never 0" {
    const win: energy.Cpu = .{ .nj = 12_600_000, .ns = 3_500_000, .instructions = 40_000_000 };
    const c = cutOf(win, 4);
    try testing.expectEqual(@as(?u64, 12_600_000), c.cpu_nj);
    try testing.expectApproxEqAbs(@as(f64, 3.15), c.cpu_mj_per_token.?, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0.875), c.cpu_ms_per_token.?, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 10_000_000), c.instructions_per_token.?, 1e-6);
    const none = cutOf(null, 4);
    try testing.expectEqual(@as(?u64, null), none.cpu_nj);
    try testing.expectEqual(@as(?f64, null), none.cpu_mj_per_token);
    const idle = cutOf(.{ .nj = 0, .ns = 0, .instructions = 0 }, 0);
    try testing.expectEqual(@as(?u64, 0), idle.cpu_nj);
    try testing.expectEqual(@as(?f64, null), idle.cpu_mj_per_token);
}

test "bench energy: the GPU belongs to a phase only when the request had just that one" {
    const mk = energySample;
    try testing.expectEqual(GpuPhase.prefill, gpuPhase(mk(.code, 8192, .ladder, 4096, 1, 4065, .{})));
    try testing.expectEqual(GpuPhase.decode, gpuPhase(mk(.code, 4096, .repeat, 4096, 512, 4065, .{})));
    try testing.expectEqual(GpuPhase.mixed, gpuPhase(mk(.code, 4096, .ladder, 0, 512, 0, .{})));
}

test "bench table: CPU columns first, the GPU as a record beside its clock, n/a where a phase is mixed, and the legend" {
    const a = testing.allocator;
    const t = try energyLadder(a, .{ .measured = true });
    defer a.free(t);
    var lines = std.mem.splitScalar(u8, t, '\n');
    const head = lines.next().?;
    for ([_][]const u8{ "prefill tok/s", "decode tok/s", "CPU mJ/t", "CPU ms/t", "Minstr/t", "GPU mJ/t", "MHz" }) |col| try testing.expect(std.mem.indexOf(u8, head, col) != null);
    const row = lines.next().?;
    for ([_][]const u8{ "3.00", "0.500", "2.500", "12.60", "3.500", "40.000", "1266.0", "1510", "n/a" }) |cell| try testing.expect(std.mem.indexOf(u8, row, cell) != null);
    try testing.expect(std.mem.indexOf(u8, t, "rises with the GPU clock and is a record, not a quality or efficiency score") != null);
    try testing.expect(std.mem.indexOf(u8, t, "a decode repeat (its restore and short prefill included)") != null);
    try testing.expect(std.mem.indexOf(u8, t, "unavailable") == null);
}

test "bench table: a missing library or a server in another process reads n/a, with each reason said once" {
    const a = testing.allocator;
    const t = try energyLadder(a, .{ .measured = true, .gpu_unavailable = "libIOReport.dylib did not open", .clock_unavailable = "the IOReport GPU clock was unreadable", .cpu_unavailable = "the server is another process" });
    defer a.free(t);
    for ([_][]const u8{ "GPU energy unavailable: libIOReport.dylib did not open.", "GPU clock unavailable: the IOReport GPU clock was unreadable.", "CPU energy unavailable: the server is another process." }) |line| {
        const at = std.mem.indexOf(u8, t, line) orelse return error.TestUnexpectedResult;
        try testing.expect(std.mem.indexOfPos(u8, t, at + line.len, line) == null);
    }
}

test "bench json: a sample carries its per-phase CPU and the GPU record, null where unread" {
    const a = testing.allocator;
    const samples = [_]Sample{energySample(.code, 4096, .repeat, 4096, 512, 4065, .{ .decode = cut(12.6, 3.5, 40_000_000), .gpu_phase = .decode })};
    const opts = try parseTest(&.{ "--model", "/m" });
    const json = try rawJson(a, opts, "m", null, .{ .samples = &samples, .clock = .{}, .aborted = "", .cooldown = null, .energy = .{ .measured = true, .gpu_unavailable = "libIOReport.dylib did not open" } });
    defer a.free(json);
    for ([_][]const u8{ "\"cpu_mj_per_token\": 12.6", "\"cpu_ms_per_token\": 3.5", "\"instructions_per_token\": 40000000", "\"gpu_phase\": \"decode\"", "\"gpu_mj_per_token\": null", "\"gpu_unavailable\": \"libIOReport.dylib did not open\"" }) |field| try testing.expect(std.mem.indexOf(u8, json, field) != null);
}

test "bench report: energy columns beside the prefill windows and a decode energy table, only when measured" {
    const a = testing.allocator;
    const samples = [_]Sample{
        energySample(.code, 4096, .ladder, 0, 1, 0, .{ .prefill = cut(3.0, 0.5, 2_500_000), .gpu_phase = .prefill, .gpu_nj = 1, .gpu_mj_per_token = 410.5, .gpu_mean_mhz = 1330 }),
        energySample(.code, 4096, .repeat, 4096, 512, 4065, .{ .decode = cut(12.6, 3.5, 40_000_000), .gpu_phase = .decode, .gpu_nj = 1, .gpu_mj_per_token = 1262, .gpu_mean_mhz = 1500 }),
    };
    const md = try render(a, .{ .model = "Pack-X", .version = "", .stamp = "", .decode_tokens = 512, .samples = &samples, .energy = .{ .measured = true } });
    defer a.free(md);
    try testing.expect(std.mem.indexOf(u8, md, "| Window | Restored | New | Prefill tok/s | Restore ms | TTFT s | CPU mJ/t | CPU ms/t | Minstr/t | GPU mJ/t | GPU mean MHz |") != null);
    try testing.expect(std.mem.indexOf(u8, md, "| 3.00 | 0.500 | 2.500 | 410.5 | 1330 |") != null);
    try testing.expect(std.mem.indexOf(u8, md, "## Decode energy per token") != null);
    try testing.expect(std.mem.indexOf(u8, md, "| 4k | 12.60 | 3.500 | 40.000 | 1262.0 | 1500 |") != null);
    try testing.expect(std.mem.indexOf(u8, md, "rises with the GPU clock and is a record, not a quality or efficiency score") != null);
    const plain = try render(a, .{ .model = "Pack-X", .version = "", .stamp = "", .decode_tokens = 512, .samples = &samples });
    defer a.free(plain);
    try testing.expect(std.mem.indexOf(u8, plain, "CPU mJ/t") == null);
    try testing.expect(std.mem.indexOf(u8, plain, "Decode energy per token") == null);
}

var gpu_reads: []const ?u64 = &.{};
var gpu_at: usize = 0;

fn scriptedGpu(_: ?*anyopaque) ?u64 {
    defer gpu_at += 1;
    return gpu_reads[gpu_at];
}

fn slowGpu(_: ?*anyopaque) ?u64 {
    std.Io.sleep(testing.io, .fromMilliseconds(40), .real) catch {};
    return 1;
}

fn noCpu() ?energy.Cpu {
    return null;
}

fn scriptedMeter(reads: []const ?u64) Meter {
    gpu_reads = reads;
    gpu_at = 0;
    return .{ .io = testing.io, .gpu = .{ .source = .{ .read = scriptedGpu } }, .note = .{ .measured = true } };
}

fn requestOn(m: *Meter) SampleEnergy {
    const mark = m.begin();
    const e = m.end(mark);
    return m.attribute(e, energySample(.code, 4096, .repeat, 4096, 512, 4065, .{}));
}

test "bench energy: the meter's end readings are not part of the request's wall time" {
    var m: Meter = .{ .io = testing.io, .gpu = .{ .source = .{ .read = slowGpu } }, .note = .{ .measured = true } };
    var span = Span.open(testing.io, &m);
    const done = span.close();
    try testing.expect(done.wall_ms < 20);
}

test "bench energy: a GPU counter that went backwards is n/a, never 0, and the run counts the request" {
    var m = scriptedMeter(&.{ 500, 100 });
    const e = requestOn(&m);
    try testing.expectEqual(@as(?u64, null), e.gpu_nj);
    try testing.expectEqual(@as(?f64, null), e.gpu_mj_per_token);
    try testing.expectEqual(@as(u32, 1), m.note.gpu_failed);
}

test "bench energy: reads lost mid-run are counted per request, said in one line and kept in the json" {
    const a = testing.allocator;
    var m = scriptedMeter(&.{ 100, 200, 300, null, 400, 350 });
    for (0..3) |_| _ = requestOn(&m);
    try testing.expectEqual(@as(u32, 3), m.note.requests);
    try testing.expectEqual(@as(u32, 2), m.note.gpu_failed);

    const table = try renderTableNote(a, &.{}, m.note);
    defer a.free(table);
    try testing.expect(std.mem.indexOf(u8, table, "GPU energy read failed on 2 of 3 requests.") != null);

    const opts = try parseTest(&.{ "--model", "/m" });
    const json = try rawJson(a, opts, "m", null, .{ .samples = &.{}, .clock = .{}, .aborted = "", .cooldown = null, .energy = m.note });
    defer a.free(json);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    const note = parsed.value.object.get("energy") orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(i64, 2), note.object.get("gpu_failed").?.integer);
    try testing.expectEqual(@as(i64, 3), note.object.get("requests").?.integer);
}

test "bench energy: a timeline that cannot read is counted per request, and a clean run says nothing" {
    const a = testing.allocator;
    var tl: energy.CpuTimeline = .{ .gpa = a, .io = testing.io, .read = noCpu };
    defer tl.points.deinit(a);
    var m: Meter = .{ .io = testing.io, .cpu = &tl, .gpu = .{ .unavailable = "none" }, .note = .{ .measured = true } };
    for (0..2) |_| _ = requestOn(&m);
    try testing.expectEqual(@as(u32, 2), m.note.cpu_failed);
    const table = try renderTableNote(a, &.{}, m.note);
    defer a.free(table);
    try testing.expect(std.mem.indexOf(u8, table, "CPU energy read failed on 2 of 2 requests.") != null);

    var clean = scriptedMeter(&.{ 1, 2 });
    _ = requestOn(&clean);
    const quiet = try renderTableNote(a, &.{}, clean.note);
    defer a.free(quiet);
    try testing.expect(std.mem.indexOf(u8, quiet, "read failed") == null);
}

test "bench energy: a prefill clamped to no time while it had tokens is n/a, not 0" {
    const a = testing.allocator;
    var tl: energy.CpuTimeline = .{ .gpa = a, .io = testing.io };
    defer tl.points.deinit(a);
    try tl.points.appendSlice(a, &.{
        .{ .t_ns = 100, .cpu = .{ .nj = 1_000, .ns = 1_000, .instructions = 1_000 } },
        .{ .t_ns = 100 + 10_000_000_000, .cpu = .{ .nj = 6_000_000, .ns = 6_000_000, .instructions = 6_000_000 } },
    });
    var m: Meter = .{ .io = testing.io, .cpu = &tl, .gpu = .{ .unavailable = "none" }, .note = .{ .measured = true } };
    const end: Meter.End = .{ .t0 = 100, .t_end = 100 + 10_000_000_000, .gpu_nj = null, .mhz = null };
    var s = energySample(.code, 4096, .ladder, 0, 512, 0, .{});
    s.prompt_ms = 0;
    const e = m.attribute(end, s);
    try testing.expectEqual(@as(?u64, null), e.prefill.cpu_nj);
    try testing.expectEqual(@as(?f64, null), e.prefill.cpu_mj_per_token);
    try testing.expect(e.decode.cpu_mj_per_token != null);
    try testing.expectEqual(@as(u32, 0), m.note.cpu_failed);
}

test "bench InProcess preserves unmapped EngineFailed error name across threads" {
    defer err_name.clearLast();
    err_name.clearLast();

    var run: InProcess = .{
        .gpa = testing.allocator,
        .io = testing.io,
        .arena = std.heap.ArenaAllocator.init(testing.allocator),
        .opts = .{},
    };
    defer run.arena.deinit();

    const worker = try std.Thread.spawn(.{}, struct {
        fn f(r: *InProcess) void {
            err_name.setLast("CustomCrossUnitBenchErr");
            r.recordErr(error.EngineFailed);
        }
    }.f, .{&run});
    worker.join();

    try testing.expectEqualStrings("", err_name.last());
    try expectError(error.EngineFailed, run.checkErr());
    try testing.expectEqualStrings("CustomCrossUnitBenchErr", err_name.format(error.EngineFailed));
}
