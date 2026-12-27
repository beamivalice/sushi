//! Leveled logging with an optional persistent file sink.
//!
//! stderr is always written (the macOS app scrapes it into an in-memory
//! rolling buffer). When a file sink is open every emitted line is ALSO
//! appended to disk, so a server that ran hours ago can still be diagnosed —
//! the rolling buffer is gone the moment the app quits, and a crashed or
//! restarted server takes its whole history with it.
//!
//! The sink uses raw libc `write(2)` rather than `std.Io`: log calls come from
//! the accept loop, every connection thread and the inference thread, none of
//! which carry an `Io` handle. A mutex serializes writes + rotation; a failed
//! write is swallowed (logging must never take the server down).

const std = @import("std");
const build_options = @import("build_options");
const expectError = @import("test_expect.zig").expectError;
const shared_cell = @import("shared_cell.zig");

pub const Level = enum {
    err,
    warn,
    info,
    debug,

    pub fn fromString(s: []const u8) ?Level {
        if (std.mem.eql(u8, s, "error")) return .err;
        if (std.mem.eql(u8, s, "warn")) return .warn;
        if (std.mem.eql(u8, s, "info")) return .info;
        if (std.mem.eql(u8, s, "debug")) return .debug;
        return null;
    }
};

const LogState = struct {
    current_level: Level = .info,
    sink_mutex: std.c.pthread_mutex_t = .{},
    sink_fd: c_int = -1,
    sink_bytes: u64 = 0,
    sink_max_bytes: u64 = default_max_bytes,
    sink_path_buf: [1024]u8 = @splat(0),
    sink_path_len: usize = 0,
    sink_active: bool = false,
    clock_origin_ms: ?u64 = null,
    sink_line_start: bool = true,
    sink_scratch: [line_buf_len + 1024]u8 = @splat(0),
    stderr_enabled: bool = !build_options.test_seams,
};
pub const state_cell = shared_cell.SharedOwned(.shared_cells, LogState, "log_state", .{});

pub fn setLevel(level: Level) void {
    state_cell.get().current_level = level;
}

pub fn getLevel() Level {
    return state_cell.get().current_level;
}

pub fn isDebug() bool {
    return @backingInt(state_cell.get().current_level) >= @backingInt(Level.debug);
}

// ── File sink ──

/// Rotate to `<path>.1` once the live file passes this. Two files, so the
/// worst case on disk is bounded at 2x. `--log-level debug` on an agent
/// workload writes a few MB an hour, so this holds days of history.
pub const default_max_bytes: u64 = 32 * 1024 * 1024;

/// Longest single log line written to the sink. The biggest real line is the
/// debug raw-tool-parse dump (4 KB of model output plus a prefix); anything
/// past this is truncated with a visible marker so a clipped line can never be
/// mistaken for what the model actually emitted.
const line_buf_len = 16 * 1024;
const truncation_marker = "…[sushi: log line truncated]\n";

/// Returns the largest byte index `<= @min(s.len, max_bytes)` that does not
/// split a multi-byte UTF-8 codepoint (and drops any incomplete trailing
/// sequence or stray continuation bytes at the cut boundary).
pub fn utf8Floor(s: []const u8, max_bytes: usize) usize {
    const cut = @min(s.len, max_bytes);
    if (cut == 0) return 0;
    var start = cut - 1;
    while (start > 0 and (s[start] & 0xC0) == 0x80) : (start -= 1) {}
    const lead = s[start];
    if (lead < 0x80) {
        return if (start == cut - 1) cut else start + 1;
    }
    const seq_len = std.unicode.utf8ByteSequenceLength(lead) catch return start;
    if (cut - start >= seq_len and std.unicode.utf8ValidateSlice(s[start .. start + seq_len])) {
        return start + seq_len;
    }
    return start;
}

/// Truncates `s` to at most `max_bytes` bytes without splitting a multi-byte
/// UTF-8 codepoint.
pub fn utf8Prefix(s: []const u8, max_bytes: usize) []const u8 {
    return s[0..utf8Floor(s, max_bytes)];
}

/// Logs an 80-byte request preview (`  > "..."`) truncated on a valid UTF-8
/// codepoint boundary so multi-byte characters are never split.
pub fn infoPreview(content: []const u8) void {
    const preview = utf8Prefix(content, 80);
    info("  > \"{s}{s}\"\n", .{ preview, if (preview.len < content.len) "..." else "" });
}

fn lockSink(st: *LogState) void {
    _ = std.c.pthread_mutex_lock(&st.sink_mutex);
}
fn unlockSink(st: *LogState) void {
    _ = std.c.pthread_mutex_unlock(&st.sink_mutex);
}

const test_seam_cells = @import("test_seam_cells.zig");

fn monotonicMs() u64 {
    if (comptime build_options.test_seams) if (test_seam_cells.state().log_clock_ms) |t| return t;
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * std.time.ms_per_s + @as(u64, @intCast(t.nsec)) / std.time.ns_per_ms;
}

/// Build the default log path for a server listening on `port`:
/// `<home>/.sushi/logs/sushi-<port>.log`. Per-port so the app's server
/// and a test server never interleave into one file. Returns the slice written
/// into `buf`.
pub fn defaultLogPath(buf: []u8, home: []const u8, port: u16) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}/.sushi/logs/sushi-{d}.log", .{ home, port });
}

/// Pure rotation policy: would appending `incoming` bytes push the live file
/// past its cap? An empty file never rotates, so a single line larger than the
/// cap is written rather than looping forever.
pub fn shouldRotate(current_bytes: u64, incoming: usize, max_bytes: u64) bool {
    if (max_bytes == 0) return false;
    if (current_bytes == 0) return false;
    return current_bytes + incoming > max_bytes;
}

fn openAppend(path_z: [*:0]const u8, truncate: bool) c_int {
    return std.c.open(path_z, .{
        .ACCMODE = .WRONLY,
        .CREAT = true,
        .APPEND = !truncate,
        .TRUNC = truncate,
    }, @as(std.c.mode_t, 0o644));
}

/// `mkdir -p` for the directory holding `path`. Existing components (EEXIST)
/// are fine; a genuinely unwritable path surfaces later as OpenLogFileFailed.
fn makeParentDirs(path: []const u8) void {
    const last_slash = std.mem.lastIndexOfScalar(u8, path, '/') orelse return;
    var buf: [1024]u8 = undefined;
    var i: usize = 1; // skip a leading '/'
    while (i <= last_slash) : (i += 1) {
        if (i == last_slash or path[i] == '/') {
            @memcpy(buf[0..i], path[0..i]);
            buf[i] = 0;
            _ = std.c.mkdir(@ptrCast(&buf), @as(std.c.mode_t, 0o755));
        }
    }
}

/// Open (create/append) a log file, creating parent directories as needed.
/// `max_bytes` of 0 disables rotation. Errors are returned so the caller can
/// warn — a failure here is never fatal to the server.
pub fn openFile(path: []const u8, max_bytes: u64) !void {
    // Leave room for the rotated ".1" suffix and NUL terminator in `rotateLocked`'s 1024-byte stack buffer.
    const st = state_cell.get();
    if (path.len == 0 or path.len > st.sink_path_buf.len - 3) return error.InvalidLogPath;

    makeParentDirs(path);

    var path_z: [1024]u8 = undefined;
    @memcpy(path_z[0..path.len], path);
    path_z[path.len] = 0;

    const fd = openAppend(@ptrCast(&path_z), false);
    if (fd < 0) return error.OpenLogFileFailed;

    lockSink(st);
    defer unlockSink(st);
    if (st.sink_fd >= 0) _ = std.c.close(st.sink_fd);
    st.sink_fd = fd;
    if (st.clock_origin_ms == null) st.clock_origin_ms = monotonicMs();
    st.sink_line_start = true;
    st.sink_max_bytes = max_bytes;
    // Start the rotation counter at the file's current size.
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    st.sink_bytes = if (end > 0) @intCast(end) else 0;
    @memcpy(st.sink_path_buf[0..path.len], path);
    st.sink_path_len = path.len;
    @atomicStore(bool, &st.sink_active, true, .release);
}

pub fn closeFile() void {
    const st = state_cell.get();
    lockSink(st);
    defer unlockSink(st);
    @atomicStore(bool, &st.sink_active, false, .release);
    if (st.sink_fd >= 0) _ = std.c.close(st.sink_fd);
    st.sink_fd = -1;
    st.sink_bytes = 0;
    st.sink_path_len = 0;
}

/// Path of the live log file, or null when no sink is open.
pub fn filePath() ?[]const u8 {
    const st = state_cell.get();
    if (!@atomicLoad(bool, &st.sink_active, .acquire)) return null;
    return st.sink_path_buf[0..st.sink_path_len];
}

/// Caller holds `sink_mutex`.
fn rotateLocked(st: *LogState) void {
    var live: [1024]u8 = undefined;
    var prev: [1024]u8 = undefined;
    if (st.sink_path_len == 0 or st.sink_path_len > prev.len - 3) return;
    @memcpy(live[0..st.sink_path_len], st.sink_path_buf[0..st.sink_path_len]);
    live[st.sink_path_len] = 0;
    @memcpy(prev[0..st.sink_path_len], st.sink_path_buf[0..st.sink_path_len]);
    @memcpy(prev[st.sink_path_len..][0..2], ".1");
    prev[st.sink_path_len + 2] = 0;

    if (st.sink_fd >= 0) _ = std.c.close(st.sink_fd);
    _ = std.c.rename(@ptrCast(&live), @ptrCast(&prev));
    st.sink_fd = openAppend(@ptrCast(&live), true);
    st.sink_bytes = 0;
    st.sink_line_start = true;
    if (st.sink_fd < 0) @atomicStore(bool, &st.sink_active, false, .release);
}

/// Caller holds `sink_mutex`.
fn appendLocked(st: *LogState, bytes: []const u8) void {
    if (st.sink_fd < 0) return;
    if (shouldRotate(st.sink_bytes, bytes.len, st.sink_max_bytes)) rotateLocked(st);
    if (st.sink_fd < 0) return;

    var off: usize = 0;
    while (off < bytes.len) {
        const n = std.c.write(st.sink_fd, bytes.ptr + off, bytes.len - off);
        if (n <= 0) return; // ENOSPC / EIO: drop the line, never kill the server
        off += @intCast(n);
    }
    st.sink_bytes += bytes.len;
}

/// Appends `bytes` to the file, each line led by `S.mmm `: the monotonic time since the sink's clock started. Only
/// the file is stamped: stderr keeps a line as it was formatted, which tests and tools anchor on.
fn writeToSink(bytes: []const u8) void {
    if (bytes.len == 0) return;
    const st = state_cell.get();
    lockSink(st);
    defer unlockSink(st);
    if (st.sink_fd < 0) return;
    const ms = monotonicMs() -| (st.clock_origin_ms orelse 0);
    var stamp_buf: [32]u8 = undefined;
    const stamp = std.fmt.bufPrint(&stamp_buf, "{d}.{d:0>3} ", .{ ms / std.time.ms_per_s, ms % std.time.ms_per_s }) catch return;
    // Rotate before stamping so a fresh file after a partial line still starts with a timestamp.
    var needed: usize = bytes.len;
    var at_start = st.sink_line_start;
    for (bytes) |c| {
        if (at_start) needed += stamp.len;
        at_start = c == '\n';
    }
    if (shouldRotate(st.sink_bytes, needed, st.sink_max_bytes)) rotateLocked(st);
    if (st.sink_fd < 0) return;
    // One `write(2)` for a call's lines, so another thread's line cannot land between them.
    var n: usize = 0;
    var rest = bytes;
    while (rest.len > 0) {
        const line = rest[0..if (std.mem.indexOfScalar(u8, rest, '\n')) |i| i + 1 else rest.len];
        const lead = if (st.sink_line_start) stamp else "";
        if (n + lead.len + line.len > st.sink_scratch.len) {
            appendLocked(st, st.sink_scratch[0..n]);
            n = 0;
        }
        @memcpy(st.sink_scratch[n..][0..lead.len], lead);
        @memcpy(st.sink_scratch[n + lead.len ..][0..line.len], line);
        n += lead.len + line.len;
        st.sink_line_start = line[line.len - 1] == '\n';
        rest = rest[line.len..];
    }
    if (n > 0) appendLocked(st, st.sink_scratch[0..n]);
}

/// Env-gated live-test harnesses (generation runs driven through the test
/// binary) opt back into stderr logging: the phase/step lines ARE the
/// harness's observable output, and a profile run without them is blind.
pub fn enableStderr() void {
    state_cell.get().stderr_enabled = true;
}

/// A host process (the engine dylib) keeps its stderr: lines go to the log file only.
pub fn disableStderr() void {
    state_cell.get().stderr_enabled = false;
}

const no_opt: u16 = std.math.maxInt(u16);

const Kind = enum(u8) {
    str,
    dec,
    hex_lower,
    hex_upper,
    bin,
    oct,
    sci_lower,
    sci_upper,
    ascii_char,
    codepoint,
    err_name,
    enum_name,
};

const Spec = struct {
    kind: Kind,
    fill: u8 = ' ',
    alignment: std.fmt.Alignment = .right,
    width: u16 = no_opt,
    precision: u16 = no_opt,

    fn options(self: Spec) std.fmt.Options {
        return .{
            .fill = self.fill,
            .alignment = self.alignment,
            .width = if (self.width == no_opt) null else self.width,
            .precision = if (self.precision == no_opt) null else self.precision,
        };
    }
};

const Segment = struct {
    lit: []const u8,
    spec: Spec,
};

const Plan = struct {
    segments: []const Segment,
    tail: []const u8,
};

const Slot = struct {
    arg_index: usize,
};

const Compiled = struct {
    plan: Plan,
    slots: []const Slot,
};

const Arg = union(enum) {
    str: []const u8,
    uint: u64,
    sint: i64,
    flt32: f32,
    flt64: f64,
    ascii_char: u8,
    codepoint: u21,
    null_val: void,
};

fn isByteSliceLike(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .pointer => |ti| blk: {
            if (ti.attrs.@"volatile" or (ti.size != .c and ti.attrs.@"allowzero")) break :blk false;
            if (ti.attrs.@"addrspace") |as| if (as != .generic) break :blk false;
            break :blk switch (ti.size) {
                .slice => ti.child == u8,
                .one => @typeInfo(ti.child) == .array and @typeInfo(ti.child).array.child == u8,
                .many => ti.child == u8 and (if (ti.sentinel()) |s| s == 0 else false),
                .c => ti.child == u8,
            };
        },
        .array => |ti| ti.child == u8,
        else => false,
    };
}

fn comptimeIntValue(comptime ArgsType: type, comptime arg_index: usize) ?comptime_int {
    const attr = @typeInfo(ArgsType).@"struct".field_attrs[arg_index];
    return attr.defaultValue(comptime_int);
}

fn intFits64(comptime v: comptime_int) bool {
    return std.math.cast(u64, v) != null or std.math.cast(i64, v) != null;
}

fn classifyNonOptional(
    comptime spec_str: []const u8,
    comptime opts: std.fmt.Options,
    comptime T: type,
    comptime ci_val: ?comptime_int,
) ?Kind {
    const has_opts = opts.width != null or opts.precision != null;
    const is_any = std.mem.eql(u8, spec_str, "any");

    if (spec_str.len == 1) {
        switch (spec_str[0]) {
            'd' => return switch (@typeInfo(T)) {
                .int => |ti| if (ti.bits <= 64) .dec else null,
                .comptime_int => if (ci_val) |v| (if (intFits64(v)) .dec else null) else null,
                .@"enum" => |ti| if (@typeInfo(ti.tag_type).int.bits <= 64) .dec else null,
                .float => if (T == f32 or T == f64) .dec else null,
                else => null,
            },
            'x', 'X' => {
                const kind: Kind = if (spec_str[0] == 'x') .hex_lower else .hex_upper;
                return switch (@typeInfo(T)) {
                    .int => |ti| if (ti.bits <= 64) kind else null,
                    .comptime_int => if (ci_val) |v| (if (intFits64(v)) kind else null) else null,
                    .@"enum" => |ti| if (@typeInfo(ti.tag_type).int.bits <= 64) kind else null,
                    else => if (isByteSliceLike(T) and !has_opts) kind else null,
                };
            },
            'b', 'o' => {
                const kind: Kind = if (spec_str[0] == 'b') .bin else .oct;
                return switch (@typeInfo(T)) {
                    .int => |ti| if (ti.bits <= 64) kind else null,
                    .comptime_int => if (ci_val) |v| (if (intFits64(v)) kind else null) else null,
                    .@"enum" => |ti| if (@typeInfo(ti.tag_type).int.bits <= 64) kind else null,
                    else => null,
                };
            },
            's' => return if (isByteSliceLike(T)) .str else null,
            'e' => return if (T == f32 or T == f64) .sci_lower else null,
            'E' => return if (T == f32 or T == f64) .sci_upper else null,
            't' => return switch (@typeInfo(T)) {
                .error_set, .@"enum", .enum_literal => .str,
                .@"union" => |ti| if (ti.tag_type != null) .str else null,
                else => null,
            },
            'c' => return if (T == u8)
                .ascii_char
            else if (T == comptime_int)
                (if (ci_val) |v| (if (v >= 0 and v <= 255) .ascii_char else null) else null)
            else
                null,
            'u' => return if (T == u21)
                .codepoint
            else if (T == comptime_int)
                (if (ci_val) |v| (if (v >= 0 and v <= std.math.maxInt(u21)) .codepoint else null) else null)
            else
                null,
            else => return null,
        }
    }

    if (spec_str.len == 0 or is_any) {
        return switch (@typeInfo(T)) {
            .int => |ti| if (ti.bits <= 64) .dec else null,
            .comptime_int => if (ci_val) |v| (if (intFits64(v)) .dec else null) else null,
            .float => if (T == f32 or T == f64) .dec else null,
            .bool, .void, .type, .null => .str,
            .error_set => if (!has_opts) .err_name else null,
            .@"enum" => |ti| if (ti.mode == .exhaustive and !has_opts) .enum_name else null,
            .enum_literal => if (!has_opts) .enum_name else null,
            else => null,
        };
    }

    return null;
}

fn classifySpec(
    comptime spec_str: []const u8,
    comptime opts: std.fmt.Options,
    comptime ArgsType: type,
    comptime arg_index: usize,
) ?Kind {
    const T = @typeInfo(ArgsType).@"struct".field_types[arg_index];
    if (@typeInfo(T) == .optional) {
        const Child = @typeInfo(T).optional.child;
        if (@typeInfo(Child) == .optional or Child == comptime_int or @typeInfo(Child) == .array) return null;
        const inner_spec = if (spec_str.len > 0 and spec_str[0] == '?')
            spec_str[1..]
        else if (std.mem.eql(u8, spec_str, "any"))
            "any"
        else
            return null;
        return classifyNonOptional(inner_spec, opts, Child, null);
    }
    const ci: ?comptime_int = if (T == comptime_int) comptimeIntValue(ArgsType, arg_index) else null;
    return classifyNonOptional(spec_str, opts, T, ci);
}

/// Comptime-checks `fmt` against `ArgsType` and lowers supported calls into a static
/// `Plan` so callers share one runtime formatter instead of monomorphizing a thunk each.
/// Returns `null` for exotic specifiers/types (e.g. `{f}`, `{any}` structs, 128-bit ints)
/// so `emit` falls back to `std.Io.Writer.print`.
fn compilePlan(comptime fmt: []const u8, comptime ArgsType: type) ?Compiled {
    const args_type_info = @typeInfo(ArgsType);
    if (args_type_info != .@"struct") return null;
    const field_names = args_type_info.@"struct".field_names;
    if (field_names.len > @typeInfo(std.fmt.ArgSetType).int.bits) return null;

    @setEvalBranchQuota(@max(1000, @as(comptime_int, fmt.len) * 1000));
    var arg_state: std.fmt.ArgState = .{ .args_len = field_names.len };
    var segs: [64]Segment = undefined;
    var slots: [64]Slot = undefined;
    var count: usize = 0;

    var i: usize = 0;
    var literal: []const u8 = "";
    while (true) {
        const start_index = i;
        while (i < fmt.len) : (i += 1) {
            switch (fmt[i]) {
                '{', '}' => break,
                else => {},
            }
        }
        var end_index = i;
        var unescape_brace = false;
        if (i + 1 < fmt.len and fmt[i + 1] == fmt[i]) {
            unescape_brace = true;
            end_index += 1;
            i += 2;
        }
        literal = literal ++ fmt[start_index..end_index];
        if (unescape_brace) continue;

        if (i >= fmt.len) break;
        if (fmt[i] == '}') @compileError("missing opening {");
        i += 1;

        const fmt_begin = i;
        while (i < fmt.len and fmt[i] != '}') : (i += 1) {}
        const fmt_end = i;
        if (i >= fmt.len) @compileError("missing closing }");
        i += 1;

        const placeholder_array = fmt[fmt_begin..fmt_end].*;
        const placeholder = std.fmt.Placeholder.parse(&placeholder_array);
        const arg_pos: ?usize = switch (placeholder.arg) {
            .none => null,
            .number => |pos| pos,
            .named => |arg_name| std.meta.fieldIndex(ArgsType, arg_name) orelse
                @compileError("no argument with name '" ++ arg_name ++ "'"),
        };

        const width: ?usize = switch (placeholder.width) {
            .none => null,
            .number => |v| if (v < no_opt) v else return null,
            .named => return null,
        };
        const precision: ?usize = switch (placeholder.precision) {
            .none => null,
            .number => |v| if (v < no_opt) v else return null,
            .named => return null,
        };

        const arg_index = arg_state.nextArg(arg_pos) orelse @compileError("too few arguments");
        const opts: std.fmt.Options = .{
            .fill = placeholder.fill,
            .alignment = placeholder.alignment,
            .width = width,
            .precision = precision,
        };
        const kind = classifySpec(placeholder.specifier_arg, opts, ArgsType, arg_index) orelse return null;
        if (count >= segs.len) return null;

        segs[count] = .{
            .lit = literal,
            .spec = .{
                .kind = kind,
                .fill = placeholder.fill,
                .alignment = placeholder.alignment,
                .width = if (width) |w| @intCast(w) else no_opt,
                .precision = if (precision) |p| @intCast(p) else no_opt,
            },
        };
        slots[count] = .{ .arg_index = arg_index };
        count += 1;
        literal = "";
    }

    if (arg_state.hasUnusedArgs()) {
        const missing_count = arg_state.args_len - @popCount(arg_state.used_args);
        switch (missing_count) {
            0 => unreachable,
            1 => @compileError("unused argument in '" ++ fmt ++ "'"),
            else => @compileError(std.fmt.comptimePrint("{d}", .{missing_count}) ++ " unused arguments in '" ++ fmt ++ "'"),
        }
    }

    const final_segs = segs[0..count].*;
    const final_slots = slots[0..count].*;
    return .{
        .plan = .{
            .segments = &final_segs,
            .tail = literal,
        },
        .slots = &final_slots,
    };
}

inline fn packValue(comptime kind: Kind, value: anytype) Arg {
    const T = @TypeOf(value);
    if (@typeInfo(T) == .optional) {
        return if (value) |payload| packNonOptional(kind, payload) else .null_val;
    }
    return packNonOptional(kind, value);
}

inline fn packNonOptional(comptime kind: Kind, value: anytype) Arg {
    const T = @TypeOf(value);
    if (kind == .ascii_char) return .{ .ascii_char = @as(u8, value) };
    if (kind == .codepoint) return .{ .codepoint = @as(u21, value) };
    switch (@typeInfo(T)) {
        .int => |ti| return switch (ti.signedness) {
            .unsigned => .{ .uint = @as(u64, value) },
            .signed => .{ .sint = @as(i64, value) },
        },
        .comptime_int => {
            if (comptime std.math.cast(u64, value)) |x| return .{ .uint = x };
            if (comptime std.math.cast(i64, value)) |x| return .{ .sint = x };
            unreachable;
        },
        .float => return switch (T) {
            f32 => .{ .flt32 = value },
            f64 => .{ .flt64 = value },
            else => unreachable,
        },
        .bool => return .{ .str = if (value) "true" else "false" },
        .void => return .{ .str = "void" },
        .null => return .null_val,
        .type => return .{ .str = @typeName(value) },
        .error_set => return .{ .str = @errorName(value) },
        .@"enum" => |ti| {
            if (kind == .str or kind == .enum_name) return .{ .str = @tagName(value) };
            const backing = @backingInt(value);
            return switch (@typeInfo(ti.tag_type).int.signedness) {
                .unsigned => .{ .uint = @as(u64, backing) },
                .signed => .{ .sint = @as(i64, backing) },
            };
        },
        .enum_literal, .@"union" => return .{ .str = @tagName(value) },
        .pointer => |ti| return switch (ti.size) {
            .one, .slice => .{ .str = value },
            .many, .c => .{ .str = std.mem.span(value) },
        },
        else => unreachable,
    }
}

fn writeArg(w: *std.Io.Writer, spec: Spec, arg: Arg) std.Io.Writer.Error!void {
    const opts = spec.options();
    if (arg == .null_val) return w.alignBufferOptions("null", opts);
    return switch (spec.kind) {
        .str => w.alignBufferOptions(arg.str, opts),
        .err_name => {
            var vecs: [2][]const u8 = .{ "error.", arg.str };
            return w.writeVecAll(&vecs);
        },
        .enum_name => {
            var vecs: [2][]const u8 = .{ ".", arg.str };
            return w.writeVecAll(&vecs);
        },
        .dec => switch (arg) {
            .uint => |v| w.printInt(v, 10, .lower, opts),
            .sint => |v| w.printInt(v, 10, .lower, opts),
            .flt32 => |v| w.printFloat(v, opts.toNumber(.decimal, .lower)),
            .flt64 => |v| w.printFloat(v, opts.toNumber(.decimal, .lower)),
            else => unreachable,
        },
        .hex_lower => switch (arg) {
            .uint => |v| w.printInt(v, 16, .lower, opts),
            .sint => |v| w.printInt(v, 16, .lower, opts),
            .str => |v| w.printHex(v, .lower),
            else => unreachable,
        },
        .hex_upper => switch (arg) {
            .uint => |v| w.printInt(v, 16, .upper, opts),
            .sint => |v| w.printInt(v, 16, .upper, opts),
            .str => |v| w.printHex(v, .upper),
            else => unreachable,
        },
        .bin => switch (arg) {
            .uint => |v| w.printInt(v, 2, .lower, opts),
            .sint => |v| w.printInt(v, 2, .lower, opts),
            else => unreachable,
        },
        .oct => switch (arg) {
            .uint => |v| w.printInt(v, 8, .lower, opts),
            .sint => |v| w.printInt(v, 8, .lower, opts),
            else => unreachable,
        },
        .sci_lower => switch (arg) {
            .flt32 => |v| w.printFloat(v, opts.toNumber(.scientific, .lower)),
            .flt64 => |v| w.printFloat(v, opts.toNumber(.scientific, .lower)),
            else => unreachable,
        },
        .sci_upper => switch (arg) {
            .flt32 => |v| w.printFloat(v, opts.toNumber(.scientific, .upper)),
            .flt64 => |v| w.printFloat(v, opts.toNumber(.scientific, .upper)),
            else => unreachable,
        },
        .ascii_char => w.printAsciiChar(arg.ascii_char, opts),
        .codepoint => w.printUnicodeCodepoint(arg.codepoint),
    };
}

fn writeFormatted(w: *std.Io.Writer, plan: *const Plan, args: []const Arg) std.Io.Writer.Error!void {
    for (plan.segments, args) |seg, arg| {
        if (seg.lit.len != 0) try w.writeAll(seg.lit);
        try writeArg(w, seg.spec, arg);
    }
    if (plan.tail.len != 0) try w.writeAll(plan.tail);
}

const FmtCall = struct {
    plan: *const Plan,
    args: [*]const Arg,
};

fn printErasedFmt(w: *std.Io.Writer, p: *const anyopaque) std.Io.Writer.Error!void {
    const call: *const FmtCall = @ptrCast(@alignCast(p));
    return writeFormatted(w, call.plan, call.args[0..call.plan.segments.len]);
}

fn emitErasedFmt(plan: *const Plan, args: [*]const Arg) void {
    const call: FmtCall = .{ .plan = plan, .args = args };
    emitErased(printErasedFmt, &call);
}

const LiteralCall = struct {
    bytes: []const u8,
};

fn printLiteral(w: *std.Io.Writer, p: *const anyopaque) std.Io.Writer.Error!void {
    const call: *const LiteralCall = @ptrCast(@alignCast(p));
    return w.writeAll(call.bytes);
}

fn emitLiteral(bytes: []const u8) void {
    const call: LiteralCall = .{ .bytes = bytes };
    emitErased(printLiteral, &call);
}

/// Lowers supported format strings into one shared runtime formatter so callers do not
/// instantiate per-site formatting thunks; unsupported specifiers fall back to `w.print`.
inline fn emit(comptime fmt: []const u8, args: anytype) void {
    const Args = @TypeOf(args);
    if (comptime compilePlan(fmt, Args)) |compiled| {
        if (comptime compiled.slots.len == 0) {
            emitLiteral(compiled.plan.tail);
            return;
        }
        var arg_buf: [compiled.slots.len]Arg = undefined;
        const args_info = @typeInfo(Args).@"struct";
        inline for (compiled.slots, 0..) |slot, k| {
            const field_name = args_info.field_names[slot.arg_index];
            const FieldType = args_info.field_types[slot.arg_index];
            arg_buf[k] = if (@typeInfo(FieldType) == .array)
                if (comptime args_info.field_attrs[slot.arg_index].@"comptime") blk: {
                    const arr: FieldType = @field(args, field_name);
                    break :blk .{ .str = &arr };
                } else .{ .str = &@field(args, field_name) }
            else
                packValue(compiled.plan.segments[k].spec.kind, @field(args, field_name));
        }
        const plan: Plan = compiled.plan;
        emitErasedFmt(&plan, &arg_buf);
        return;
    }
    const thunk = struct {
        fn print(w: *std.Io.Writer, p: *const anyopaque) std.Io.Writer.Error!void {
            return w.print(fmt, @as(*const Args, @ptrCast(@alignCast(p))).*);
        }
    }.print;
    emitErased(thunk, &args);
}

/// Format once, fan out to stderr (as `std.debug.print` writes it) and (when open) the file.
fn emitErased(print: *const fn (*std.Io.Writer, *const anyopaque) std.Io.Writer.Error!void, args: *const anyopaque) void {
    const st = state_cell.get();
    if (st.stderr_enabled) {
        const io = std.Options.debug_io;
        const prev = io.swapCancelProtection(.blocked);
        defer _ = io.swapCancelProtection(prev);
        var stderr_buf: [64]u8 = undefined;
        const stderr = std.debug.lockStderr(&stderr_buf);
        defer std.debug.unlockStderr();
        print(&stderr.file_writer.interface, args) catch {};
    }
    if (!@atomicLoad(bool, &st.sink_active, .acquire)) return;

    var buf: [line_buf_len]u8 = undefined;
    // Format into everything but the marker's reserved tail, so an overlong
    // line stays ONE `write(2)` — two writes could interleave with another
    // thread's line between them.
    var w = std.Io.Writer.fixed(buf[0 .. buf.len - truncation_marker.len]);
    if (print(&w, args)) |_| {
        writeToSink(w.buffered());
    } else |_| {
        const kept = utf8Floor(w.buffered(), w.buffered().len);
        @memcpy(buf[kept..][0..truncation_marker.len], truncation_marker);
        writeToSink(buf[0 .. kept + truncation_marker.len]);
    }
}

pub inline fn info(comptime fmt: []const u8, args: anytype) void {
    if (@backingInt(state_cell.get().current_level) >= @backingInt(Level.info)) {
        emit(fmt, args);
    }
}

pub inline fn warn(comptime fmt: []const u8, args: anytype) void {
    if (@backingInt(state_cell.get().current_level) >= @backingInt(Level.warn)) {
        emit(fmt, args);
    }
}

pub const ANSI_YELLOW = "\x1b[33m";
pub const ANSI_RESET = "\x1b[0m";

/// PURE: format a warning line with ANSI yellow on a TTY, plain text otherwise.
pub fn formatYellowLine(buf: []u8, text: []const u8, tty: bool) []const u8 {
    if (tty) {
        return std.fmt.bufPrint(buf, ANSI_YELLOW ++ "{s}" ++ ANSI_RESET ++ "\n", .{text}) catch text;
    }
    return std.fmt.bufPrint(buf, "{s}\n", .{text}) catch text;
}

/// True when stderr (fd 2) is attached to a terminal.
pub fn stderrIsTty() bool {
    return std.c.isatty(std.posix.STDERR_FILENO) != 0;
}

/// Emit a warning at `warn` level: ANSI yellow on stderr when stderr is a TTY,
/// plain unescaped text when stderr is not a TTY and always plain text in the log file sink.
pub fn warnYellow(text: []const u8) void {
    if (!enabled(.warn)) return;
    const st = state_cell.get();
    if (st.stderr_enabled) {
        const io = std.Options.debug_io;
        const prev = io.swapCancelProtection(.blocked);
        defer _ = io.swapCancelProtection(prev);
        var stderr_buf: [64]u8 = undefined;
        const stderr = std.debug.lockStderr(&stderr_buf);
        defer std.debug.unlockStderr();
        const tty = stderrIsTty();
        if (tty) stderr.file_writer.interface.writeAll(ANSI_YELLOW) catch {};
        stderr.file_writer.interface.writeAll(text) catch {};
        if (tty) stderr.file_writer.interface.writeAll(ANSI_RESET) catch {};
        stderr.file_writer.interface.writeAll("\n") catch {};
    }
    if (!@atomicLoad(bool, &st.sink_active, .acquire)) return;
    var buf: [line_buf_len]u8 = undefined;
    var w = std.Io.Writer.fixed(buf[0 .. buf.len - truncation_marker.len]);
    if (w.print("{s}\n", .{text})) |_| {
        writeToSink(w.buffered());
    } else |_| {
        const kept = utf8Floor(w.buffered(), w.buffered().len);
        @memcpy(buf[kept..][0..truncation_marker.len], truncation_marker);
        writeToSink(buf[0 .. kept + truncation_marker.len]);
    }
}

pub inline fn err(comptime fmt: []const u8, args: anytype) void {
    if (@backingInt(state_cell.get().current_level) >= @backingInt(Level.err)) {
        emit(fmt, args);
    }
}

pub inline fn debug(comptime fmt: []const u8, args: anytype) void {
    if (@backingInt(state_cell.get().current_level) >= @backingInt(Level.debug)) {
        @branchHint(.unlikely);
        emit(fmt, args);
    }
}

/// Would a line at `level` be written? Ask first when the arguments are costly to build.
pub fn enabled(level: Level) bool {
    return @backingInt(state_cell.get().current_level) >= @backingInt(level);
}

/// `info`/`debug`/`warn` with the level chosen at runtime.
pub inline fn atLevel(level: Level, comptime fmt: []const u8, args: anytype) void {
    if (enabled(level)) emit(fmt, args);
}

/// Appends `text` to `out[n..]` as one double-quoted, escaped literal of at most `cap` source bytes,
/// never cut inside a multi-byte sequence. Returns the new length; `n` when the literal does not fit.
pub fn appendQuoted(out: []u8, n: usize, text: []const u8, cap: usize) usize {
    const end = utf8Floor(text, cap);
    var w = n;
    if (w + 2 > out.len) return n;
    out[w] = '"';
    w += 1;
    const body_start = w;
    for (text[0..end]) |c| {
        var one = [_]u8{if (c < 0x20) ' ' else c};
        const esc: []const u8 = switch (c) {
            '"' => "\\\"",
            '\\' => "\\\\",
            '\n' => "\\n",
            '\r' => "\\r",
            '\t' => "\\t",
            else => one[0..1],
        };
        if (w + esc.len + 1 > out.len) {
            w = body_start + utf8Floor(out[body_start..w], w - body_start);
            break;
        }
        @memcpy(out[w..][0..esc.len], esc);
        w += esc.len;
    }
    out[w] = '"';
    return w + 1;
}

// ── Tests ──

const testing = std.testing;

test "Level.fromString valid levels" {
    try testing.expectEqual(Level.err, Level.fromString("error").?);
    try testing.expectEqual(Level.warn, Level.fromString("warn").?);
    try testing.expectEqual(Level.info, Level.fromString("info").?);
    try testing.expectEqual(Level.debug, Level.fromString("debug").?);
}

test "Level.fromString invalid returns null" {
    try testing.expect(Level.fromString("verbose") == null);
    try testing.expect(Level.fromString("") == null);
    try testing.expect(Level.fromString("INFO") == null);
}

test "Level ordering" {
    // err < warn < info < debug
    try testing.expect(@backingInt(Level.err) < @backingInt(Level.warn));
    try testing.expect(@backingInt(Level.warn) < @backingInt(Level.info));
    try testing.expect(@backingInt(Level.info) < @backingInt(Level.debug));
}

test "setLevel changes current level" {
    const original = getLevel();
    defer setLevel(original); // restore

    setLevel(.debug);
    try testing.expectEqual(Level.debug, getLevel());
    try testing.expect(isDebug());
    setLevel(.err);
    try testing.expectEqual(Level.err, getLevel());
    try testing.expect(!isDebug());
}

test "defaultLogPath is per-port under ~/.sushi/logs" {
    var buf: [256]u8 = undefined;
    const p = try defaultLogPath(&buf, "/Users/x", 12345);
    try testing.expectEqualStrings("/Users/x/.sushi/logs/sushi-12345.log", p);
    // Per-port: the app's server and a test server never share a file.
    const q = try defaultLogPath(&buf, "/Users/x", 8098);
    try testing.expectEqualStrings("/Users/x/.sushi/logs/sushi-8098.log", q);
}

test "shouldRotate: caps growth, never loops on an oversized first line" {
    try testing.expect(!shouldRotate(0, 100, 1000)); // empty file: always accept
    try testing.expect(!shouldRotate(900, 100, 1000)); // exactly at the cap
    try testing.expect(shouldRotate(901, 100, 1000)); // one past
    try testing.expect(!shouldRotate(5000, 100, 0)); // 0 = rotation disabled
    // A single line larger than the whole cap is written to an empty file
    // rather than rotating forever.
    try testing.expect(!shouldRotate(0, 999_999, 1000));
}

// NOTE: the sink is a process-global singleton, so every assertion about it
// lives in ONE test — the build runner executes tests in parallel and two
// tests calling `openFile` would fight over `sink_fd`.
test "file sink: writes lines, honors level, survives reopen, rotates at the cap" {
    const dir = "/tmp/sushi-logtest";
    const path = dir ++ "/s.log";
    _ = std.c.mkdir(dir, @as(std.c.mode_t, 0o755));
    _ = std.c.unlink(path);
    _ = std.c.unlink(path ++ ".1");
    defer {
        closeFile();
        _ = std.c.unlink(path);
        _ = std.c.unlink(path ++ ".1");
    }

    const original = getLevel();
    defer setLevel(original);
    setLevel(.info);
    const original_stderr = state_cell.get().stderr_enabled;
    state_cell.get().stderr_enabled = false; // this test drives info/debug for real
    defer state_cell.get().stderr_enabled = original_stderr;

    // No sink yet -> nothing on disk, and filePath reports that.
    try testing.expect(filePath() == null);

    try openFile(path, 0); // rotation disabled
    try testing.expectEqualStrings(path, filePath().?);
    info("hello {d}\n", .{42});
    info("second line\n", .{});
    // Below the threshold: stderr and disk both stay quiet.
    debug("this must not reach disk\n", .{});
    closeFile();
    try testing.expect(filePath() == null);

    var buf: [4096]u8 = undefined;
    const n = readFileForTest(path, &buf);
    try testing.expect(std.mem.indexOf(u8, buf[0..n], "hello 42\n") != null);
    try testing.expect(std.mem.indexOf(u8, buf[0..n], "second line\n") != null);
    try testing.expect(std.mem.indexOf(u8, buf[0..n], "must not reach disk") == null);

    // Reopening appends rather than truncating: history survives a restart.
    try openFile(path, 0);
    info("after restart\n", .{});
    closeFile();
    const n2 = readFileForTest(path, &buf);
    try testing.expect(std.mem.indexOf(u8, buf[0..n2], "hello 42\n") != null);
    try testing.expect(std.mem.indexOf(u8, buf[0..n2], "after restart\n") != null);

    // A tiny cap forces a rotation; the old bytes land in `.log.1`.
    try openFile(path, 64);
    var i: usize = 0;
    while (i < 40) : (i += 1) info("filler line {d}\n", .{i});
    closeFile();
    const live = readFileForTest(path, &buf);
    try testing.expect(live > 0);
    try testing.expect(live <= 64 + 32); // bounded: the last line may overshoot
    var buf2: [4096]u8 = undefined;
    try testing.expect(readFileForTest(path ++ ".1", &buf2) > 0); // rotated backup exists

    // Nested parents are created: the real default path is
    // ~/.sushi/logs/… and BOTH components can be missing on a fresh HOME.
    const deep = "/tmp/sushi-logtest/a/b/c/deep.log";
    defer {
        closeFile();
        _ = std.c.unlink(deep);
        _ = std.c.rmdir("/tmp/sushi-logtest/a/b/c");
        _ = std.c.rmdir("/tmp/sushi-logtest/a/b");
        _ = std.c.rmdir("/tmp/sushi-logtest/a");
    }
    try openFile(deep, 0);
    info("deep\n", .{});
    closeFile();
    try testing.expect(readFileForTest(deep, &buf2) > 0);

    // An overlong line is clipped and SAYS SO — a silently-clipped model dump
    // must never read as the model's actual output.
    _ = std.c.unlink(deep);
    try openFile(deep, 0);
    const huge: [line_buf_len + 500]u8 = @splat('x');
    info("{s}\n", .{huge});
    closeFile();
    var big: [line_buf_len * 2]u8 = undefined;
    const wrote = readFileForTest(deep, &big);
    const stamp = std.mem.indexOfScalar(u8, big[0..wrote], ' ').? + 1;
    try testing.expectEqual(@as(usize, line_buf_len), wrote - stamp); // the line never exceeds the buffer
    try testing.expect(std.mem.endsWith(u8, big[0..wrote], truncation_marker));
}

test "file sink: each line starts with the time since the sink's clock started, a write of several lines is stamped line by line and a line written in parts once" {
    const path = "/tmp/sushi-logtest-stamp.log";
    _ = std.c.unlink(path);
    defer {
        closeFile();
        _ = std.c.unlink(path);
    }
    const original = getLevel();
    defer setLevel(original);
    setLevel(.info);
    const original_stderr = state_cell.get().stderr_enabled;
    state_cell.get().stderr_enabled = false;
    defer state_cell.get().stderr_enabled = original_stderr;
    const original_origin = state_cell.get().clock_origin_ms;
    defer {
        test_seam_cells.state().log_clock_ms = null;
        state_cell.get().clock_origin_ms = original_origin;
    }
    state_cell.get().clock_origin_ms = null;

    test_seam_cells.state().log_clock_ms = 5_000;
    try openFile(path, 0);
    info("[load] first\n", .{});
    test_seam_cells.state().log_clock_ms = 6_083;
    info("[stop] one\n  detail of one\n", .{});
    test_seam_cells.state().log_clock_ms = 65_007;
    info("POST /v1/chat", .{});
    test_seam_cells.state().log_clock_ms = 65_009;
    info(" completions\n", .{});
    warnYellow("careful");
    closeFile();

    var buf: [1024]u8 = undefined;
    const n = readFileForTest(path, &buf);
    try testing.expectEqualStrings(
        \\0.000 [load] first
        \\1.083 [stop] one
        \\1.083   detail of one
        \\60.007 POST /v1/chat completions
        \\60.009 careful
        \\
    , buf[0..n]);
}

test "file sink: rotation starts the fresh file with a timestamp and empty writes are ignored" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/rot.log", .{dir});
    defer closeFile();

    const original = getLevel();
    defer setLevel(original);
    setLevel(.info);
    const original_stderr = state_cell.get().stderr_enabled;
    state_cell.get().stderr_enabled = false;
    defer state_cell.get().stderr_enabled = original_stderr;
    const original_origin = state_cell.get().clock_origin_ms;
    defer {
        test_seam_cells.state().log_clock_ms = null;
        state_cell.get().clock_origin_ms = original_origin;
    }
    state_cell.get().clock_origin_ms = null;

    test_seam_cells.state().log_clock_ms = 1_000;
    try openFile(path, 16);
    info("partial", .{});
    writeToSink("");
    test_seam_cells.state().log_clock_ms = 2_250;
    // Exceeds the 16-byte cap, forcing rotation after a non-newline-terminated write.
    info("after-rotate-line\n", .{});
    closeFile();

    const fresh = try tmp.dir.readFileAlloc(testing.io, "rot.log", testing.allocator, .limited(4096));
    defer testing.allocator.free(fresh);
    try testing.expectEqualStrings("1.250 after-rotate-line\n", fresh);
}

fn readFileForTest(path: [*:0]const u8, buf: []u8) usize {
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return 0;
    defer _ = std.c.close(fd);
    const n = std.c.read(fd, buf.ptr, buf.len);
    return if (n > 0) @intCast(n) else 0;
}

test "enabled/atLevel: the level check a caller can ask BEFORE building its arguments" {
    const original = getLevel();
    defer setLevel(original);
    const original_stderr = state_cell.get().stderr_enabled;
    state_cell.get().stderr_enabled = false; // this test drives atLevel for real
    defer state_cell.get().stderr_enabled = original_stderr;

    setLevel(.info);
    try testing.expect(enabled(.err));
    try testing.expect(enabled(.warn));
    try testing.expect(enabled(.info));
    try testing.expect(!enabled(.debug));

    setLevel(.warn);
    try testing.expect(enabled(.warn));
    try testing.expect(!enabled(.info));
    try testing.expect(!enabled(.debug));

    setLevel(.debug);
    inline for (.{ Level.err, Level.warn, Level.info, Level.debug }) |lv| {
        try testing.expect(enabled(lv));
    }

    setLevel(.info);
    atLevel(.debug, "suppressed {d}\n", .{1});
    atLevel(.info, "written {d}\n", .{2});
}

test "warnYellow: ANSI yellow on TTY, plain text on non-TTY and in the log file sink" {
    var buf: [256]u8 = undefined;
    const msg = "warning: --ssd-budget-gb is deprecated; switch to --memory-budget-gb";
    const tty_line = formatYellowLine(&buf, msg, true);
    try testing.expectEqualStrings("\x1b[33mwarning: --ssd-budget-gb is deprecated; switch to --memory-budget-gb\x1b[0m\n", tty_line);
    const plain_line = formatYellowLine(&buf, msg, false);
    try testing.expectEqualStrings("warning: --ssd-budget-gb is deprecated; switch to --memory-budget-gb\n", plain_line);
    try testing.expect(std.mem.indexOfScalar(u8, plain_line, '\x1b') == null);

    // File sink always receives plain unescaped text (never ANSI escape codes), even when warnYellow is called.
    const path = "/tmp/sushi-logtest-yellow.log";
    defer {
        closeFile();
        _ = std.c.unlink(path);
    }
    _ = std.c.unlink(path);
    const original = getLevel();
    defer setLevel(original);
    setLevel(.warn);
    try openFile(path, 0);
    warnYellow(msg);
    closeFile();
    var file_buf: [512]u8 = undefined;
    const n = readFileForTest(path, &file_buf);
    // After the line's stamp.
    const text = file_buf[std.mem.indexOfScalar(u8, file_buf[0..n], ' ').? + 1 .. n];
    try testing.expectEqualStrings("warning: --ssd-budget-gb is deprecated; switch to --memory-budget-gb\n", text);
    try testing.expect(std.mem.indexOfScalar(u8, file_buf[0..n], '\x1b') == null);
}

test "openFile rejects empty paths and paths leaving no room for the .1 rotation suffix and NUL" {
    try expectError(error.InvalidLogPath, openFile("", 0));
    const cap = state_cell.get().sink_path_buf.len;
    var over: [cap]u8 = @splat('a');
    @memcpy(over[0..10], "/dev/null/");
    try expectError(error.OpenLogFileFailed, openFile(over[0 .. cap - 3], 1024));
    try expectError(error.InvalidLogPath, openFile(over[0 .. cap - 2], 1024));
    try expectError(error.InvalidLogPath, openFile(over[0 .. cap - 1], 1024));
    try expectError(error.InvalidLogPath, openFile(&over, 1024));
}

fn expectErasedParity(comptime fmt: []const u8, args: anytype) !void {
    const Args = @TypeOf(args);
    const compiled = comptime compilePlan(fmt, Args) orelse
        @compileError("expected erased plan for fmt: " ++ fmt);
    var std_buf: [4096]u8 = undefined;
    const expected = try std.fmt.bufPrint(&std_buf, fmt, args);

    var erased_buf: [4096]u8 = undefined;
    var w = std.Io.Writer.fixed(&erased_buf);
    if (comptime compiled.slots.len == 0) {
        try w.writeAll(compiled.plan.tail);
    } else {
        var arg_buf: [compiled.slots.len]Arg = undefined;
        const args_info = @typeInfo(Args).@"struct";
        inline for (compiled.slots, 0..) |slot, k| {
            const field_name = args_info.field_names[slot.arg_index];
            const FieldType = args_info.field_types[slot.arg_index];
            arg_buf[k] = if (@typeInfo(FieldType) == .array)
                if (comptime args_info.field_attrs[slot.arg_index].@"comptime") blk: {
                    const arr: FieldType = @field(args, field_name);
                    break :blk .{ .str = &arr };
                } else .{ .str = &@field(args, field_name) }
            else
                packValue(compiled.plan.segments[k].spec.kind, @field(args, field_name));
        }
        const plan: Plan = compiled.plan;
        try writeFormatted(&w, &plan, &arg_buf);
    }
    try testing.expectEqualStrings(expected, w.buffered());
}

test "erased formatter parity: integers, bases, padding, alignment and extremes" {
    try expectErasedParity("{d} {d} {d} {d}", .{
        @as(u0, 0),
        @as(u8, 255),
        @as(u64, std.math.maxInt(u64)),
        @as(usize, 123456),
    });
    try expectErasedParity("{d} {d} {d} {d}", .{
        @as(i8, -128),
        @as(i32, 0),
        @as(i64, std.math.minInt(i64)),
        @as(i64, std.math.maxInt(i64)),
    });
    try expectErasedParity("{d} {d} {d}", .{ 0, 42, -42 });
    // Signed vs unsigned vs comptime_int width/padding (+ sign rule on signed positive ints).
    try expectErasedParity("{d:0>3}|{d:>6}|{d:<6}|{d:^6}|{d:_>5}", .{
        @as(u32, 7),
        @as(u32, 42),
        @as(u32, 42),
        @as(u32, 42),
        @as(u32, 9),
    });
    try expectErasedParity("{d:0>3}|{d:>6}|{d:<6}|{d:^6}|{d:0>4}", .{
        @as(i32, 7),
        @as(i32, 42),
        @as(i32, -42),
        @as(i32, 0),
        @as(i32, -7),
    });
    try expectErasedParity("{d:0>4}|{d:0>4}", .{ 5, -5 });
    // Hex, binary, octal, uppercase/lowercase, byte slices as hex.
    try expectErasedParity("{x}|{X}|{x:0>8}|{X:0>16}|{b}|{o}", .{
        @as(u32, 0xdeadbeef),
        @as(u32, 0xdeadbeef),
        @as(u32, 0x42),
        @as(u64, std.math.maxInt(u64)),
        @as(u8, 0b1010_0101),
        @as(u16, 0o755),
    });
    try expectErasedParity("{x}|{X}", .{ @as(i32, -0x2a), @as(i64, std.math.minInt(i64)) });
    const raw_bytes = [_]u8{ 0x00, 0x0f, 0xab, 0xff };
    try expectErasedParity("{x}|{X}|{x}", .{ raw_bytes[0..], &raw_bytes, raw_bytes });
}

test "erased formatter parity: floats (f32/f64), precisions, scientific, NaN and Inf" {
    const f32_v: f32 = 0.1;
    const f64_v: f64 = 3.141592653589793;
    try expectErasedParity("{d}|{d:.0}|{d:.1}|{d:.2}|{d:.3}|{d:.4}|{d:.5}|{d:.6}", .{
        f64_v, f64_v, f64_v, f64_v, f64_v, f64_v, f64_v, f64_v,
    });
    try expectErasedParity("{d}|{d:.0}|{d:.2}|{d:.6}|{d:>10.2}", .{
        f32_v, f32_v, f32_v, f32_v, f32_v,
    });
    try expectErasedParity("{e}|{e:.3}|{e:.6}|{E:.2}|{e}|{e:.3}", .{
        f64_v, f64_v, f64_v, f64_v, f32_v, f32_v,
    });
    const zero_neg: f64 = -0.0;
    const nan64: f64 = std.math.nan(f64);
    const inf64: f64 = std.math.inf(f64);
    const ninf64: f64 = -std.math.inf(f64);
    const nan32: f32 = std.math.nan(f32);
    const inf32: f32 = std.math.inf(f32);
    try expectErasedParity("{d}|{d:.2}|{d}|{d}|{d}|{d}|{e}", .{
        zero_neg, zero_neg, nan64, inf64, ninf64, nan32, inf32,
    });
}

test "erased formatter parity: strings, tags, enums, errors, bools, optionals, chars, braces" {
    const slice: []const u8 = "hello";
    const sent: [:0]const u8 = "sentinel";
    const ptr_z: *const [4:0]u8 = "four";
    const arr_raw = [_]u8{ 'a', 0, 'b' };
    var arr_rt = [_]u8{ 'r', 't', 0, '!' };
    const ptr_arr: *const [3]u8 = &arr_raw;
    const many_z: [*:0]const u8 = "cstr";
    const c_ptr: [*c]const u8 = "cptr";
    try expectErasedParity("{s}|{s:>8}|{s:<8}|{s:^8}|{s}|{s}|{s}|{s}|{s}|{s}|{s}", .{
        slice, slice, slice, slice, sent, ptr_z, arr_raw, arr_rt, ptr_arr, many_z, c_ptr,
    });
    _ = &arr_rt;

    const Color = enum(u8) { red = 1, green = 2 };
    const Tagged = union(enum) { a: u32, b: bool };
    const Err = error{ OutOfMemory, BrokenPipe };
    const color: Color = .green;
    const tagged: Tagged = .{ .a = 9 };
    const err_val: Err = error.BrokenPipe;
    try expectErasedParity("{t}|{t:>12}|{t}|{t}|{t}|{d}|{x}", .{
        color, color, err_val, .lit_tag, tagged, color, color,
    });
    try expectErasedParity("{}|{any}|{}|{}|{}|{}|{}|{}|{}", .{
        true, false, color, .lit_tag, err_val, {}, null, u32, @as(i32, -9),
    });

    const opt_none_i: ?i32 = null;
    const opt_some_i: ?i32 = -42;
    const opt_none_s: ?[]const u8 = null;
    const opt_some_s: ?[]const u8 = "ok";
    const opt_none_f: ?f64 = null;
    const opt_some_f: ?f64 = 1.25;
    const opt_none_b: ?bool = null;
    const opt_some_b: ?bool = true;
    const opt_none_e: ?Color = null;
    const opt_some_e: ?Color = .red;
    try expectErasedParity("{?d}|{?d}|{?d:0>4}|{?s}|{?s:>6}|{?d:.2}|{?d:.2}|{?}|{?}|{?t}|{?t}|{any}|{any}", .{
        opt_none_i,
        opt_some_i,
        opt_none_i,
        opt_none_s,
        opt_some_s,
        opt_none_f,
        opt_some_f,
        opt_none_b,
        opt_some_b,
        opt_none_e,
        opt_some_e,
        opt_none_i,
        opt_some_i,
    });

    try expectErasedParity("{c}|{c:>4}|{u}|{u}", .{ @as(u8, 'Z'), @as(u8, 'A'), @as(u21, 'x'), @as(u21, 0x2026) });
    try expectErasedParity("plain {{braces}} done", .{});
    try expectErasedParity("{{ {1s} before {0} and {0} }}", .{ @as(u32, 10), "two" });
    try expectErasedParity("named={[name]s} n={[n]d}", .{ .name = "sushi", .n = @as(u32, 7) });
}

test "erased formatter: exotic specifiers fall back to emitErased and match std.fmt byte-for-byte" {
    const Custom = struct {
        n: u32,
        pub fn format(self: @This(), w: *std.Io.Writer) std.Io.Writer.Error!void {
            try w.print("custom({d})", .{self.n});
        }
    };
    const Pair = struct { a: u8, b: u8 };
    const custom: Custom = .{ .n = 99 };
    const pair: Pair = .{ .a = 1, .b = 2 };
    const wide: u128 = 340282366920938463463374607431768211455;
    const nums = [_]u32{ 1, 2, 3 };

    try testing.expect(comptime compilePlan("{f}\n", @TypeOf(.{custom})) == null);
    try testing.expect(comptime compilePlan("{any}\n", @TypeOf(.{pair})) == null);
    try testing.expect(comptime compilePlan("{d}\n", @TypeOf(.{wide})) == null);
    try testing.expect(comptime compilePlan("{any}\n", @TypeOf(.{nums[0..]})) == null);
    try testing.expect(comptime compilePlan("{*}\n", @TypeOf(.{&custom})) == null);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/fallback.log", .{dir});
    defer closeFile();

    const original = getLevel();
    defer setLevel(original);
    setLevel(.info);
    const original_stderr = state_cell.get().stderr_enabled;
    state_cell.get().stderr_enabled = false;
    defer state_cell.get().stderr_enabled = original_stderr;
    const original_origin = state_cell.get().clock_origin_ms;
    defer {
        test_seam_cells.state().log_clock_ms = null;
        state_cell.get().clock_origin_ms = original_origin;
    }
    state_cell.get().clock_origin_ms = null;
    test_seam_cells.state().log_clock_ms = 1_000;

    try openFile(path, 0);
    info("f={f} pair={any} wide={d} nums={any}\n", .{ custom, pair, wide, nums[0..] });
    closeFile();

    const got = try tmp.dir.readFileAlloc(testing.io, "fallback.log", testing.allocator, .limited(4096));
    defer testing.allocator.free(got);
    var exp_buf: [512]u8 = undefined;
    const exp = try std.fmt.bufPrint(&exp_buf, "0.000 f={f} pair={any} wide={d} nums={any}\n", .{ custom, pair, wide, nums[0..] });
    try testing.expectEqualStrings(exp, got);

    // >16KB truncation on the erased literal fast-path matches the formatted path.
    const lit_path = try std.fmt.bufPrint(&path_buf, "{s}/trunc.log", .{dir});
    try openFile(lit_path, 0);
    const overlong: [line_buf_len + 128]u8 = @splat('y');
    emitLiteral(&overlong);
    closeFile();
    const trunc = try tmp.dir.readFileAlloc(testing.io, "trunc.log", testing.allocator, .limited(line_buf_len * 2));
    defer testing.allocator.free(trunc);
    const body = trunc[std.mem.indexOfScalar(u8, trunc, ' ').? + 1 ..];
    try testing.expectEqual(@as(usize, line_buf_len), body.len);
    try testing.expect(std.mem.endsWith(u8, body, truncation_marker));

    // >16KB truncation on multi-byte UTF-8 never splits a codepoint before `truncation_marker`.
    const utf8_path = try std.fmt.bufPrint(&path_buf, "{s}/trunc-utf8.log", .{dir});
    try openFile(utf8_path, 0);
    const body_cap = line_buf_len - truncation_marker.len;
    var utf8_overlong: [line_buf_len + 64]u8 = @splat('a');
    // Place 3-byte "。" (E3 80 82) starting at `body_cap - 1` so raw cut splits after E3.
    @memcpy(utf8_overlong[body_cap - 1 ..][0..3], "。");
    info("{s}\n", .{utf8_overlong[0..]});
    closeFile();
    const utf8_trunc = try tmp.dir.readFileAlloc(testing.io, "trunc-utf8.log", testing.allocator, .limited(line_buf_len * 2));
    defer testing.allocator.free(utf8_trunc);
    const utf8_body = utf8_trunc[std.mem.indexOfScalar(u8, utf8_trunc, ' ').? + 1 ..];
    try testing.expect(std.unicode.utf8ValidateSlice(utf8_body));
    try testing.expect(std.mem.endsWith(u8, utf8_body, truncation_marker));
    try testing.expectEqual(@as(usize, body_cap - 1 + truncation_marker.len), utf8_body.len);

    // >16KB truncation via `warnYellow` also trims 2-byte split of "。" (E3 80) and 3-byte split of "🍣" (F0 9F 8D).
    const wy_path = try std.fmt.bufPrint(&path_buf, "{s}/trunc-wy-utf8.log", .{dir});
    try openFile(wy_path, 0);
    var wy_overlong: [line_buf_len + 64]u8 = @splat('b');
    @memcpy(wy_overlong[body_cap - 2 ..][0..3], "。");
    warnYellow(&wy_overlong);
    var emoji_overlong: [line_buf_len + 64]u8 = @splat('c');
    @memcpy(emoji_overlong[body_cap - 3 ..][0..4], "🍣");
    warnYellow(&emoji_overlong);
    closeFile();
    const wy_trunc = try tmp.dir.readFileAlloc(testing.io, "trunc-wy-utf8.log", testing.allocator, .limited(line_buf_len * 4));
    defer testing.allocator.free(wy_trunc);
    try testing.expect(std.unicode.utf8ValidateSlice(wy_trunc));
    var wy_lines = std.mem.splitScalar(u8, std.mem.trimEnd(u8, wy_trunc, "\n"), '\n');
    const wy_l1 = wy_lines.next().?;
    const wy_l2 = wy_lines.next().?;
    try testing.expect(wy_lines.next() == null);
    const wy_b1 = wy_l1[std.mem.indexOfScalar(u8, wy_l1, ' ').? + 1 ..];
    const wy_b2 = wy_l2[std.mem.indexOfScalar(u8, wy_l2, ' ').? + 1 ..];
    try testing.expectEqual(@as(usize, body_cap - 2 + truncation_marker.len - 1), wy_b1.len);
    try testing.expectEqual(@as(usize, body_cap - 3 + truncation_marker.len - 1), wy_b2.len);
}

test "utf8Prefix: never splits multi-byte UTF-8 codepoints across ASCII, 2/3/4-byte, #1605 80-byte boundary, and malformed edges" {
    // Empty and pure ASCII.
    try testing.expectEqualStrings("", utf8Prefix("", 0));
    try testing.expectEqualStrings("", utf8Prefix("", 80));
    try testing.expectEqualStrings("", utf8Prefix("hello", 0));
    try testing.expectEqualStrings("he", utf8Prefix("hello", 2));
    try testing.expectEqualStrings("hello", utf8Prefix("hello", 5));
    try testing.expectEqualStrings("hello", utf8Prefix("hello", 80));

    // 2-byte UTF-8 ("é" = C3 A9).
    try testing.expectEqualStrings("", utf8Prefix("é", 0));
    try testing.expectEqualStrings("", utf8Prefix("é", 1));
    try testing.expectEqualStrings("é", utf8Prefix("é", 2));
    try testing.expectEqualStrings("a", utf8Prefix("aé", 2));
    try testing.expectEqualStrings("aé", utf8Prefix("aé", 3));

    // 3-byte UTF-8 ("。" = E3 80 82) at max_bytes = 0/1/2/3.
    try testing.expectEqualStrings("", utf8Prefix("。", 0));
    try testing.expectEqualStrings("", utf8Prefix("。", 1));
    try testing.expectEqualStrings("", utf8Prefix("。", 2));
    try testing.expectEqualStrings("。", utf8Prefix("。", 3));

    // Exact #1605 repro: 79 ASCII bytes + "。" (bytes 79, 80, 81) truncated at 80 bytes.
    const pad79: [79]u8 = @splat('a');
    const issue1605 = pad79 ++ "。tail".*;
    const got79 = utf8Prefix(&issue1605, 79);
    const got80 = utf8Prefix(&issue1605, 80);
    const got81 = utf8Prefix(&issue1605, 81);
    const got82 = utf8Prefix(&issue1605, 82);
    try testing.expectEqualStrings(&pad79, got79);
    try testing.expectEqualStrings(&pad79, got80);
    try testing.expectEqualStrings(&pad79, got81);
    try testing.expectEqualStrings(&(pad79 ++ "。".*), got82);
    for ([_][]const u8{ got79, got80, got81, got82 }) |out| {
        try testing.expect(std.unicode.utf8ValidateSlice(out));
    }

    // 4-byte emoji ("🍣" = F0 9F 8D A3) at 0/1/2/3/4 and straddling byte 80.
    try testing.expectEqualStrings("", utf8Prefix("🍣", 0));
    try testing.expectEqualStrings("", utf8Prefix("🍣", 1));
    try testing.expectEqualStrings("", utf8Prefix("🍣", 2));
    try testing.expectEqualStrings("", utf8Prefix("🍣", 3));
    try testing.expectEqualStrings("🍣", utf8Prefix("🍣", 4));
    const pad77: [77]u8 = @splat('b');
    const emoji80 = pad77 ++ "🍣!".*;
    try testing.expectEqualStrings(&pad77, utf8Prefix(&emoji80, 77));
    try testing.expectEqualStrings(&pad77, utf8Prefix(&emoji80, 78));
    try testing.expectEqualStrings(&pad77, utf8Prefix(&emoji80, 79));
    try testing.expectEqualStrings(&pad77, utf8Prefix(&emoji80, 80));
    try testing.expectEqualStrings(&(pad77 ++ "🍣".*), utf8Prefix(&emoji80, 81));

    // Exhaustive sweep: every cut of a mixed 1/2/3/4-byte valid UTF-8 string stays valid UTF-8.
    const mixed = "Hi é こんにちは。🍣世界!";
    for (0..mixed.len + 3) |lim| {
        const out = utf8Prefix(mixed, lim);
        try testing.expect(out.len <= @min(mixed.len, lim));
        try testing.expect(std.unicode.utf8ValidateSlice(out));
    }

    // Malformed high-byte and stray continuation edge cases never panic or emit half-sequences.
    try testing.expectEqualStrings("a", utf8Prefix("a\xff", 2));
    try testing.expectEqualStrings("a", utf8Prefix("a\xc0\xaf", 3));
    try testing.expectEqualStrings("a", utf8Prefix("a\xe0\x80\x80", 4));
    try testing.expectEqualStrings("a", utf8Prefix("a\xed\xa0\x80", 4));
    try testing.expectEqualStrings("a", utf8Prefix("a\xf4\x90\x80\x80", 5));
    try testing.expectEqualStrings("a", utf8Prefix("a\xe3\x80", 3));
    try testing.expectEqualStrings("a", utf8Prefix("a\xf0\x9f\x8d", 4));
    try testing.expectEqualStrings("", utf8Prefix("\x80\x80\x80\x80\x80", 5));
    const stray100: [100]u8 = @splat(0x80);
    try testing.expectEqualStrings("", utf8Prefix(&stray100, stray100.len));
    try testing.expectEqualStrings("a", utf8Prefix("a\x80\x80\x80\x80\x80", 6));
    try testing.expectEqualStrings("é", utf8Prefix("é\x80\x80", 4));
    try testing.expectEqualStrings("é", utf8Prefix("é\xe3", 3));

    // `appendQuoted` never splits multi-byte UTF-8 on either `cap` OR tight `out` buffer overflow.
    const quoted_src = "a\"。🍣!";
    var qbuf: [32]u8 = undefined;
    for (0..qbuf.len + 1) |out_len| {
        const written = appendQuoted(qbuf[0..out_len], 0, quoted_src, 96);
        try testing.expect(written <= out_len);
        const slice = qbuf[0..written];
        try testing.expect(std.unicode.utf8ValidateSlice(slice));
        if (out_len < 2) {
            try testing.expectEqual(@as(usize, 0), written);
        } else {
            try testing.expect(slice.len >= 2 and slice[0] == '"' and slice[slice.len - 1] == '"');
        }
    }
    const q_dangling = appendQuoted(&qbuf, 0, "ab\xe3", 96);
    try testing.expectEqualStrings("\"ab\"", qbuf[0..q_dangling]);
    const q_tight = appendQuoted(qbuf[0..6], 0, "ab。", 96);
    try testing.expectEqualStrings("\"ab\"", qbuf[0..q_tight]);

    // End-to-end `infoPreview` into a log file sink: exact #1605 79-ASCII + "。" boundary.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(testing.io, ".", testing.allocator);
    defer testing.allocator.free(dir);
    var path_buf: [512]u8 = undefined;
    const prev_path = try std.fmt.bufPrint(&path_buf, "{s}/preview.log", .{dir});

    const original = getLevel();
    defer setLevel(original);
    setLevel(.info);
    const original_stderr = state_cell.get().stderr_enabled;
    state_cell.get().stderr_enabled = false;
    defer state_cell.get().stderr_enabled = original_stderr;
    const original_origin = state_cell.get().clock_origin_ms;
    defer {
        closeFile();
        test_seam_cells.state().log_clock_ms = null;
        state_cell.get().clock_origin_ms = original_origin;
    }
    state_cell.get().clock_origin_ms = null;
    test_seam_cells.state().log_clock_ms = 1_000;

    try openFile(prev_path, 0);
    infoPreview(&issue1605);
    const pad77c: [77]u8 = @splat('c');
    const exact80 = pad77c ++ "。".*;
    infoPreview(&exact80);
    closeFile();

    const logged = try tmp.dir.readFileAlloc(testing.io, "preview.log", testing.allocator, .limited(4096));
    defer testing.allocator.free(logged);
    try testing.expect(std.unicode.utf8ValidateSlice(logged));
    const want = "0.000   > \"" ++ pad79 ++ "...\"\n0.000   > \"" ++ exact80 ++ "\"\n";
    try testing.expectEqualStrings(want, logged);
}
