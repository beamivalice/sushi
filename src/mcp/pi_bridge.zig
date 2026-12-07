//! Shared `omp` / `pi` `--mode rpc` subprocess worker bridge for `sushi mcp`.
//!
//! Spawns isolated `omp` or `pi` coding-agent workers pointed at a Sushi OpenAI-compatible
//! server via an ephemeral per-worker `PI_CODING_AGENT_DIR` / `OMP_CODING_AGENT_DIR` containing
//! `models.json` (for `pi`) and `models.yml` (for `omp`, mode 0600 so API keys never appear in `ps` argv).
//!
//! Protocol compatibility (verified against `omp` v19.4.7 and `pi` v1.8.0):
//! - Outgoing JSONL commands (strict `\n` framing): `prompt` (with `"streamingBehavior":"followUp"`
//!   for follow-ups so both `pi` and `omp` start immediately when idle OR queue when streaming),
//!   `steer`, `abort`, plus automatic cancellation responses to blocking `extension_ui_request` dialogs.
//! - Incoming JSONL events: `response`, `agent_start`, `turn_start`, `message_start`,
//!   `message_update` (`text_delta`/`text_end`/`error`), `message_end`, `tool_execution_start`,
//!   `tool_execution_end`, `turn_end`, `agent_end`, `agent_settled` (`pi`).
//!
//! Process hygiene & 0% idle CPU:
//! - Every worker runs in its own process group (`pgid = 0`), confined to a workspace `cwd`
//!   verified via `repl_tools.confinePath`.
//! - Dedicated stdout & stderr drain threads take exclusive FD ownership on spawn (zero double-close).
//! - Child stdin pipes set `F_SETNOSIGPIPE` on Darwin; per-worker `terminate_mu` serializes teardown.
//! - Exit reaping uses macOS `kqueue(EVFILT_PROC, NOTE_EXIT)` synchronized with `waitpid(WNOHANG)`
//!   under `reap_mu` (0% CPU while waiting, instant exit wakeup, zero PID-reuse races or zombies).
//! - `status(wait_ms)` binds `CancelSlot.bindWake` to `state_cv` so waits sleep for full remaining
//!   time at 0% CPU with immediate cancellation & shutdown wakeup.
const std = @import("std");
const builtin = @import("builtin");
const posix = std.posix;
const json_text = @import("../text/json_text.zig");
const repl_tools = @import("../repl_tools.zig");
const mcp_http = @import("http_client.zig");

pub const MAX_WORKERS: usize = 64;
pub const MAX_RECENT_EVENTS: usize = 64;
pub const MAX_EVENT_FIELD_BYTES: usize = 160;
pub const MAX_ASSISTANT_TEXT_BYTES: usize = 128 * 1024;
pub const MAX_STDERR_TAIL_BYTES: usize = 8 * 1024;
pub const MAX_RPC_LINE_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_WAIT_MS: u64 = 30_000;

pub const WorkerState = enum {
    running,
    idle,
    exited,
    @"error",

    pub fn name(self: WorkerState) []const u8 {
        return switch (self) {
            .running => "running",
            .idle => "idle",
            .exited => "exited",
            .@"error" => "error",
        };
    }
};

pub const AgentFlavor = enum {
    omp,
    pi,
    generic,

    pub fn detect(exe_path: []const u8) AgentFlavor {
        const base = std.fs.path.basename(exe_path);
        if (std.mem.eql(u8, base, "omp")) return .omp;
        if (std.mem.eql(u8, base, "pi")) return .pi;
        return .generic;
    }
};

pub const SpawnRequest = struct {
    prompt: []const u8,
    agent: ?[]const u8 = null,
    cwd: ?[]const u8 = null,
    model: ?[]const u8 = null,
    tools: ?[]const u8 = null,
    thinking: ?[]const u8 = null,
    system_prompt: ?[]const u8 = null,
    append_system_prompt: ?[]const u8 = null,
};

const DiscoveredModel = struct {
    id: []const u8,
    context_window: u64 = 32768,
    max_tokens: u64 = 8192,
    vision: bool = false,
};

var ephemeral_seq: std.atomic.Value(u64) = .init(0);

/// Truncates `s` to at most `max_bytes` without splitting a multi-byte UTF-8 codepoint.
fn truncateUtf8(s: []const u8, max_bytes: usize) []const u8 {
    if (s.len <= max_bytes) return s;
    var end = max_bytes;
    while (end > 0 and (s[end] & 0xC0) == 0x80) : (end -= 1) {}
    return s[0..end];
}

fn decodeWaitStatus(status: c_int) i32 {
    const ustatus: u32 = @bitCast(status);
    if (std.c.W.IFEXITED(ustatus)) {
        return @intCast(std.c.W.EXITSTATUS(ustatus));
    }
    if (std.c.W.IFSIGNALED(ustatus)) {
        return -@as(i32, @intCast(@backingInt(std.c.W.TERMSIG(ustatus))));
    }
    return -1;
}

const Worker = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    id: []u8,
    agent_exe: []u8,
    flavor: AgentFlavor,
    cwd: []u8,
    model: []u8,
    ephemeral_dir: []u8,

    pid: posix.pid_t,
    reap_mu: std.Io.Mutex = .init,
    reaped: bool = false,

    terminate_mu: std.Io.Mutex = .init,

    stdin_mu: std.Io.Mutex = .init,
    stdin_file: ?std.Io.File = null,
    cmd_seq: u64 = 0,

    // Held only until transferred by value into reader threads (immediately nulled on handoff).
    stdout_file: ?std.Io.File = null,
    stderr_file: ?std.Io.File = null,

    stdout_thread: ?std.Thread = null,
    stderr_thread: ?std.Thread = null,

    state_mu: std.Io.Mutex = .init,
    state_cv: std.Io.Condition = .init,
    state: WorkerState = .running,
    run_had_error: bool = false,
    aborted: bool = false,
    exit_code: ?i32 = null,
    turns: u64 = 0,
    tool_calls: u64 = 0,
    active_tool: ?[]u8 = null,
    last_error: ?[]u8 = null,
    latest_assistant_text: std.ArrayList(u8) = .empty,
    stream_text_buf: std.ArrayList(u8) = .empty,
    recent_events: std.ArrayList([]u8) = .empty,
    stderr_tail: std.ArrayList(u8) = .empty,

    fn closeStdin(self: *Worker) void {
        self.stdin_mu.lockUncancelable(self.io);
        defer self.stdin_mu.unlock(self.io);
        if (self.stdin_file) |f| {
            f.close(self.io);
            self.stdin_file = null;
        }
    }

    fn writeStdinLine(self: *Worker, line: []const u8) !void {
        self.stdin_mu.lockUncancelable(self.io);
        defer self.stdin_mu.unlock(self.io);
        const f = self.stdin_file orelse return error.WorkerNotRunning;
        const fd = f.handle;
        try writeAllFd(fd, line);
        try writeAllFd(fd, "\n");
    }

    fn nextCmdId(self: *Worker, prefix: []const u8) ![]u8 {
        self.stdin_mu.lockUncancelable(self.io);
        self.cmd_seq += 1;
        const seq = self.cmd_seq;
        self.stdin_mu.unlock(self.io);
        return std.fmt.allocPrint(self.allocator, "{s}-{d}", .{ prefix, seq });
    }

    fn sendCommand(self: *Worker, cmd_type: []const u8, message: ?[]const u8, streaming_behavior: ?[]const u8) ![]u8 {
        const cid = try self.nextCmdId(cmd_type);
        errdefer self.allocator.free(cid);
        const payload = if (message) |m| blk: {
            if (streaming_behavior) |sb| {
                break :blk try std.fmt.allocPrint(
                    self.allocator,
                    "{{\"id\":{f},\"type\":{f},\"message\":{f},\"streamingBehavior\":{f}}}",
                    .{
                        json_text.Str{ .s = cid },
                        json_text.Str{ .s = cmd_type },
                        json_text.Str{ .s = m },
                        json_text.Str{ .s = sb },
                    },
                );
            }
            break :blk try std.fmt.allocPrint(
                self.allocator,
                "{{\"id\":{f},\"type\":{f},\"message\":{f}}}",
                .{ json_text.Str{ .s = cid }, json_text.Str{ .s = cmd_type }, json_text.Str{ .s = m } },
            );
        } else try std.fmt.allocPrint(
            self.allocator,
            "{{\"id\":{f},\"type\":{f}}}",
            .{ json_text.Str{ .s = cid }, json_text.Str{ .s = cmd_type } },
        );
        defer self.allocator.free(payload);
        try self.writeStdinLine(payload);
        return cid;
    }

    /// Appends an already-valid, bounded JSON event string to the ring buffer (never slices raw JSON).
    fn pushEventLocked(self: *Worker, valid_event_json: []const u8) void {
        const copy = self.allocator.dupe(u8, valid_event_json) catch return;
        if (self.recent_events.items.len >= MAX_RECENT_EVENTS) {
            self.allocator.free(self.recent_events.items[0]);
            _ = self.recent_events.orderedRemove(0);
        }
        self.recent_events.append(self.allocator, copy) catch {
            self.allocator.free(copy);
        };
    }

    fn setLastErrorLocked(self: *Worker, msg: []const u8) void {
        if (self.last_error) |old| self.allocator.free(old);
        const capped = truncateUtf8(msg, 1024);
        self.last_error = self.allocator.dupe(u8, capped) catch null;
    }

    fn setActiveToolLocked(self: *Worker, tool_name: ?[]const u8) void {
        if (self.active_tool) |old| self.allocator.free(old);
        self.active_tool = if (tool_name) |tn| self.allocator.dupe(u8, truncateUtf8(tn, MAX_EVENT_FIELD_BYTES)) catch null else null;
    }

    fn appendBounded(allocator: std.mem.Allocator, list: *std.ArrayList(u8), chunk: []const u8, cap: usize) void {
        if (list.items.len >= cap) return;
        const take = truncateUtf8(chunk, cap - list.items.len);
        list.appendSlice(allocator, take) catch {};
    }

    fn handleRpcLine(self: *Worker, line: []const u8) void {
        const a = self.allocator;
        var parsed = std.json.parseFromSlice(std.json.Value, a, line, .{}) catch return;
        defer parsed.deinit();
        if (parsed.value != .object) return;
        const obj = parsed.value.object;
        const typ_val = obj.get("type") orelse return;
        if (typ_val != .string) return;
        const typ = typ_val.string;

        // Auto-cancel blocking extension UI prompts so headless RPC workers never hang.
        if (std.mem.eql(u8, typ, "extension_ui_request")) {
            const method_v = obj.get("method") orelse return;
            const id_v = obj.get("id") orelse return;
            if (method_v == .string and id_v == .string) {
                const m = method_v.string;
                if (std.mem.eql(u8, m, "select") or std.mem.eql(u8, m, "confirm") or
                    std.mem.eql(u8, m, "input") or std.mem.eql(u8, m, "editor"))
                {
                    const resp = std.fmt.allocPrint(
                        a,
                        "{{\"type\":\"extension_ui_response\",\"id\":{f},\"cancelled\":true}}",
                        .{json_text.Str{ .s = id_v.string }},
                    ) catch return;
                    defer a.free(resp);
                    self.writeStdinLine(resp) catch {};
                }
            }
            return;
        }

        if (std.mem.eql(u8, typ, "ready") or std.mem.eql(u8, typ, "available_commands_update")) {
            return;
        }

        self.state_mu.lockUncancelable(self.io);
        var notify = false;

        if (std.mem.eql(u8, typ, "response")) {
            const cmd_raw = if (obj.get("command")) |v| (if (v == .string) v.string else "") else "";
            const ok = if (obj.get("success")) |v| (if (v == .bool) v.bool else false) else false;
            if (!ok) {
                const err_raw = if (obj.get("error")) |v| (if (v == .string) v.string else "command failed") else "command failed";
                self.setLastErrorLocked(err_raw);
                if (std.mem.eql(u8, cmd_raw, "prompt")) {
                    self.state = .@"error";
                    notify = true;
                }
                const ev = std.fmt.allocPrint(a, "{{\"type\":\"response\",\"command\":{f},\"success\":false,\"detail\":{f}}}", .{
                    json_text.Str{ .s = truncateUtf8(cmd_raw, MAX_EVENT_FIELD_BYTES) },
                    json_text.Str{ .s = truncateUtf8(err_raw, MAX_EVENT_FIELD_BYTES) },
                }) catch null;
                if (ev) |s| {
                    defer a.free(s);
                    self.pushEventLocked(s);
                }
            } else {
                // `prompt` with disposition=="handled" means no agent run will start.
                if (std.mem.eql(u8, cmd_raw, "prompt")) {
                    if (obj.get("data")) |dv| if (dv == .object) {
                        if (dv.object.get("disposition")) |disp| if (disp == .string and std.mem.eql(u8, disp.string, "handled")) {
                            if (self.state == .running) {
                                self.state = .idle;
                                notify = true;
                            }
                        };
                    };
                }
            }
        } else if (std.mem.eql(u8, typ, "agent_start")) {
            self.state = .running;
            self.run_had_error = false;
            self.aborted = false;
            self.stream_text_buf.clearRetainingCapacity();
            self.pushEventLocked("{\"type\":\"agent_start\"}");
            notify = true;
        } else if (std.mem.eql(u8, typ, "turn_start")) {
            self.state = .running;
            self.turns += 1;
            const ev = std.fmt.allocPrint(a, "{{\"type\":\"turn_start\",\"turn\":{d}}}", .{self.turns}) catch null;
            if (ev) |s| {
                defer a.free(s);
                self.pushEventLocked(s);
            }
        } else if (std.mem.eql(u8, typ, "message_update")) {
            if (obj.get("assistantMessageEvent")) |ame| if (ame == .object) {
                if (ame.object.get("type")) |at| if (at == .string) {
                    if (std.mem.eql(u8, at.string, "text_delta")) {
                        if (ame.object.get("delta")) |dv| if (dv == .string) {
                            appendBounded(a, &self.stream_text_buf, dv.string, MAX_ASSISTANT_TEXT_BYTES);
                        };
                    } else if (std.mem.eql(u8, at.string, "text_end")) {
                        if (ame.object.get("content")) |cv| if (cv == .string) {
                            self.stream_text_buf.clearRetainingCapacity();
                            appendBounded(a, &self.stream_text_buf, cv.string, MAX_ASSISTANT_TEXT_BYTES);
                        };
                    } else if (std.mem.eql(u8, at.string, "error")) {
                        self.run_had_error = true;
                        if (ame.object.get("error")) |ev| {
                            if (ev == .string) {
                                self.setLastErrorLocked(ev.string);
                            } else if (ev == .object) {
                                if (ev.object.get("errorMessage")) |em| if (em == .string) self.setLastErrorLocked(em.string);
                            }
                        }
                    }
                };
            };
        } else if (std.mem.eql(u8, typ, "message_end")) {
            if (obj.get("message")) |mv| if (mv == .object) {
                const role = if (mv.object.get("role")) |rv| (if (rv == .string) rv.string else "") else "";
                if (std.mem.eql(u8, role, "assistant")) {
                    var extracted: std.ArrayList(u8) = .empty;
                    defer extracted.deinit(a);
                    if (mv.object.get("content")) |cv| {
                        if (cv == .string) {
                            appendBounded(a, &extracted, cv.string, MAX_ASSISTANT_TEXT_BYTES);
                        } else if (cv == .array) {
                            for (cv.array.items) |blk| {
                                if (blk != .object) continue;
                                const bt = if (blk.object.get("type")) |v| (if (v == .string) v.string else "") else "";
                                if (std.mem.eql(u8, bt, "text")) {
                                    if (blk.object.get("text")) |tv| if (tv == .string) {
                                        appendBounded(a, &extracted, tv.string, MAX_ASSISTANT_TEXT_BYTES);
                                    };
                                }
                            }
                        }
                    }
                    if (extracted.items.len > 0) {
                        self.latest_assistant_text.clearRetainingCapacity();
                        appendBounded(a, &self.latest_assistant_text, extracted.items, MAX_ASSISTANT_TEXT_BYTES);
                        self.stream_text_buf.clearRetainingCapacity();
                    }
                    if (mv.object.get("stopReason")) |sr| if (sr == .string) {
                        if (std.mem.eql(u8, sr.string, "error")) {
                            self.run_had_error = true;
                        } else if (std.mem.eql(u8, sr.string, "aborted")) {
                            self.aborted = true;
                        }
                    };
                    if (mv.object.get("errorMessage")) |em| if (em == .string and em.string.len > 0) {
                        self.run_had_error = true;
                        self.setLastErrorLocked(em.string);
                    };
                }
            };
        } else if (std.mem.eql(u8, typ, "tool_execution_start")) {
            self.tool_calls += 1;
            const tn_raw = if (obj.get("toolName")) |v| (if (v == .string) v.string else "unknown") else "unknown";
            const tn = truncateUtf8(tn_raw, MAX_EVENT_FIELD_BYTES);
            self.setActiveToolLocked(tn);
            const ev = std.fmt.allocPrint(a, "{{\"type\":\"tool_execution_start\",\"tool\":{f}}}", .{json_text.Str{ .s = tn }}) catch null;
            if (ev) |s| {
                defer a.free(s);
                self.pushEventLocked(s);
            }
        } else if (std.mem.eql(u8, typ, "tool_execution_end")) {
            const tn_raw = if (obj.get("toolName")) |v| (if (v == .string) v.string else "unknown") else "unknown";
            const tn = truncateUtf8(tn_raw, MAX_EVENT_FIELD_BYTES);
            const is_err = if (obj.get("isError")) |v| (v == .bool and v.bool) else false;
            self.setActiveToolLocked(null);
            const ev = std.fmt.allocPrint(a, "{{\"type\":\"tool_execution_end\",\"tool\":{f},\"isError\":{s}}}", .{
                json_text.Str{ .s = tn },
                if (is_err) "true" else "false",
            }) catch null;
            if (ev) |s| {
                defer a.free(s);
                self.pushEventLocked(s);
            }
        } else if (std.mem.eql(u8, typ, "turn_end")) {
            self.pushEventLocked("{\"type\":\"turn_end\"}");
        } else if (std.mem.eql(u8, typ, "agent_end")) {
            const will_retry = if (obj.get("willRetry")) |v| (v == .bool and v.bool) else false;
            if (!will_retry) {
                if (self.stream_text_buf.items.len > 0) {
                    self.latest_assistant_text.clearRetainingCapacity();
                    appendBounded(a, &self.latest_assistant_text, self.stream_text_buf.items, MAX_ASSISTANT_TEXT_BYTES);
                    self.stream_text_buf.clearRetainingCapacity();
                }
                self.setActiveToolLocked(null);
                self.state = if (self.run_had_error) .@"error" else .idle;
                self.pushEventLocked("{\"type\":\"agent_end\"}");
                notify = true;
            }
        } else if (std.mem.eql(u8, typ, "agent_settled")) {
            const aborted_v = if (obj.get("aborted")) |v| (v == .bool and v.bool) else false;
            self.aborted = aborted_v;
            self.setActiveToolLocked(null);
            if (self.state == .running) {
                self.state = if (self.run_had_error) .@"error" else .idle;
            }
            const ev = std.fmt.allocPrint(a, "{{\"type\":\"agent_settled\",\"aborted\":{s}}}", .{
                if (aborted_v) "true" else "false",
            }) catch null;
            if (ev) |s| {
                defer a.free(s);
                self.pushEventLocked(s);
            }
            notify = true;
        }

        self.state_mu.unlock(self.io);
        if (notify) self.state_cv.broadcast(self.io);
    }

    /// Blocks in kernel `kqueue(EVFILT_PROC, NOTE_EXIT)` (0% CPU, instant exit wakeup) on Darwin,
    /// synchronized with `waitpid(WNOHANG)` under `reap_mu` so signals never race PID reuse.
    fn waitPidExitZeroCpu(self: *Worker) i32 {
        if (comptime builtin.os.tag.isDarwin()) {
            const kq = std.c.kqueue();
            if (kq >= 0) {
                defer _ = std.c.close(kq);
                _ = std.c.fcntl(kq, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));

                self.reap_mu.lockUncancelable(self.io);
                if (self.reaped) {
                    self.reap_mu.unlock(self.io);
                    return -1;
                }
                var status: c_int = 0;
                const first = std.c.waitpid(self.pid, &status, std.c.W.NOHANG);
                if (first == self.pid) {
                    self.reaped = true;
                    self.reap_mu.unlock(self.io);
                    return decodeWaitStatus(status);
                }
                var change = [_]std.c.Kevent{.{
                    .ident = @intCast(self.pid),
                    .filter = std.c.EVFILT.PROC,
                    .flags = std.c.EV.ADD | std.c.EV.ONESHOT,
                    .fflags = std.c.NOTE.EXIT,
                    .data = 0,
                    .udata = 0,
                }};
                const zero_ts: std.c.timespec = .{ .sec = 0, .nsec = 0 };
                const reg_rc = std.c.kevent(kq, &change, 1, &change, 0, &zero_ts);
                self.reap_mu.unlock(self.io);

                if (reg_rc >= 0) {
                    while (true) {
                        var out_ev: [1]std.c.Kevent = undefined;
                        const n = std.c.kevent(kq, &change, 0, &out_ev, 1, null);
                        if (n < 0 and posix.errno(n) == .INTR) continue;
                        break;
                    }
                }
            }
        }

        // Immediate reap after NOTE_EXIT, or exponential backoff (5ms -> 250ms) off-Darwin/fallback.
        var backoff_ms: i64 = 5;
        while (true) {
            self.reap_mu.lockUncancelable(self.io);
            if (self.reaped) {
                self.reap_mu.unlock(self.io);
                return -1;
            }
            var status: c_int = 0;
            const res = std.c.waitpid(self.pid, &status, std.c.W.NOHANG);
            if (res == self.pid) {
                self.reaped = true;
                self.reap_mu.unlock(self.io);
                return decodeWaitStatus(status);
            } else if (res < 0) {
                const err = posix.errno(res);
                if (err == .INTR) {
                    self.reap_mu.unlock(self.io);
                    continue;
                }
                self.reaped = true;
                self.reap_mu.unlock(self.io);
                return -1;
            }
            self.reap_mu.unlock(self.io);
            std.Io.sleep(self.io, .fromMilliseconds(backoff_ms), .awake) catch {};
            backoff_ms = @min(@as(i64, 250), backoff_ms * 2);
        }
    }

    fn stderrReaderMain(self: *Worker, f: std.Io.File) void {
        defer f.close(self.io);
        var buf: [4096]u8 = undefined;
        while (true) {
            const n = std.c.read(f.handle, &buf, buf.len);
            if (n < 0) {
                if (posix.errno(n) == .INTR) continue;
                break;
            }
            if (n == 0) break;
            const nu: usize = @intCast(n);
            self.state_mu.lockUncancelable(self.io);
            const slice = buf[0..nu];
            if (self.stderr_tail.items.len + slice.len > MAX_STDERR_TAIL_BYTES) {
                const excess = self.stderr_tail.items.len + slice.len - MAX_STDERR_TAIL_BYTES;
                if (excess >= self.stderr_tail.items.len) {
                    self.stderr_tail.clearRetainingCapacity();
                    const keep_from = slice.len - @min(slice.len, MAX_STDERR_TAIL_BYTES);
                    self.stderr_tail.appendSlice(self.allocator, slice[keep_from..]) catch {};
                } else {
                    std.mem.copyForwards(u8, self.stderr_tail.items[0 .. self.stderr_tail.items.len - excess], self.stderr_tail.items[excess..]);
                    self.stderr_tail.shrinkRetainingCapacity(self.stderr_tail.items.len - excess);
                    self.stderr_tail.appendSlice(self.allocator, slice) catch {};
                }
            } else {
                self.stderr_tail.appendSlice(self.allocator, slice) catch {};
            }
            self.state_mu.unlock(self.io);
        }
    }

    fn stdoutReaderMain(self: *Worker, f: std.Io.File) void {
        {
            defer f.close(self.io);
            var line_buf: std.ArrayList(u8) = .empty;
            defer line_buf.deinit(self.allocator);
            var rbuf: [8192]u8 = undefined;
            var oversized = false;
            while (true) {
                const n = std.c.read(f.handle, &rbuf, rbuf.len);
                if (n < 0) {
                    if (posix.errno(n) == .INTR) continue;
                    break;
                }
                if (n == 0) break;
                const nu: usize = @intCast(n);
                for (rbuf[0..nu]) |b| {
                    if (b == '\n') {
                        if (!oversized and line_buf.items.len > 0) {
                            const trimmed = std.mem.trimEnd(u8, line_buf.items, "\r");
                            if (trimmed.len > 0) self.handleRpcLine(trimmed);
                        }
                        line_buf.clearRetainingCapacity();
                        oversized = false;
                    } else if (!oversized) {
                        if (line_buf.items.len >= MAX_RPC_LINE_BYTES) {
                            oversized = true;
                        } else {
                            line_buf.append(self.allocator, b) catch {
                                oversized = true;
                            };
                        }
                    }
                }
            }
            if (!oversized and line_buf.items.len > 0) {
                const trimmed = std.mem.trimEnd(u8, line_buf.items, "\r");
                if (trimmed.len > 0) self.handleRpcLine(trimmed);
            }
        }

        // Wait for stderr drain thread before reaping the child process.
        if (self.stderr_thread) |st| {
            st.join();
            self.stderr_thread = null;
        }

        const exit_code = self.waitPidExitZeroCpu();

        self.closeStdin();
        cleanupEphemeralDir(self.io, self.ephemeral_dir);

        self.state_mu.lockUncancelable(self.io);
        if (self.stream_text_buf.items.len > 0 and self.latest_assistant_text.items.len == 0) {
            appendBounded(self.allocator, &self.latest_assistant_text, self.stream_text_buf.items, MAX_ASSISTANT_TEXT_BYTES);
        }
        self.setActiveToolLocked(null);
        self.exit_code = exit_code;
        self.state = .exited;
        const ev = std.fmt.allocPrint(self.allocator, "{{\"type\":\"exited\",\"exit_code\":{d}}}", .{exit_code}) catch null;
        if (ev) |s| {
            defer self.allocator.free(s);
            self.pushEventLocked(s);
        }
        self.state_mu.unlock(self.io);
        self.state_cv.broadcast(self.io);
    }

    fn signalGroup(self: *Worker, sig: posix.SIG) void {
        self.reap_mu.lockUncancelable(self.io);
        defer self.reap_mu.unlock(self.io);
        if (self.reaped) return;
        // Signal the worker's dedicated process group first so grandchildren are terminated too.
        _ = std.c.kill(-self.pid, sig);
        _ = std.c.kill(self.pid, sig);
    }

    /// Serialized, idempotent termination & reaping (safe under concurrent abort + EOF shutdown).
    fn terminateAndJoin(self: *Worker) void {
        self.terminate_mu.lockUncancelable(self.io);
        defer self.terminate_mu.unlock(self.io);

        // Orderly shutdown: send abort (best-effort), close stdin, wait briefly, then SIGTERM -> SIGKILL.
        if (self.sendCommand("abort", null, null)) |cid| self.allocator.free(cid) else |_| {}
        self.closeStdin();

        if (self.stdout_thread) |th| {
            if (!self.waitExited(250)) {
                self.signalGroup(.TERM);
                if (!self.waitExited(500)) {
                    self.signalGroup(.KILL);
                }
            }
            th.join();
            self.stdout_thread = null;
        } else {
            // Either already joined by an earlier `terminateAndJoin`, or `stdout_thread` never started.
            self.signalGroup(.KILL);
            if (self.stdout_file) |f| {
                f.close(self.io);
                self.stdout_file = null;
            }
            if (self.stderr_thread) |st| {
                st.join();
                self.stderr_thread = null;
            } else if (self.stderr_file) |f| {
                f.close(self.io);
                self.stderr_file = null;
            }
            self.reap_mu.lockUncancelable(self.io);
            if (!self.reaped) {
                var status: c_int = 0;
                _ = std.c.waitpid(self.pid, &status, 0);
                self.reaped = true;
            }
            self.reap_mu.unlock(self.io);
        }
        cleanupEphemeralDir(self.io, self.ephemeral_dir);
    }

    /// Sleeps for the full remaining timeout on `state_cv` (0% polling CPU; woken immediately by `stdoutReaderMain`).
    fn waitExited(self: *Worker, timeout_ms: u64) bool {
        const deadline_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds() +
            @as(i96, @intCast(timeout_ms)) * std.time.ns_per_ms;
        self.state_mu.lockUncancelable(self.io);
        defer self.state_mu.unlock(self.io);
        while (self.state != .exited) {
            const now_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds();
            if (now_ns >= deadline_ns) return false;
            const rem_ns = deadline_ns - now_ns;
            const rem_ms: i64 = @intCast(@max(@as(i96, 1), @divTrunc(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms)));
            self.state_cv.waitTimeout(self.io, &self.state_mu, .{
                .duration = .{ .raw = .fromMilliseconds(rem_ms), .clock = .awake },
            }) catch {};
        }
        return true;
    }

    fn deinit(self: *Worker) void {
        const a = self.allocator;
        self.terminateAndJoin();
        a.free(self.id);
        a.free(self.agent_exe);
        a.free(self.cwd);
        a.free(self.model);
        a.free(self.ephemeral_dir);
        if (self.active_tool) |t| a.free(t);
        if (self.last_error) |e| a.free(e);
        self.latest_assistant_text.deinit(a);
        self.stream_text_buf.deinit(a);
        for (self.recent_events.items) |ev| a.free(ev);
        self.recent_events.deinit(a);
        self.stderr_tail.deinit(a);
        a.destroy(self);
    }
};

pub const Bridge = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    sushi_url: []const u8,
    root: []const u8,
    api_key: ?[]const u8,
    default_agent: []const u8,

    mu: std.Io.Mutex = .init,
    next_id: u64 = 0,
    /// Atomic so `status(wid, wait_ms)` checks shutdown without taking `Bridge.mu` under `w.state_mu` (no AB-BA deadlock).
    shutting_down: std.atomic.Value(bool) = .init(false),
    workers: std.ArrayList(*Worker) = .empty,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        sushi_url: []const u8,
        root: []const u8,
        api_key: ?[]const u8,
        default_agent: []const u8,
    ) Bridge {
        return .{
            .allocator = allocator,
            .io = io,
            .sushi_url = sushi_url,
            .root = root,
            .api_key = api_key,
            .default_agent = default_agent,
        };
    }

    pub fn shutdownAll(self: *Bridge) void {
        self.shutting_down.store(true, .release);

        // Snapshot pointers under `Bridge.mu`, then release `Bridge.mu` before touching any worker lock or joining.
        // On OOM, fall back to index-by-index grab/unlock so `terminateAndJoin` is NEVER called under `Bridge.mu`.
        self.mu.lockUncancelable(self.io);
        const snapshot = self.allocator.dupe(*Worker, self.workers.items) catch null;
        self.mu.unlock(self.io);

        if (snapshot) |list| {
            defer self.allocator.free(list);
            for (list) |w| {
                w.state_mu.lockUncancelable(self.io);
                w.state_cv.broadcast(self.io);
                w.state_mu.unlock(self.io);
            }
            for (list) |w| w.terminateAndJoin();
        } else {
            var idx: usize = 0;
            while (true) : (idx += 1) {
                self.mu.lockUncancelable(self.io);
                const w_opt: ?*Worker = if (idx < self.workers.items.len) self.workers.items[idx] else null;
                self.mu.unlock(self.io);
                const w = w_opt orelse break;
                w.state_mu.lockUncancelable(self.io);
                w.state_cv.broadcast(self.io);
                w.state_mu.unlock(self.io);
                w.terminateAndJoin();
            }
        }
    }

    pub fn deinit(self: *Bridge) void {
        self.shutdownAll();
        self.mu.lockUncancelable(self.io);
        const list = self.workers;
        self.workers = .empty;
        self.mu.unlock(self.io);
        for (list.items) |w| w.deinit();
        var mutable = list;
        mutable.deinit(self.allocator);
    }

    fn findWorker(self: *Bridge, worker_id: []const u8) ?*Worker {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        for (self.workers.items) |w| {
            if (std.mem.eql(u8, w.id, worker_id)) return w;
        }
        return null;
    }

    /// Spawns a new `omp` / `pi` `--mode rpc` worker and sends its initial `prompt` command.
    /// Returns an owned JSON summary object.
    pub fn spawn(self: *Bridge, req: SpawnRequest, cancel_slot: ?*mcp_http.CancelSlot) ![]u8 {
        const a = self.allocator;
        if (req.prompt.len == 0) return error.EmptyPrompt;

        // Security: reject leading '-' in optional CLI flag values to prevent flag smuggling.
        if (req.tools) |tools| if (tools.len > 0 and tools[0] == '-') return error.InvalidToolArgument;
        if (req.thinking) |thinking| if (thinking.len > 0 and thinking[0] == '-') return error.InvalidThinkingArgument;

        // Security: per-call `agent` override only allows `"omp"` or `"pi"`; custom executable paths
        // are restricted to the trusted CLI `--agent` flag (`self.default_agent`).
        const agent_spec: []const u8 = if (req.agent) |ag| blk: {
            if (ag.len == 0) break :blk self.default_agent;
            if (std.mem.eql(u8, ag, "omp") or std.mem.eql(u8, ag, "pi")) break :blk ag;
            return error.UnsupportedAgent;
        } else self.default_agent;

        self.mu.lockUncancelable(self.io);
        if (self.shutting_down.load(.acquire)) {
            self.mu.unlock(self.io);
            return error.ShuttingDown;
        }
        if (self.workers.items.len >= MAX_WORKERS) {
            self.mu.unlock(self.io);
            return error.TooManyWorkers;
        }
        self.mu.unlock(self.io);

        // Confine cwd under workspace root and ensure it is an existing directory.
        var confined_cwd_owned: ?[]u8 = if (req.cwd) |raw_cwd| blk: {
            switch (try repl_tools.confinePath(a, self.io, self.root, raw_cwd)) {
                .ok => |p| break :blk p,
                .refused => return error.CwdOutsideWorkspace,
            }
        } else try a.dupe(u8, self.root);
        errdefer if (confined_cwd_owned) |p| a.free(p);
        const confined_cwd = confined_cwd_owned.?;

        {
            var dir = std.Io.Dir.openDirAbsolute(self.io, confined_cwd, .{}) catch return error.CwdNotDirectory;
            dir.close(self.io);
        }

        var agent_exe_owned: ?[]u8 = resolveAgentExecutable(a, agent_spec) catch return error.AgentNotFound;
        errdefer if (agent_exe_owned) |p| a.free(p);
        const agent_exe = agent_exe_owned.?;
        const flavor = AgentFlavor.detect(agent_exe);

        // Best-effort discovery from Sushi's `/v1/models` to populate accurate context windows & model list.
        var discovered = discoverSushiModels(a, self.io, self.sushi_url, self.api_key, cancel_slot);
        defer {
            for (discovered.items) |m| a.free(m.id);
            discovered.deinit(a);
        }
        if (cancel_slot) |cs| if (cs.isCancelled(self.io)) return error.Cancelled;

        var chosen_model_owned: ?[]u8 = if (req.model) |m| (if (m.len > 0) try a.dupe(u8, m) else blk: {
            break :blk if (discovered.items.len > 0) try a.dupe(u8, discovered.items[0].id) else try a.dupe(u8, "default");
        }) else blk: {
            break :blk if (discovered.items.len > 0) try a.dupe(u8, discovered.items[0].id) else try a.dupe(u8, "default");
        };
        errdefer if (chosen_model_owned) |p| a.free(p);
        const chosen_model = chosen_model_owned.?;

        var ephemeral_dir_owned: ?[]u8 = try createEphemeralAgentConfigDir(
            a,
            self.io,
            self.sushi_url,
            self.api_key orelse "sushi",
            chosen_model,
            discovered.items,
        );
        errdefer if (ephemeral_dir_owned) |p| {
            cleanupEphemeralDir(self.io, p);
            a.free(p);
        };
        const ephemeral_dir = ephemeral_dir_owned.?;

        // Build argv for the detected flavor (`omp`, `pi`, or generic mock/custom executable).
        var argv: std.ArrayList([]const u8) = .empty;
        defer argv.deinit(a);
        try argv.appendSlice(a, &.{ agent_exe, "--mode", "rpc", "--no-session" });

        const provider_model = try std.fmt.allocPrint(a, "sushi/{s}", .{chosen_model});
        defer a.free(provider_model);

        switch (flavor) {
            .omp => {
                try argv.appendSlice(a, &.{ "--offline", "--no-lsp", "--no-pty", "--cwd", confined_cwd, "--model", provider_model });
            },
            .pi => {
                try argv.appendSlice(a, &.{ "--offline", "--no-extensions", "--no-skills", "--agent-dir", ephemeral_dir, "--model", provider_model });
            },
            .generic => {
                try argv.appendSlice(a, &.{ "--model", provider_model });
            },
        }
        if (req.tools) |tools| if (tools.len > 0) {
            try argv.appendSlice(a, &.{ "--tools", tools });
        };
        if (req.thinking) |thinking| if (thinking.len > 0) {
            try argv.appendSlice(a, &.{ "--thinking", thinking });
        };
        if (req.system_prompt) |sp| if (sp.len > 0) {
            try argv.appendSlice(a, &.{ "--system-prompt", sp });
        };
        if (req.append_system_prompt) |asp| if (asp.len > 0) {
            try argv.appendSlice(a, &.{ "--append-system-prompt", asp });
        };

        var env_map = try buildChildEnvironMap(a, ephemeral_dir, self.sushi_url);
        defer env_map.deinit();

        var child = std.process.spawn(self.io, .{
            .argv = argv.items,
            .cwd = .{ .path = confined_cwd },
            .environ_map = &env_map,
            .stdin = .pipe,
            .stdout = .pipe,
            .stderr = .pipe,
            .pgid = 0,
        }) catch return error.SpawnFailed;

        const pid = child.id orelse return error.SpawnFailed;
        const stdin_f = child.stdin orelse {
            child.kill(self.io);
            return error.SpawnFailed;
        };
        const stdout_f = child.stdout orelse {
            child.kill(self.io);
            return error.SpawnFailed;
        };
        const stderr_f = child.stderr orelse {
            child.kill(self.io);
            return error.SpawnFailed;
        };
        // Detach pipe ownership from `child` (we manage closing & synchronized `waitpid` directly).
        child.stdin = null;
        child.stdout = null;
        child.stderr = null;

        // Avoid SIGPIPE when writing to a worker stdin pipe whose process has already exited.
        if (comptime builtin.os.tag.isDarwin()) {
            _ = std.c.fcntl(stdin_f.handle, std.c.F.SETNOSIGPIPE, @as(c_int, 1));
        }

        // Re-check `shutting_down` & `MAX_WORKERS` atomically with worker ID allocation.
        self.mu.lockUncancelable(self.io);
        if (self.shutting_down.load(.acquire)) {
            self.mu.unlock(self.io);
            cleanupRawChild(self.io, pid, stdin_f, stdout_f, stderr_f);
            return error.ShuttingDown;
        }
        if (self.workers.items.len >= MAX_WORKERS) {
            self.mu.unlock(self.io);
            cleanupRawChild(self.io, pid, stdin_f, stdout_f, stderr_f);
            return error.TooManyWorkers;
        }
        self.next_id += 1;
        const wid = std.fmt.allocPrint(a, "w{d}", .{self.next_id}) catch |err| {
            self.mu.unlock(self.io);
            cleanupRawChild(self.io, pid, stdin_f, stdout_f, stderr_f);
            return err;
        };
        self.mu.unlock(self.io);

        const worker = a.create(Worker) catch |err| {
            a.free(wid);
            cleanupRawChild(self.io, pid, stdin_f, stdout_f, stderr_f);
            return err;
        };
        worker.* = .{
            .allocator = a,
            .io = self.io,
            .id = wid,
            .agent_exe = agent_exe,
            .flavor = flavor,
            .cwd = confined_cwd,
            .model = chosen_model,
            .ephemeral_dir = ephemeral_dir,
            .pid = pid,
            .stdin_file = stdin_f,
            .stdout_file = stdout_f,
            .stderr_file = stderr_f,
        };
        // Transfer ownership of strings & child resources into `worker`.
        confined_cwd_owned = null;
        agent_exe_owned = null;
        chosen_model_owned = null;
        ephemeral_dir_owned = null;
        var worker_owned: ?*Worker = worker;
        errdefer if (worker_owned) |w| w.deinit();

        // Hand off stderr_f & stdout_f directly to reader threads and null fields immediately (zero double-close).
        const st = try std.Thread.spawn(.{}, Worker.stderrReaderMain, .{ worker, stderr_f });
        worker.stderr_file = null;
        worker.stderr_thread = st;

        const out_t = try std.Thread.spawn(.{}, Worker.stdoutReaderMain, .{ worker, stdout_f });
        worker.stdout_file = null;
        worker.stdout_thread = out_t;

        // Re-check `shutting_down` & `MAX_WORKERS` under `self.mu` right before registering.
        self.mu.lockUncancelable(self.io);
        if (self.shutting_down.load(.acquire)) {
            self.mu.unlock(self.io);
            return error.ShuttingDown;
        }
        if (self.workers.items.len >= MAX_WORKERS) {
            self.mu.unlock(self.io);
            return error.TooManyWorkers;
        }
        self.workers.append(a, worker) catch |err| {
            self.mu.unlock(self.io);
            return err;
        };
        self.mu.unlock(self.io);
        worker_owned = null; // Owned by `self.workers` now.

        // Send initial prompt command over JSONL stdin; terminate+reap immediately on write failure.
        const cmd_id = worker.sendCommand("prompt", req.prompt, null) catch {
            worker.terminateAndJoin();
            return error.PromptWriteFailed;
        };
        defer a.free(cmd_id);

        return std.fmt.allocPrint(
            a,
            "{{\"worker_id\":{f},\"pid\":{d},\"agent\":{f},\"flavor\":{f},\"cwd\":{f},\"model\":{f},\"state\":\"running\",\"command_id\":{f}}}",
            .{
                json_text.Str{ .s = worker.id },
                worker.pid,
                json_text.Str{ .s = worker.agent_exe },
                json_text.Str{ .s = @tagName(worker.flavor) },
                json_text.Str{ .s = worker.cwd },
                json_text.Str{ .s = worker.model },
                json_text.Str{ .s = cmd_id },
            },
        );
    }

    pub fn steer(self: *Bridge, worker_id: []const u8, message: []const u8) ![]u8 {
        const w = self.findWorker(worker_id) orelse return error.WorkerNotFound;
        if (message.len == 0) return error.EmptyMessage;
        const cmd_id = try w.sendCommand("steer", message, null);
        defer self.allocator.free(cmd_id);
        return std.fmt.allocPrint(
            self.allocator,
            "{{\"worker_id\":{f},\"command\":\"steer\",\"command_id\":{f},\"sent\":true}}",
            .{ json_text.Str{ .s = worker_id }, json_text.Str{ .s = cmd_id } },
        );
    }

    /// Sends `prompt` with `"streamingBehavior":"followUp"`, which both `pi` v1.8.0 and `omp` v19.4.7
    /// start immediately when idle AND queue for after the current turn when streaming (no idle hang/TOCTOU).
    pub fn followUp(self: *Bridge, worker_id: []const u8, message: []const u8) ![]u8 {
        const w = self.findWorker(worker_id) orelse return error.WorkerNotFound;
        if (message.len == 0) return error.EmptyMessage;

        w.state_mu.lockUncancelable(self.io);
        const prev_state = w.state;
        const transitioned = (prev_state == .idle or prev_state == .@"error");
        if (transitioned) {
            w.state = .running;
            w.run_had_error = false;
        }
        w.state_mu.unlock(self.io);

        const cmd_id = w.sendCommand("prompt", message, "followUp") catch |err| {
            if (transitioned) {
                w.state_mu.lockUncancelable(self.io);
                if (w.state == .running) w.state = prev_state;
                w.state_mu.unlock(self.io);
                w.state_cv.broadcast(self.io);
            }
            return err;
        };
        defer self.allocator.free(cmd_id);
        return std.fmt.allocPrint(
            self.allocator,
            "{{\"worker_id\":{f},\"command\":\"follow_up\",\"command_id\":{f},\"sent\":true}}",
            .{ json_text.Str{ .s = worker_id }, json_text.Str{ .s = cmd_id } },
        );
    }

    pub fn abort(self: *Bridge, worker_id: []const u8, terminate: bool) ![]u8 {
        const w = self.findWorker(worker_id) orelse return error.WorkerNotFound;
        if (terminate) {
            w.terminateAndJoin();
            w.state_mu.lockUncancelable(self.io);
            const ec = w.exit_code;
            w.state_mu.unlock(self.io);
            if (ec) |code| {
                return std.fmt.allocPrint(
                    self.allocator,
                    "{{\"worker_id\":{f},\"command\":\"abort\",\"terminated\":true,\"state\":\"exited\",\"exit_code\":{d}}}",
                    .{ json_text.Str{ .s = worker_id }, code },
                );
            }
            return std.fmt.allocPrint(
                self.allocator,
                "{{\"worker_id\":{f},\"command\":\"abort\",\"terminated\":true,\"state\":\"exited\"}}",
                .{json_text.Str{ .s = worker_id }},
            );
        }
        const cmd_id = try w.sendCommand("abort", null, null);
        defer self.allocator.free(cmd_id);
        return std.fmt.allocPrint(
            self.allocator,
            "{{\"worker_id\":{f},\"command\":\"abort\",\"command_id\":{f},\"terminated\":false,\"sent\":true}}",
            .{ json_text.Str{ .s = worker_id }, json_text.Str{ .s = cmd_id } },
        );
    }

    pub fn status(
        self: *Bridge,
        worker_id_opt: ?[]const u8,
        wait_ms_raw: u64,
        max_events_raw: usize,
        cancel_slot: ?*mcp_http.CancelSlot,
    ) ![]u8 {
        const a = self.allocator;
        const max_events = @max(@as(usize, 1), @min(max_events_raw, MAX_RECENT_EVENTS));

        if (worker_id_opt == null or worker_id_opt.?.len == 0) {
            // Return compact summary list of all workers.
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(a);
            try out.appendSlice(a, "{\"workers\":[");
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            for (self.workers.items, 0..) |w, idx| {
                if (idx > 0) try out.append(a, ',');
                w.state_mu.lockUncancelable(self.io);
                try out.print(a, "{{\"worker_id\":{f},\"flavor\":{f},\"pid\":{d},\"state\":{f},\"turns\":{d},\"tool_calls\":{d}}}", .{
                    json_text.Str{ .s = w.id },
                    json_text.Str{ .s = @tagName(w.flavor) },
                    w.pid,
                    json_text.Str{ .s = w.state.name() },
                    w.turns,
                    w.tool_calls,
                });
                w.state_mu.unlock(self.io);
            }
            try out.appendSlice(a, "]}");
            return out.toOwnedSlice(a);
        }

        const w = self.findWorker(worker_id_opt.?) orelse return error.WorkerNotFound;
        const wait_ms = @min(wait_ms_raw, MAX_WAIT_MS);
        if (wait_ms > 0) {
            const deadline_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds() +
                @as(i96, @intCast(wait_ms)) * std.time.ns_per_ms;

            // Bind `cancel_slot` to `w.state_cv` so cancellation wakes immediately without polling.
            const wake_bound = if (cancel_slot) |cs| cs.bindWake(self.io, &w.state_mu, &w.state_cv) else true;
            defer if (cancel_slot) |cs| cs.clearWake(self.io);

            if (wake_bound) {
                w.state_mu.lockUncancelable(self.io);
                while (w.state == .running) {
                    if (cancel_slot) |cs| if (cs.isCancelled(self.io)) break;
                    if (self.shutting_down.load(.acquire)) break;
                    const now_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds();
                    if (now_ns >= deadline_ns) break;
                    const rem_ns = deadline_ns - now_ns;
                    const rem_ms: i64 = @intCast(@max(@as(i96, 1), @divTrunc(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms)));
                    w.state_cv.waitTimeout(self.io, &w.state_mu, .{
                        .duration = .{ .raw = .fromMilliseconds(rem_ms), .clock = .awake },
                    }) catch {};
                }
                w.state_mu.unlock(self.io);
            }
        }

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);

        w.state_mu.lockUncancelable(self.io);
        defer w.state_mu.unlock(self.io);

        try out.print(
            a,
            "{{\"worker_id\":{f},\"agent\":{f},\"flavor\":{f},\"cwd\":{f},\"model\":{f},\"pid\":{d},\"state\":{f},\"turns\":{d},\"tool_calls\":{d},\"aborted\":{s}",
            .{
                json_text.Str{ .s = w.id },
                json_text.Str{ .s = w.agent_exe },
                json_text.Str{ .s = @tagName(w.flavor) },
                json_text.Str{ .s = w.cwd },
                json_text.Str{ .s = w.model },
                w.pid,
                json_text.Str{ .s = w.state.name() },
                w.turns,
                w.tool_calls,
                if (w.aborted) "true" else "false",
            },
        );
        if (w.exit_code) |ec| {
            try out.print(a, ",\"exit_code\":{d}", .{ec});
        }
        if (w.active_tool) |at| {
            try out.print(a, ",\"active_tool\":{f}", .{json_text.Str{ .s = at }});
        }
        if (w.last_error) |le| {
            try out.print(a, ",\"last_error\":{f}", .{json_text.Str{ .s = le }});
        }
        const assistant_text = if (w.latest_assistant_text.items.len > 0)
            w.latest_assistant_text.items
        else
            w.stream_text_buf.items;
        try out.print(a, ",\"latest_assistant_text\":{f}", .{json_text.Str{ .s = assistant_text }});

        try out.appendSlice(a, ",\"recent_events\":[");
        const start_idx = if (w.recent_events.items.len > max_events)
            w.recent_events.items.len - max_events
        else
            0;
        for (w.recent_events.items[start_idx..], 0..) |ev, i| {
            if (i > 0) try out.append(a, ',');
            try out.appendSlice(a, ev);
        }
        try out.append(a, ']');

        if (w.stderr_tail.items.len > 0) {
            try out.print(a, ",\"stderr_tail\":{f}", .{json_text.Str{ .s = w.stderr_tail.items }});
        }
        try out.append(a, '}');
        return out.toOwnedSlice(a);
    }
};

fn cleanupRawChild(io: std.Io, pid: posix.pid_t, stdin_f: std.Io.File, stdout_f: std.Io.File, stderr_f: std.Io.File) void {
    stdin_f.close(io);
    stdout_f.close(io);
    stderr_f.close(io);
    _ = std.c.kill(-pid, .KILL);
    _ = std.c.kill(pid, .KILL);
    var st: c_int = 0;
    _ = std.c.waitpid(pid, &st, 0);
}

fn writeAllFd(fd: posix.fd_t, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const n = std.c.write(fd, data[off..].ptr, data.len - off);
        if (n < 0) {
            if (posix.errno(n) == .INTR) continue;
            return error.BrokenPipe;
        }
        if (n == 0) return error.BrokenPipe;
        off += @intCast(n);
    }
}

fn isExecutableFile(allocator: std.mem.Allocator, path: []const u8) bool {
    const path_z = allocator.dupeSentinel(u8, path, 0) catch return false;
    defer allocator.free(path_z);
    if (std.c.access(path_z.ptr, std.c.X_OK) != 0) return false;
    var st: std.c.Stat = undefined;
    if (std.c.stat(path_z.ptr, &st) != 0) return false;
    return (st.mode & std.c.S.IFMT) == std.c.S.IFREG;
}

/// Resolves `"omp"`, `"pi"`, or an explicit regular executable file path.
pub fn resolveAgentExecutable(allocator: std.mem.Allocator, spec: []const u8) ![]u8 {
    if (spec.len == 0) return error.AgentNotFound;
    if (std.mem.indexOfScalar(u8, spec, '/') != null) {
        if (isExecutableFile(allocator, spec)) return allocator.dupe(u8, spec);
        return error.AgentNotFound;
    }

    // Check `~/.local/bin/<spec>` first (standard install location for `omp` and `pi`).
    if (std.c.getenv("HOME")) |home_ptr| {
        const home = std.mem.span(home_ptr);
        const candidate = try std.fs.path.join(allocator, &.{ home, ".local", "bin", spec });
        if (isExecutableFile(allocator, candidate)) return candidate;
        allocator.free(candidate);
    }

    // Check Homebrew & standard local prefixes.
    for ([_][]const u8{ "/opt/homebrew/bin", "/usr/local/bin" }) |prefix| {
        const candidate = try std.fs.path.join(allocator, &.{ prefix, spec });
        if (isExecutableFile(allocator, candidate)) return candidate;
        allocator.free(candidate);
    }

    // Scan `$PATH`.
    if (std.c.getenv("PATH")) |path_ptr| {
        var it = std.mem.splitScalar(u8, std.mem.span(path_ptr), ':');
        while (it.next()) |dir| {
            if (dir.len == 0) continue;
            const candidate = try std.fs.path.join(allocator, &.{ dir, spec });
            if (isExecutableFile(allocator, candidate)) return candidate;
            allocator.free(candidate);
        }
    }
    return error.AgentNotFound;
}

fn buildChildEnvironMap(
    allocator: std.mem.Allocator,
    ephemeral_dir: []const u8,
    sushi_url: []const u8,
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
    // Isolate both `pi` and `omp` config dirs and drop any ambient `OMP_PROFILE` (matches `src/launch.zig`).
    _ = env_map.swapRemove("OMP_PROFILE");
    try env_map.put("PI_CODING_AGENT_DIR", ephemeral_dir);
    try env_map.put("OMP_CODING_AGENT_DIR", ephemeral_dir);
    try env_map.put("SUSHI_URL", sushi_url);
    return env_map;
}

fn discoverSushiModels(
    allocator: std.mem.Allocator,
    io: std.Io,
    sushi_url: []const u8,
    api_key: ?[]const u8,
    cancel_slot: ?*mcp_http.CancelSlot,
) std.ArrayList(DiscoveredModel) {
    const resp = mcp_http.requestWithOptions(
        allocator,
        io,
        sushi_url,
        "GET",
        "/v1/models",
        null,
        "application/json",
        api_key,
        &.{},
        cancel_slot,
        .{ .send_timeout_sec = 2, .recv_timeout_sec = 3, .max_response_bytes = 2 * 1024 * 1024 },
    ) catch return .empty;
    defer resp.deinit(allocator);
    if (resp.status != 200) return .empty;

    return parseDiscoveredModels(allocator, resp.body);
}

fn parseDiscoveredModels(allocator: std.mem.Allocator, body: []const u8) std.ArrayList(DiscoveredModel) {
    var out: std.ArrayList(DiscoveredModel) = .empty;
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch return out;
    defer parsed.deinit();
    if (parsed.value != .object) return out;
    const data = parsed.value.object.get("data") orelse return out;
    if (data != .array) return out;

    // Prefer loaded models first so `discovered[0]` picks the active model when caller omits `model`.
    for ([_]bool{ true, false }) |want_loaded| {
        for (data.array.items) |item| {
            if (item != .object) continue;
            const loaded = if (item.object.get("loaded")) |v| (v == .bool and v.bool) else false;
            if (loaded != want_loaded) continue;
            const id_v = item.object.get("id") orelse continue;
            if (id_v != .string or id_v.string.len == 0) continue;

            var ctx: u64 = 32768;
            if (item.object.get("max_model_len")) |v| {
                if (v == .integer) if (std.math.cast(u64, v.integer)) |u| if (u > 0) {
                    ctx = u;
                };
            } else if (item.object.get("context_length")) |v| {
                if (v == .integer) if (std.math.cast(u64, v.integer)) |u| if (u > 0) {
                    ctx = u;
                };
            }
            var max_tok: u64 = @min(@as(u64, 256000), @max(@as(u64, 1024), ctx / 2));
            if (item.object.get("meta")) |meta_v| if (meta_v == .object) {
                if (meta_v.object.get("default_max_tokens")) |v| {
                    if (v == .integer) if (std.math.cast(u64, v.integer)) |u| if (u > 0) {
                        max_tok = @min(u, ctx);
                    };
                }
            };
            var vision = false;
            if (item.object.get("capabilities")) |caps| if (caps == .array) {
                for (caps.array.items) |c| {
                    if (c == .string and std.mem.eql(u8, c.string, "vision")) vision = true;
                }
            };
            const id_copy = allocator.dupe(u8, id_v.string) catch continue;
            out.append(allocator, .{
                .id = id_copy,
                .context_window = ctx,
                .max_tokens = max_tok,
                .vision = vision,
            }) catch {
                allocator.free(id_copy);
            };
        }
    }
    return out;
}

/// Builds `pi`'s `models.json` pointing provider `sushi` at `<base_url>/v1`.
pub fn formatPiModelsJson(
    allocator: std.mem.Allocator,
    base_url: []const u8,
    api_key: []const u8,
    chosen_model: []const u8,
    discovered: []const DiscoveredModel,
) ![]u8 {
    const trimmed_url = std.mem.trimEnd(u8, base_url, "/");
    const v1_url = if (std.mem.endsWith(u8, trimmed_url, "/v1"))
        try allocator.dupe(u8, trimmed_url)
    else
        try std.fmt.allocPrint(allocator, "{s}/v1", .{trimmed_url});
    defer allocator.free(v1_url);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.print(
        allocator,
        "{{\"providers\":{{\"sushi\":{{\"baseUrl\":{f},\"api\":\"openai-completions\",\"apiKey\":{f},\"compat\":{{\"supportsDeveloperRole\":false,\"supportsReasoningEffort\":true,\"maxTokensField\":\"max_tokens\"}},\"models\":[",
        .{ json_text.Str{ .s = v1_url }, json_text.Str{ .s = api_key } },
    );

    var count: usize = 0;
    var has_chosen = false;
    for (discovered) |m| {
        if (std.mem.eql(u8, m.id, chosen_model)) has_chosen = true;
        if (count > 0) try out.append(allocator, ',');
        try out.print(
            allocator,
            "{{\"id\":{f},\"name\":{f},\"input\":[{s}],\"reasoning\":true,\"contextWindow\":{d},\"maxTokens\":{d}}}",
            .{
                json_text.Str{ .s = m.id },
                json_text.Str{ .s = m.id },
                if (m.vision) "\"text\",\"image\"" else "\"text\"",
                m.context_window,
                m.max_tokens,
            },
        );
        count += 1;
    }
    if (!has_chosen) {
        if (count > 0) try out.append(allocator, ',');
        try out.print(
            allocator,
            "{{\"id\":{f},\"name\":{f},\"input\":[\"text\"],\"reasoning\":true,\"contextWindow\":131072,\"maxTokens\":16384}}",
            .{ json_text.Str{ .s = chosen_model }, json_text.Str{ .s = chosen_model } },
        );
    }
    try out.appendSlice(allocator, "]}}}\n");
    return out.toOwnedSlice(allocator);
}

/// Builds `omp`'s `models.yml` pointing provider `sushi` at `<base_url>/v1`.
pub fn formatOmpModelsYml(
    allocator: std.mem.Allocator,
    base_url: []const u8,
    api_key: []const u8,
    chosen_model: []const u8,
    discovered: []const DiscoveredModel,
) ![]u8 {
    const trimmed_url = std.mem.trimEnd(u8, base_url, "/");
    const v1_url = if (std.mem.endsWith(u8, trimmed_url, "/v1"))
        try allocator.dupe(u8, trimmed_url)
    else
        try std.fmt.allocPrint(allocator, "{s}/v1", .{trimmed_url});
    defer allocator.free(v1_url);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.print(
        allocator,
        \\providers:
        \\  sushi:
        \\    baseUrl: {f}
        \\    api: openai-completions
        \\    apiKey: {f}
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
    ,
        .{ json_text.Str{ .s = v1_url }, json_text.Str{ .s = api_key } },
    );

    var has_chosen = false;
    for (discovered) |m| {
        if (std.mem.eql(u8, m.id, chosen_model)) has_chosen = true;
        try out.print(
            allocator,
            \\      - id: {f}
            \\        name: {f}
            \\        reasoning: true
            \\        input: [{s}]
            \\        cost:
            \\          input: 0
            \\          output: 0
            \\          cacheRead: 0
            \\          cacheWrite: 0
            \\        contextWindow: {d}
            \\        maxTokens: {d}
            \\
        ,
            .{
                json_text.Str{ .s = m.id },
                json_text.Str{ .s = m.id },
                if (m.vision) "text, image" else "text",
                m.context_window,
                m.max_tokens,
            },
        );
    }
    if (!has_chosen) {
        try out.print(
            allocator,
            \\      - id: {f}
            \\        name: {f}
            \\        reasoning: true
            \\        input: [text]
            \\        cost:
            \\          input: 0
            \\          output: 0
            \\          cacheRead: 0
            \\          cacheWrite: 0
            \\        contextWindow: 131072
            \\        maxTokens: 16384
            \\
        ,
            .{ json_text.Str{ .s = chosen_model }, json_text.Str{ .s = chosen_model } },
        );
    }
    return out.toOwnedSlice(allocator);
}

fn writePrivateFile(allocator: std.mem.Allocator, io: std.Io, abs_path: []const u8, content: []const u8) !void {
    const path_z = try allocator.dupeSentinel(u8, abs_path, 0);
    defer allocator.free(path_z);
    const flags: posix.O = .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true };
    const fd = std.c.open(path_z.ptr, flags, @as(c_uint, 0o600));
    if (fd < 0) return error.FileCreateFailed;
    defer _ = std.c.close(fd);
    _ = io;
    try writeAllFd(fd, content);
}

fn resolveTmpRoot() []const u8 {
    if (std.c.getenv("TMPDIR")) |t| {
        const trimmed = std.mem.trimEnd(u8, std.mem.span(t), "/");
        if (trimmed.len > 0) return trimmed;
    }
    return "/tmp";
}

fn createEphemeralAgentConfigDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    sushi_url: []const u8,
    api_key: []const u8,
    chosen_model: []const u8,
    discovered: []const DiscoveredModel,
) ![]u8 {
    const tmp_root = resolveTmpRoot();
    const seq = ephemeral_seq.fetchAdd(1, .monotonic);
    const dir_path = try std.fmt.allocPrint(allocator, "{s}/sushi-mcp-agent-{d}-{d}-{d}", .{
        tmp_root,
        std.c.getpid(),
        std.Io.Timestamp.now(io, .real).toNanoseconds(),
        seq,
    });
    errdefer allocator.free(dir_path);

    const dir_z = try allocator.dupeSentinel(u8, dir_path, 0);
    defer allocator.free(dir_z);
    if (std.c.mkdir(dir_z.ptr, 0o700) != 0) return error.DirCreateFailed;
    errdefer cleanupEphemeralDir(io, dir_path);

    const pi_json = try formatPiModelsJson(allocator, sushi_url, api_key, chosen_model, discovered);
    defer allocator.free(pi_json);
    const pi_path = try std.fs.path.join(allocator, &.{ dir_path, "models.json" });
    defer allocator.free(pi_path);
    try writePrivateFile(allocator, io, pi_path, pi_json);

    const omp_yml = try formatOmpModelsYml(allocator, sushi_url, api_key, chosen_model, discovered);
    defer allocator.free(omp_yml);
    const omp_path = try std.fs.path.join(allocator, &.{ dir_path, "models.yml" });
    defer allocator.free(omp_path);
    try writePrivateFile(allocator, io, omp_path, omp_yml);

    return dir_path;
}

fn cleanupEphemeralDir(io: std.Io, dir_path: []const u8) void {
    var parent = std.Io.Dir.openDirAbsolute(io, std.fs.path.dirname(dir_path) orelse return, .{}) catch return;
    defer parent.close(io);
    const base = std.fs.path.basename(dir_path);
    parent.deleteTree(io, base) catch {};
}

// ── Host Unit Tests ─────────────────────────────────────────────────────

test "mcp_pi_bridge: formatPiModelsJson, formatOmpModelsYml, and truncateUtf8" {
    const a = std.testing.allocator;
    const disc = [_]DiscoveredModel{
        .{ .id = "chat-test", .context_window = 65536, .max_tokens = 32768, .vision = true },
    };
    const pj = try formatPiModelsJson(a, "http://127.0.0.1:12345/", "tok-123", "chat-test", &disc);
    defer a.free(pj);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, pj, .{});
    defer parsed.deinit();
    const prov = parsed.value.object.get("providers").?.object.get("sushi").?.object;
    try std.testing.expectEqualStrings("http://127.0.0.1:12345/v1", prov.get("baseUrl").?.string);
    try std.testing.expectEqualStrings("openai-completions", prov.get("api").?.string);
    try std.testing.expectEqualStrings("tok-123", prov.get("apiKey").?.string);
    try std.testing.expectEqual(@as(usize, 1), prov.get("models").?.array.items.len);

    const oy = try formatOmpModelsYml(a, "http://127.0.0.1:12345", "tok-123", "other-model", &disc);
    defer a.free(oy);
    try std.testing.expect(std.mem.indexOf(u8, oy, "baseUrl: \"http://127.0.0.1:12345/v1\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, oy, "streamIdleTimeoutMs: 0") != null);
    try std.testing.expect(std.mem.indexOf(u8, oy, "id: \"chat-test\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, oy, "id: \"other-model\"") != null);

    // UTF-8 safe truncation never splits a 4-byte emoji.
    const emoji = "ab\xF0\x9F\x98\x80cd";
    try std.testing.expectEqualStrings("ab", truncateUtf8(emoji, 4));
    try std.testing.expectEqualStrings("ab\xF0\x9F\x98\x80", truncateUtf8(emoji, 6));
}

test "mcp_pi_bridge: full mock-RPC lifecycle, security guards, valid long event JSON, concurrent status/abort, and kqueue reap" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Create a workspace subdirectory to test confined `cwd` (and directory rejection in `isExecutableFile`).
    try tmp.dir.createDir(io, "sub", .default_dir);
    try std.testing.expect(!isExecutableFile(a, root_real));

    // Deterministic fake `omp`/`pi` `--mode rpc` executable using python3.
    const script_path = try std.fs.path.join(a, &.{ root_real, "mock_rpc_agent.py" });
    defer a.free(script_path);
    const script_body =
        \\#!/usr/bin/env python3
        \\import json, os, sys
        \\assert "--mode" in sys.argv and "rpc" in sys.argv, f"bad argv: {sys.argv}"
        \\cfg_dir = os.environ.get("PI_CODING_AGENT_DIR", "")
        \\assert cfg_dir == os.environ.get("OMP_CODING_AGENT_DIR", ""), "missing OMP_CODING_AGENT_DIR"
        \\assert "OMP_PROFILE" not in os.environ, "OMP_PROFILE not unset"
        \\assert os.path.isfile(os.path.join(cfg_dir, "models.json")), "missing models.json"
        \\assert os.path.isfile(os.path.join(cfg_dir, "models.yml")), "missing models.yml"
        \\def emit(obj):
        \\    sys.stdout.write(json.dumps(obj) + "\n")
        \\    sys.stdout.flush()
        \\emit({"type": "ready", "protocolVersion": 1})
        \\for raw in sys.stdin:
        \\    raw = raw.strip()
        \\    if not raw:
        \\        continue
        \\    cmd = json.loads(raw)
        \\    t = cmd.get("type")
        \\    cid = cmd.get("id")
        \\    sb = cmd.get("streamingBehavior")
        \\    if t == "prompt" and sb == "followUp":
        \\        emit({"id": cid, "type": "response", "command": "prompt", "success": True, "data": {"disposition": "started"}})
        \\        emit({"type": "agent_start"})
        \\        emit({"type": "turn_start"})
        \\        # Emit a long error response with many quotes/backslashes to verify recent_events JSON validity.
        \\        emit({"id": "bad", "type": "response", "command": "x" * 300, "success": False, "error": '\"\\' * 200})
        \\        emit({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "followup:" + cmd["message"]}]}})
        \\        emit({"type": "turn_end"})
        \\        emit({"type": "agent_end", "willRetry": False})
        \\        emit({"type": "agent_settled", "aborted": False})
        \\    elif t == "prompt":
        \\        emit({"id": cid, "type": "response", "command": "prompt", "success": True, "data": {"disposition": "started"}})
        \\        emit({"type": "agent_start"})
        \\        emit({"type": "turn_start"})
        \\        emit({"type": "tool_execution_start", "toolCallId": "tc1", "toolName": "read", "args": {"path": "a.txt"}})
        \\        emit({"type": "tool_execution_end", "toolCallId": "tc1", "toolName": "read", "isError": False})
        \\        emit({"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "contentIndex": 0, "delta": "init:" + cmd["message"]}})
        \\    elif t == "steer":
        \\        emit({"id": cid, "type": "response", "command": "steer", "success": True, "data": {"disposition": "queued"}})
        \\        emit({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "steered:" + cmd["message"]}]}})
        \\        emit({"type": "turn_end"})
        \\        emit({"type": "agent_end", "willRetry": False})
        \\        emit({"type": "agent_settled", "aborted": False})
        \\    elif t == "abort":
        \\        emit({"id": cid, "type": "response", "command": "abort", "success": True})
        \\        emit({"type": "agent_settled", "aborted": True})
        \\
    ;
    try writePrivateFile(a, io, script_path, script_body);
    const script_z = try a.dupeSentinel(u8, script_path, 0);
    defer a.free(script_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(script_z.ptr, 0o700));

    var bridge = Bridge.init(a, io, "http://127.0.0.1:1", root_real, "test-key", script_path);
    defer bridge.deinit();

    // Security guards: path escape, arbitrary per-call agent path, and leading '-' flag smuggling.
    try std.testing.expectError(error.CwdOutsideWorkspace, bridge.spawn(.{ .prompt = "hi", .cwd = "../escape" }, null));
    try std.testing.expectError(error.UnsupportedAgent, bridge.spawn(.{ .prompt = "hi", .agent = "/bin/sh" }, null));
    try std.testing.expectError(error.UnsupportedAgent, bridge.spawn(.{ .prompt = "hi", .agent = "python3" }, null));
    try std.testing.expectError(error.InvalidToolArgument, bridge.spawn(.{ .prompt = "hi", .tools = "--evil" }, null));
    try std.testing.expectError(error.InvalidThinkingArgument, bridge.spawn(.{ .prompt = "hi", .thinking = "-x" }, null));

    // 1. Spawn inside confined `sub` directory.
    const spawn_json = try bridge.spawn(.{
        .prompt = "hello",
        .cwd = "sub",
        .model = "mock-model",
    }, null);
    defer a.free(spawn_json);

    var spawn_parsed = try std.json.parseFromSlice(std.json.Value, a, spawn_json, .{});
    defer spawn_parsed.deinit();
    const wid = spawn_parsed.value.object.get("worker_id").?.string;
    const child_pid: posix.pid_t = @intCast(spawn_parsed.value.object.get("pid").?.integer);

    // Exercise concurrent `status(null)` + `status(wid, wait_ms)` to confirm zero AB-BA deadlock.
    const ListRunner = struct {
        b: *Bridge,
        fn run(self: @This()) void {
            for (0..10) |_| {
                if (self.b.status(null, 0, 10, null)) |s| self.b.allocator.free(s) else |_| {}
                std.Io.sleep(self.b.io, .fromMilliseconds(2), .awake) catch {};
            }
        }
    };
    const list_t = try std.Thread.spawn(.{}, ListRunner.run, .{ListRunner{ .b = &bridge }});
    const short_wait = try bridge.status(wid, 30, 20, null);
    a.free(short_wait);
    list_t.join();

    // Wait briefly for initial streaming turn to register tool_calls & running state.
    var saw_running = false;
    for (0..40) |_| {
        const st_json = try bridge.status(wid, 0, 20, null);
        defer a.free(st_json);
        var st_p = try std.json.parseFromSlice(std.json.Value, a, st_json, .{});
        defer st_p.deinit();
        if (st_p.value.object.get("tool_calls").?.integer == 1 and
            std.mem.eql(u8, st_p.value.object.get("latest_assistant_text").?.string, "init:hello"))
        {
            saw_running = true;
            try std.testing.expectEqualStrings("running", st_p.value.object.get("state").?.string);
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(25), .awake) catch {};
    }
    try std.testing.expect(saw_running);

    // 2. Steer mid-turn -> worker finishes turn and becomes idle.
    const steer_json = try bridge.steer(wid, "pivot now");
    defer a.free(steer_json);

    const st_after_steer = try bridge.status(wid, 3000, 20, null);
    defer a.free(st_after_steer);
    var p_steer = try std.json.parseFromSlice(std.json.Value, a, st_after_steer, .{});
    defer p_steer.deinit();
    try std.testing.expectEqualStrings("idle", p_steer.value.object.get("state").?.string);
    try std.testing.expectEqualStrings("steered:pivot now", p_steer.value.object.get("latest_assistant_text").?.string);

    // 3. Follow-up (`prompt` with `streamingBehavior: "followUp"`) -> runs turn 2 + verifies oversized event JSON stays valid!
    const fu_json = try bridge.followUp(wid, "check tests");
    defer a.free(fu_json);

    const st_after_fu = try bridge.status(wid, 3000, 20, null);
    defer a.free(st_after_fu);
    var p_fu = try std.json.parseFromSlice(std.json.Value, a, st_after_fu, .{});
    defer p_fu.deinit();
    try std.testing.expectEqualStrings("idle", p_fu.value.object.get("state").?.string);
    try std.testing.expectEqualStrings("followup:check tests", p_fu.value.object.get("latest_assistant_text").?.string);
    try std.testing.expectEqual(@as(i64, 2), p_fu.value.object.get("turns").?.integer);
    try std.testing.expect(p_fu.value.object.get("recent_events").?.array.items.len > 0);

    // 4. Soft abort, then concurrent terminating abort + shutdownAll (proves zero double-join / double-close).
    const ab_soft = try bridge.abort(wid, false);
    defer a.free(ab_soft);
    try std.testing.expect(std.mem.indexOf(u8, ab_soft, "\"terminated\":false") != null);

    const AbortRunner = struct {
        b: *Bridge,
        id: []const u8,
        fn run(self: @This()) void {
            if (self.b.abort(self.id, true)) |s| self.b.allocator.free(s) else |_| {}
        }
    };
    const ab_t = try std.Thread.spawn(.{}, AbortRunner.run, .{AbortRunner{ .b = &bridge, .id = wid }});
    const ab_hard = try bridge.abort(wid, true);
    defer a.free(ab_hard);
    ab_t.join();
    try std.testing.expect(std.mem.indexOf(u8, ab_hard, "\"terminated\":true") != null);

    // Verify zero zombie/lingering process (`kill(pid, 0)` returns ESRCH).
    const probe = std.c.kill(child_pid, @fromBackingInt(@intCast(0)));
    try std.testing.expect(probe != 0);
    try std.testing.expectEqual(posix.E.SRCH, posix.errno(probe));
}

test "mcp_pi_bridge: parseDiscoveredModels honors meta.default_max_tokens (256000) and ctx fallback" {
    const a = std.testing.allocator;
    const body =
        \\{"object":"list","data":[
        \\  {"id":"dsv41","loaded":true,"context_length":1000000,"max_model_len":1000000,"meta":{"default_max_tokens":256000}},
        \\  {"id":"fallback-1m","loaded":false,"context_length":1000000},
        \\  {"id":"small-32k","loaded":false,"context_length":32768,"meta":{"default_max_tokens":131072}}
        \\]}
    ;
    var models = parseDiscoveredModels(a, body);
    defer {
        for (models.items) |m| a.free(m.id);
        models.deinit(a);
    }
    try std.testing.expectEqual(@as(usize, 3), models.items.len);
    try std.testing.expectEqualStrings("dsv41", models.items[0].id);
    try std.testing.expectEqual(@as(u64, 256000), models.items[0].max_tokens);
    try std.testing.expectEqual(@as(u64, 256000), models.items[1].max_tokens);
    // Clamped to context_window when default_max_tokens exceeds ctx.
    try std.testing.expectEqual(@as(u64, 32768), models.items[2].max_tokens);
}
