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
const native_worker = @import("native_worker.zig");
const worker_log = @import("worker_log.zig");

pub const MAX_WORKERS: usize = 64;
pub const MAX_RECENT_EVENTS: usize = native_worker.MAX_RECENT_EVENTS;
pub const MAX_EVENT_FIELD_BYTES: usize = native_worker.MAX_EVENT_FIELD_BYTES;
pub const MAX_ASSISTANT_TEXT_BYTES: usize = native_worker.MAX_ASSISTANT_TEXT_BYTES;
pub const MAX_STDERR_TAIL_BYTES: usize = native_worker.MAX_STDERR_TAIL_BYTES;
pub const MAX_RPC_LINE_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_WAIT_MS: u64 = 30_000;

pub const WorkerState = native_worker.WorkerState;
pub const DeliveryMode = native_worker.DeliveryMode;
pub const BoardHooks = native_worker.BoardHooks;

pub const AgentFlavor = enum {
    sushi,
    omp,
    pi,
    generic,

    pub fn detect(exe_path: []const u8) AgentFlavor {
        if (std.mem.eql(u8, exe_path, "builtin:sushi") or
            std.mem.eql(u8, exe_path, "sushi") or
            std.mem.eql(u8, exe_path, "native"))
        {
            return .sushi;
        }
        const base = std.fs.path.basename(exe_path);
        if (std.mem.eql(u8, base, "omp")) return .omp;
        if (std.mem.eql(u8, base, "pi")) return .pi;
        return .generic;
    }
};

/// Validates a human-friendly worker name: `1..=32` bytes, first byte `[a-z0-9]`,
/// remaining bytes `[a-z0-9_-]`, and never the reserved broadcast name `"all"`.
pub fn isValidWorkerName(name: []const u8) bool {
    if (name.len == 0 or name.len > 32) return false;
    if (std.mem.eql(u8, name, "all")) return false;
    if (!std.ascii.isLower(name[0]) and !std.ascii.isDigit(name[0])) return false;
    for (name[1..]) |c| {
        if (!std.ascii.isLower(c) and !std.ascii.isDigit(c) and c != '-' and c != '_') return false;
    }
    return true;
}

pub const SpawnRequest = struct {
    prompt: []const u8,
    agent: ?[]const u8 = null,
    cwd: ?[]const u8 = null,
    model: ?[]const u8 = null,
    tools: ?[]const u8 = null,
    thinking: ?[]const u8 = null,
    system_prompt: ?[]const u8 = null,
    append_system_prompt: ?[]const u8 = null,
    /// Optional human-friendly worker name (see `isValidWorkerName`); defaults to the worker id.
    name: ?[]const u8 = null,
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
    return native_worker.truncateUtf8(s, max_bytes);
}

/// Returns the first non-empty trimmed line from `stderr_bytes`, truncated UTF-8 safely to <=160 bytes.
fn firstNonEmptyLinePreview(stderr_bytes: []const u8) ?[]const u8 {
    var it = std.mem.splitScalar(u8, stderr_bytes, '\n');
    while (it.next()) |raw_line| {
        const trimmed = std.mem.trim(u8, raw_line, " \t\r");
        if (trimmed.len > 0) {
            return truncateUtf8(trimmed, MAX_EVENT_FIELD_BYTES);
        }
    }
    return null;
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
    name: []u8,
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

    native: ?*native_worker.NativeWorker = null,
    tel: native_worker.Telemetry,

    // `stdoutReaderMain`-thread-only accumulators for `omp`/`pi` workers (no mutex needed).
    thinking_buf: std.ArrayList(u8) = .empty,
    active_tool_start_ms: ?i64 = null,
    turn_start_ms: ?i64 = null,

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

    /// Sends a JSONL command while caller already holds `self.stdin_mu`.
    fn sendCommandLocked(self: *Worker, cmd_type: []const u8, message: ?[]const u8, streaming_behavior: ?[]const u8) ![]u8 {
        self.cmd_seq += 1;
        const cid = try std.fmt.allocPrint(self.allocator, "{s}-{d}", .{ cmd_type, self.cmd_seq });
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
        const f = self.stdin_file orelse return error.WorkerNotRunning;
        const fd = f.handle;
        try writeAllFd(fd, payload);
        try writeAllFd(fd, "\n");
        return cid;
    }

    fn sendCommand(self: *Worker, cmd_type: []const u8, message: ?[]const u8, streaming_behavior: ?[]const u8) ![]u8 {
        self.stdin_mu.lockUncancelable(self.io);
        defer self.stdin_mu.unlock(self.io);
        return self.sendCommandLocked(cmd_type, message, streaming_behavior);
    }

    /// Appends an already-valid, bounded JSON event string to the ring buffer (never slices raw JSON).
    fn pushEventLocked(self: *Worker, valid_event_json: []const u8) void {
        self.tel.pushEventLocked(valid_event_json);
    }

    fn setLastErrorLocked(self: *Worker, msg: []const u8) void {
        self.tel.setLastErrorLocked(msg);
    }

    fn setActiveToolLocked(self: *Worker, tool_name: ?[]const u8) void {
        self.tel.setActiveToolLocked(tool_name);
    }

    fn flushThinkingLog(self: *Worker, turn_no: u64) void {
        if (self.thinking_buf.items.len == 0) return;
        const sum = worker_log.makeCompactSummary(self.allocator, self.thinking_buf.items, worker_log.MAX_SUMMARY_BYTES) catch null;
        defer if (sum) |s| self.allocator.free(s);
        self.tel.appendLog(.{
            .turn = turn_no,
            .category = .thinking,
            .kind = "thinking",
            .summary = sum orelse worker_log.truncateUtf8(self.thinking_buf.items, worker_log.MAX_SUMMARY_BYTES),
            .text = self.thinking_buf.items,
        });
        self.thinking_buf.clearRetainingCapacity();
    }

    fn extractRpcToolArgs(allocator: std.mem.Allocator, obj: std.json.ObjectMap) ?[]u8 {
        for ([_][]const u8{ "args", "arguments", "input" }) |k| {
            if (obj.get(k)) |v| {
                if (v == .string) return allocator.dupe(u8, v.string) catch null;
                if (v != .null) return std.json.Stringify.valueAlloc(allocator, v, .{}) catch null;
            }
        }
        return null;
    }

    fn extractRpcToolResult(allocator: std.mem.Allocator, obj: std.json.ObjectMap) ?[]u8 {
        for ([_][]const u8{ "result", "output" }) |k| {
            if (obj.get(k)) |v| {
                if (v == .string) return allocator.dupe(u8, v.string) catch null;
                if (v == .object) {
                    if (v.object.get("content")) |cv| {
                        if (cv == .string) return allocator.dupe(u8, cv.string) catch null;
                        if (cv == .array) {
                            var buf: std.ArrayList(u8) = .empty;
                            for (cv.array.items) |blk| {
                                if (blk != .object) continue;
                                if (blk.object.get("text")) |tv| if (tv == .string) {
                                    if (buf.items.len > 0) buf.append(allocator, '\n') catch {};
                                    appendBounded(allocator, &buf, tv.string, worker_log.MAX_DISK_TEXT_BYTES);
                                };
                            }
                            if (buf.items.len > 0) return buf.toOwnedSlice(allocator) catch blk: {
                                buf.deinit(allocator);
                                break :blk null;
                            };
                            buf.deinit(allocator);
                        }
                    }
                }
                if (v != .null) return std.json.Stringify.valueAlloc(allocator, v, .{}) catch null;
            }
        }
        return null;
    }

    fn appendBounded(allocator: std.mem.Allocator, list: *std.ArrayList(u8), chunk: []const u8, cap: usize) void {
        native_worker.Telemetry.appendBounded(allocator, list, chunk, cap);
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
            self.tel.mu.lockUncancelable(self.io);
            self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
            self.tel.mu.unlock(self.io);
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

        // Extract any variable-size RPC payloads BEFORE acquiring `self.tel.mu`.
        var rpc_tool_args: ?[]u8 = null;
        defer if (rpc_tool_args) |s| a.free(s);
        var rpc_tool_args_sum: ?[]u8 = null;
        defer if (rpc_tool_args_sum) |s| a.free(s);
        var rpc_tool_result: ?[]u8 = null;
        defer if (rpc_tool_result) |s| a.free(s);
        if (std.mem.eql(u8, typ, "tool_execution_start")) {
            const tn_raw = if (obj.get("toolName")) |v| (if (v == .string) v.string else "unknown") else "unknown";
            rpc_tool_args = extractRpcToolArgs(a, obj);
            if (rpc_tool_args) |raw_args| {
                rpc_tool_args_sum = worker_log.formatToolArgsSummary(a, tn_raw, raw_args) catch null;
            }
        } else if (std.mem.eql(u8, typ, "tool_execution_end")) {
            rpc_tool_result = extractRpcToolResult(a, obj);
        }

        // Track post-unlock log emissions so `WorkerLog.mu` is never acquired under `self.tel.mu`.
        var turn_snap: u64 = 0;
        var flush_thinking = false;
        var log_turn_start = false;
        var log_turn_end = false;
        var log_idle = false;
        var log_abort = false;
        var log_error_msg: ?[]u8 = null;
        defer if (log_error_msg) |s| a.free(s);
        var log_assistant_text: ?[]u8 = null;
        defer if (log_assistant_text) |s| a.free(s);
        var log_tool_start_name: ?[]u8 = null;
        defer if (log_tool_start_name) |s| a.free(s);
        var log_tool_end_name: ?[]u8 = null;
        defer if (log_tool_end_name) |s| a.free(s);
        var log_tool_end_err = false;

        self.tel.mu.lockUncancelable(self.io);
        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
        if (std.mem.eql(u8, typ, "ready") or std.mem.eql(u8, typ, "available_commands_update")) {
            self.tel.mu.unlock(self.io);
            return;
        }
        var notify = false;

        if (std.mem.eql(u8, typ, "response")) {
            const cmd_raw = if (obj.get("command")) |v| (if (v == .string) v.string else "") else "";
            const ok = if (obj.get("success")) |v| (if (v == .bool) v.bool else false) else false;
            if (!ok) {
                const err_raw = if (obj.get("error")) |v| (if (v == .string) v.string else "command failed") else "command failed";
                self.setLastErrorLocked(err_raw);
                log_error_msg = a.dupe(u8, err_raw) catch null;
                if (std.mem.eql(u8, cmd_raw, "prompt")) {
                    self.tel.state = .@"error";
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
                            if (self.tel.state == .running) {
                                self.tel.state = .idle;
                                log_idle = true;
                                notify = true;
                            }
                        };
                    };
                }
            }
        } else if (std.mem.eql(u8, typ, "agent_start")) {
            self.tel.state = .running;
            self.tel.saw_agent_end = false;
            self.tel.run_had_error = false;
            self.tel.aborted = false;
            self.tel.thinking_chars = 0;
            self.tel.clearLiveThinkingLocked();
            self.tel.stream_text_buf.clearRetainingCapacity();
            self.pushEventLocked("{\"type\":\"agent_start\"}");
            notify = true;
        } else if (std.mem.eql(u8, typ, "turn_start")) {
            self.tel.state = .running;
            self.tel.saw_agent_end = false;
            self.tel.turns += 1;
            self.tel.thinking_chars = 0;
            self.tel.clearLiveThinkingLocked();
            log_turn_start = true;
            flush_thinking = true;
            const ev = std.fmt.allocPrint(a, "{{\"type\":\"turn_start\",\"turn\":{d}}}", .{self.tel.turns}) catch null;
            if (ev) |s| {
                defer a.free(s);
                self.pushEventLocked(s);
            }
        } else if (std.mem.eql(u8, typ, "message_update")) {
            if (obj.get("assistantMessageEvent")) |ame| if (ame == .object) {
                if (ame.object.get("type")) |at| if (at == .string) {
                    if (std.mem.eql(u8, at.string, "text_delta")) {
                        if (ame.object.get("delta")) |dv| if (dv == .string) {
                            if (self.thinking_buf.items.len > 0) {
                                self.tel.clearLiveThinkingLocked();
                                flush_thinking = true;
                            }
                            appendBounded(a, &self.tel.stream_text_buf, dv.string, MAX_ASSISTANT_TEXT_BYTES);
                        };
                    } else if (std.mem.eql(u8, at.string, "text_end")) {
                        if (ame.object.get("content")) |cv| if (cv == .string) {
                            self.tel.stream_text_buf.clearRetainingCapacity();
                            appendBounded(a, &self.tel.stream_text_buf, cv.string, MAX_ASSISTANT_TEXT_BYTES);
                        };
                    } else if (std.mem.eql(u8, at.string, "thinking_delta")) {
                        if (ame.object.get("delta")) |dv| if (dv == .string) {
                            self.tel.thinking_chars += dv.string.len;
                            self.tel.appendLiveThinkingLocked(dv.string);
                            appendBounded(a, &self.thinking_buf, dv.string, worker_log.MAX_DISK_TEXT_BYTES);
                        };
                    } else if (std.mem.eql(u8, at.string, "thinking_end")) {
                        if (ame.object.get("content")) |cv| if (cv == .string) {
                            self.tel.thinking_chars = @max(self.tel.thinking_chars, cv.string.len);
                            if (cv.string.len > self.thinking_buf.items.len) {
                                self.thinking_buf.clearRetainingCapacity();
                                appendBounded(a, &self.thinking_buf, cv.string, worker_log.MAX_DISK_TEXT_BYTES);
                            }
                        };
                        self.tel.clearLiveThinkingLocked();
                        flush_thinking = true;
                    } else if (std.mem.eql(u8, at.string, "error")) {
                        self.tel.run_had_error = true;
                        self.tel.clearLiveThinkingLocked();
                        flush_thinking = true;
                        if (ame.object.get("error")) |ev| {
                            if (ev == .string) {
                                self.setLastErrorLocked(ev.string);
                                log_error_msg = a.dupe(u8, ev.string) catch null;
                            } else if (ev == .object) {
                                if (ev.object.get("errorMessage")) |em| if (em == .string) {
                                    self.setLastErrorLocked(em.string);
                                    log_error_msg = a.dupe(u8, em.string) catch null;
                                };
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
                                } else if (std.mem.eql(u8, bt, "thinking") and self.thinking_buf.items.len == 0) {
                                    if (blk.object.get("thinking")) |tv| if (tv == .string) {
                                        appendBounded(a, &self.thinking_buf, tv.string, worker_log.MAX_DISK_TEXT_BYTES);
                                    };
                                }
                            }
                        }
                    }
                    if (extracted.items.len > 0) {
                        self.tel.latest_assistant_text.clearRetainingCapacity();
                        appendBounded(a, &self.tel.latest_assistant_text, extracted.items, MAX_ASSISTANT_TEXT_BYTES);
                        log_assistant_text = a.dupe(u8, extracted.items) catch null;
                    }
                    // Unconditionally clear live streaming & thinking counters once an assistant message ends.
                    self.tel.stream_text_buf.clearRetainingCapacity();
                    self.tel.thinking_chars = 0;
                    self.tel.clearLiveThinkingLocked();
                    flush_thinking = true;
                    if (mv.object.get("stopReason")) |sr| if (sr == .string) {
                        if (std.mem.eql(u8, sr.string, "error")) {
                            self.tel.run_had_error = true;
                        } else if (std.mem.eql(u8, sr.string, "aborted")) {
                            self.tel.aborted = true;
                        }
                    };
                    if (mv.object.get("errorMessage")) |em| if (em == .string and em.string.len > 0) {
                        self.tel.run_had_error = true;
                        self.setLastErrorLocked(em.string);
                        log_error_msg = a.dupe(u8, em.string) catch null;
                    };
                }
            };
        } else if (std.mem.eql(u8, typ, "tool_execution_start")) {
            self.tel.tool_calls += 1;
            self.tel.thinking_chars = 0;
            self.tel.clearLiveThinkingLocked();
            flush_thinking = true;
            const tn_raw = if (obj.get("toolName")) |v| (if (v == .string) v.string else "unknown") else "unknown";
            const tn = truncateUtf8(tn_raw, MAX_EVENT_FIELD_BYTES);
            self.tel.setActiveToolWithArgsLocked(tn, rpc_tool_args_sum);
            log_tool_start_name = a.dupe(u8, tn) catch null;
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
            log_tool_end_name = a.dupe(u8, tn) catch null;
            log_tool_end_err = is_err;
            const ev = std.fmt.allocPrint(a, "{{\"type\":\"tool_execution_end\",\"tool\":{f},\"isError\":{s}}}", .{
                json_text.Str{ .s = tn },
                if (is_err) "true" else "false",
            }) catch null;
            if (ev) |s| {
                defer a.free(s);
                self.pushEventLocked(s);
            }
        } else if (std.mem.eql(u8, typ, "turn_end")) {
            self.tel.clearLiveThinkingLocked();
            flush_thinking = true;
            log_turn_end = true;
            self.pushEventLocked("{\"type\":\"turn_end\"}");
        } else if (std.mem.eql(u8, typ, "agent_end")) {
            const will_retry = if (obj.get("willRetry")) |v| (v == .bool and v.bool) else false;
            if (!will_retry) {
                if (self.tel.stream_text_buf.items.len > 0) {
                    self.tel.latest_assistant_text.clearRetainingCapacity();
                    appendBounded(a, &self.tel.latest_assistant_text, self.tel.stream_text_buf.items, MAX_ASSISTANT_TEXT_BYTES);
                    self.tel.stream_text_buf.clearRetainingCapacity();
                }
                self.tel.thinking_chars = 0;
                self.tel.clearLiveThinkingLocked();
                flush_thinking = true;
                self.setActiveToolLocked(null);
                self.tel.saw_agent_end = true;
                self.tel.state = if (self.tel.run_had_error) .@"error" else .idle;
                if (!self.tel.run_had_error) log_idle = true;
                self.pushEventLocked("{\"type\":\"agent_end\"}");
                notify = true;
            }
        } else if (std.mem.eql(u8, typ, "agent_settled")) {
            const aborted_v = if (obj.get("aborted")) |v| (v == .bool and v.bool) else false;
            self.tel.aborted = aborted_v;
            self.tel.thinking_chars = 0;
            self.tel.clearLiveThinkingLocked();
            flush_thinking = true;
            self.setActiveToolLocked(null);
            // If `agent_end` already settled the prior turn and a caller has since woken the worker
            // back to `.running` before this trailing `agent_settled` was drained, do not clobber `.running`.
            const trailing_after_end = self.tel.saw_agent_end and !aborted_v;
            self.tel.saw_agent_end = false;
            if (!trailing_after_end and self.tel.state == .running) {
                self.tel.state = if (self.tel.run_had_error) .@"error" else .idle;
                if (aborted_v) {
                    log_abort = true;
                } else if (!self.tel.run_had_error) {
                    log_idle = true;
                }
            } else if (aborted_v) {
                log_abort = true;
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
        turn_snap = self.tel.turns;

        self.tel.mu.unlock(self.io);

        // Emit structured `WorkerLog` entries outside `self.tel.mu`.
        if (flush_thinking) self.flushThinkingLog(turn_snap);
        if (log_turn_start) {
            self.turn_start_ms = std.Io.Timestamp.now(self.io, .awake).toMilliseconds();
            var tbuf: [64]u8 = undefined;
            const tsum = std.fmt.bufPrint(&tbuf, "turn {d} started", .{turn_snap}) catch "turn started";
            self.tel.appendLog(.{
                .turn = turn_snap,
                .category = .lifecycle,
                .kind = "turn_start",
                .summary = tsum,
            });
        }
        if (log_assistant_text) |txt| {
            const asum = worker_log.makeCompactSummary(a, txt, worker_log.MAX_SUMMARY_BYTES) catch null;
            defer if (asum) |s| a.free(s);
            self.tel.appendLog(.{
                .turn = turn_snap,
                .category = .assistant,
                .kind = "assistant",
                .summary = asum orelse worker_log.truncateUtf8(txt, worker_log.MAX_SUMMARY_BYTES),
                .text = txt,
            });
        }
        if (log_tool_start_name) |tn| {
            self.active_tool_start_ms = std.Io.Timestamp.now(self.io, .awake).toMilliseconds();
            self.tel.appendLog(.{
                .turn = turn_snap,
                .category = .tool,
                .kind = "tool_start",
                .tool = tn,
                .summary = rpc_tool_args_sum,
                .text = rpc_tool_args,
            });
        }
        if (log_tool_end_name) |tn| {
            const dur_ms: ?i64 = if (self.active_tool_start_ms) |t0|
                @max(@as(i64, 0), std.Io.Timestamp.now(self.io, .awake).toMilliseconds() - t0)
            else
                null;
            self.active_tool_start_ms = null;
            const res_sum: ?[]const u8 = if (rpc_tool_result) |r|
                worker_log.firstLinePreview(r, worker_log.MAX_SUMMARY_BYTES)
            else
                null;
            self.tel.appendLog(.{
                .turn = turn_snap,
                .category = .tool,
                .kind = "tool_end",
                .tool = tn,
                .is_error = log_tool_end_err,
                .duration_ms = dur_ms,
                .summary = res_sum,
                .text = rpc_tool_result,
            });
        }
        if (log_turn_end) {
            const dur_ms: ?i64 = if (self.turn_start_ms) |t0|
                @max(@as(i64, 0), std.Io.Timestamp.now(self.io, .awake).toMilliseconds() - t0)
            else
                null;
            self.turn_start_ms = null;
            var tbuf: [64]u8 = undefined;
            const tsum = std.fmt.bufPrint(&tbuf, "turn {d} ended", .{turn_snap}) catch "turn ended";
            self.tel.appendLog(.{
                .turn = turn_snap,
                .category = .lifecycle,
                .kind = "turn_end",
                .duration_ms = dur_ms,
                .summary = tsum,
            });
        }
        if (log_error_msg) |em| {
            self.tel.appendLog(.{
                .turn = turn_snap,
                .category = .lifecycle,
                .kind = "error",
                .is_error = true,
                .summary = em,
                .text = em,
            });
        }
        if (log_abort) {
            self.tel.appendLog(.{
                .turn = turn_snap,
                .category = .lifecycle,
                .kind = "abort",
                .summary = "turn aborted",
            });
        }
        if (log_idle) {
            self.tel.appendLog(.{
                .turn = turn_snap,
                .category = .lifecycle,
                .kind = "idle",
                .summary = "worker idle",
            });
        }

        if (notify) self.tel.cv.broadcast(self.io);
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
            self.tel.mu.lockUncancelable(self.io);
            const slice = buf[0..nu];
            if (self.tel.stderr_tail.items.len + slice.len > MAX_STDERR_TAIL_BYTES) {
                const excess = self.tel.stderr_tail.items.len + slice.len - MAX_STDERR_TAIL_BYTES;
                if (excess >= self.tel.stderr_tail.items.len) {
                    self.tel.stderr_tail.clearRetainingCapacity();
                    const keep_from = slice.len - @min(slice.len, MAX_STDERR_TAIL_BYTES);
                    self.tel.stderr_tail.appendSlice(self.allocator, slice[keep_from..]) catch {};
                } else {
                    std.mem.copyForwards(u8, self.tel.stderr_tail.items[0 .. self.tel.stderr_tail.items.len - excess], self.tel.stderr_tail.items[excess..]);
                    self.tel.stderr_tail.shrinkRetainingCapacity(self.tel.stderr_tail.items.len - excess);
                    self.tel.stderr_tail.appendSlice(self.allocator, slice) catch {};
                }
            } else {
                self.tel.stderr_tail.appendSlice(self.allocator, slice) catch {};
            }
            self.tel.mu.unlock(self.io);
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

        var exit_turn: u64 = 0;
        var exit_stderr: ?[]u8 = null;
        defer if (exit_stderr) |s| self.allocator.free(s);

        self.tel.mu.lockUncancelable(self.io);
        exit_turn = self.tel.turns;
        if (self.tel.stream_text_buf.items.len > 0 and self.tel.latest_assistant_text.items.len == 0) {
            appendBounded(self.allocator, &self.tel.latest_assistant_text, self.tel.stream_text_buf.items, MAX_ASSISTANT_TEXT_BYTES);
        }
        self.tel.stream_text_buf.clearRetainingCapacity();
        self.tel.thinking_chars = 0;
        self.tel.clearLiveThinkingLocked();
        self.setActiveToolLocked(null);
        self.tel.exit_code = exit_code;
        self.tel.state = .exited;
        self.tel.last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds();
        if (exit_code != 0 and self.tel.stderr_tail.items.len > 0) {
            exit_stderr = self.allocator.dupe(u8, self.tel.stderr_tail.items) catch null;
        }
        const ev = std.fmt.allocPrint(self.allocator, "{{\"type\":\"exited\",\"exit_code\":{d}}}", .{exit_code}) catch null;
        if (ev) |s| {
            defer self.allocator.free(s);
            self.pushEventLocked(s);
        }
        self.tel.mu.unlock(self.io);

        self.flushThinkingLog(exit_turn);
        {
            var ebuf: [64]u8 = undefined;
            const esum = std.fmt.bufPrint(&ebuf, "exited (code={d})", .{exit_code}) catch "exited";
            self.tel.appendLog(.{
                .turn = exit_turn,
                .category = .lifecycle,
                .kind = "exit",
                .is_error = if (exit_code != 0) true else null,
                .summary = esum,
                .text = exit_stderr,
            });
        }
        self.tel.cv.broadcast(self.io);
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
        if (self.native) |nw| {
            nw.terminateAndJoin();
            return;
        }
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
        if (self.ephemeral_dir.len > 0) cleanupEphemeralDir(self.io, self.ephemeral_dir);
    }

    /// Sleeps for the full remaining timeout on `tel.cv` (0% polling CPU; woken immediately by `stdoutReaderMain`).
    fn waitExited(self: *Worker, timeout_ms: u64) bool {
        const deadline_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds() +
            @as(i96, @intCast(timeout_ms)) * std.time.ns_per_ms;
        self.tel.mu.lockUncancelable(self.io);
        defer self.tel.mu.unlock(self.io);
        while (self.tel.state != .exited) {
            const now_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds();
            if (now_ns >= deadline_ns) return false;
            const rem_ns = deadline_ns - now_ns;
            const rem_ms: i64 = @intCast(@max(@as(i96, 1), @divTrunc(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms)));
            self.tel.cv.waitTimeout(self.io, &self.tel.mu, .{
                .duration = .{ .raw = .fromMilliseconds(rem_ms), .clock = .awake },
            }) catch {};
        }
        return true;
    }

    fn deinit(self: *Worker) void {
        const a = self.allocator;
        if (self.native) |nw| {
            nw.deinit();
            self.native = null;
        } else {
            self.terminateAndJoin();
        }
        a.free(self.id);
        a.free(self.name);
        a.free(self.agent_exe);
        a.free(self.cwd);
        a.free(self.model);
        a.free(self.ephemeral_dir);
        self.thinking_buf.deinit(a);
        self.tel.deinit();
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
    /// Owned MCP endpoint URL exported to children as `SUSHI_MCP_URL` (guarded by `mu`).
    mcp_url: ?[]u8 = null,
    /// Optional in-process board hooks used by built-in `.sushi` workers (guarded by `mu`).
    board_hooks: ?BoardHooks = null,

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
                w.tel.mu.lockUncancelable(self.io);
                w.tel.cv.broadcast(self.io);
                w.tel.mu.unlock(self.io);
            }
            for (list) |w| w.terminateAndJoin();
        } else {
            var idx: usize = 0;
            while (true) : (idx += 1) {
                self.mu.lockUncancelable(self.io);
                const w_opt: ?*Worker = if (idx < self.workers.items.len) self.workers.items[idx] else null;
                self.mu.unlock(self.io);
                const w = w_opt orelse break;
                w.tel.mu.lockUncancelable(self.io);
                w.tel.cv.broadcast(self.io);
                w.tel.mu.unlock(self.io);
                w.terminateAndJoin();
            }
        }
    }

    pub fn deinit(self: *Bridge) void {
        self.shutdownAll();
        self.mu.lockUncancelable(self.io);
        const list = self.workers;
        self.workers = .empty;
        const mcp_url = self.mcp_url;
        self.mcp_url = null;
        self.mu.unlock(self.io);
        for (list.items) |w| w.deinit();
        var mutable = list;
        mutable.deinit(self.allocator);
        if (mcp_url) |u| self.allocator.free(u);
    }

    /// Replaces (or clears when empty) the owned MCP endpoint URL exported to future children as `SUSHI_MCP_URL`.
    pub fn setMcpUrl(self: *Bridge, url: []const u8) !void {
        const copy: ?[]u8 = if (url.len > 0) try self.allocator.dupe(u8, url) else null;
        self.mu.lockUncancelable(self.io);
        if (self.mcp_url) |old| self.allocator.free(old);
        self.mcp_url = copy;
        self.mu.unlock(self.io);
    }

    /// Attaches (or clears) in-process message-board hooks for built-in `.sushi` native workers.
    pub fn setBoardHooks(self: *Bridge, hooks: ?BoardHooks) void {
        self.mu.lockUncancelable(self.io);
        self.board_hooks = hooks;
        self.mu.unlock(self.io);
    }

    /// Caller holds `self.mu`. Returns true if either `wid` or `worker_name` collides with any
    /// existing worker's immutable `id` (even exited) or any live worker's `name`.
    fn hasIdentityCollisionLocked(self: *Bridge, wid: []const u8, worker_name: []const u8) bool {
        for (self.workers.items) |w| {
            if (std.mem.eql(u8, w.id, wid) or std.mem.eql(u8, w.id, worker_name)) return true;
            w.tel.mu.lockUncancelable(self.io);
            const live = w.tel.state != .exited;
            w.tel.mu.unlock(self.io);
            if (live and (std.mem.eql(u8, w.name, worker_name) or std.mem.eql(u8, w.name, wid))) {
                return true;
            }
        }
        return false;
    }

    /// Resolves a worker by id OR human-friendly name: exact `w.id` always wins, then live `w.name`,
    /// then the most recently spawned exited worker matching `w.name`.
    fn findWorker(self: *Bridge, id_or_name: []const u8) ?*Worker {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        var live_name_match: ?*Worker = null;
        var exited_name_match: ?*Worker = null;
        for (self.workers.items) |w| {
            if (std.mem.eql(u8, w.id, id_or_name)) return w;
            if (!std.mem.eql(u8, w.name, id_or_name)) continue;
            w.tel.mu.lockUncancelable(self.io);
            const live = w.tel.state != .exited;
            w.tel.mu.unlock(self.io);
            if (live) {
                live_name_match = w;
            } else {
                exited_name_match = w;
            }
        }
        return live_name_match orelse exited_name_match;
    }

    /// Spawns a new `sushi` (built-in native 5-tool loop) or `omp` / `pi` `--mode rpc` worker
    /// and sends its initial prompt. Returns an owned JSON summary object.
    pub fn spawn(self: *Bridge, req: SpawnRequest, cancel_slot: ?*mcp_http.CancelSlot) ![]u8 {
        const a = self.allocator;
        if (req.prompt.len == 0) return error.EmptyPrompt;

        // Security: reject leading '-' in optional CLI flag values to prevent flag smuggling.
        if (req.tools) |tools| if (tools.len > 0 and tools[0] == '-') return error.InvalidToolArgument;
        if (req.thinking) |thinking| if (thinking.len > 0 and thinking[0] == '-') return error.InvalidThinkingArgument;

        // Security: per-call `agent` override only allows `"sushi"`, `"native"`, `"omp"`, or `"pi"`;
        // custom executable paths are restricted to the trusted CLI `--agent` flag (`self.default_agent`).
        const agent_spec: []const u8 = if (req.agent) |ag| blk: {
            if (ag.len == 0) break :blk self.default_agent;
            if (std.mem.eql(u8, ag, "sushi") or std.mem.eql(u8, ag, "native") or
                std.mem.eql(u8, ag, "omp") or std.mem.eql(u8, ag, "pi"))
            {
                break :blk ag;
            }
            return error.UnsupportedAgent;
        } else self.default_agent;

        const is_native = std.mem.eql(u8, agent_spec, "sushi") or std.mem.eql(u8, agent_spec, "native");

        // Optional human-friendly name: validate before allocating any resources.
        const req_name: ?[]const u8 = if (req.name) |n| (if (n.len > 0) n else null) else null;
        if (req_name) |n| if (!isValidWorkerName(n)) return error.InvalidWorkerName;

        // Allocate the worker id + resolved name (and snapshot the MCP URL & board hooks) atomically with the
        // `shutting_down` / `MAX_WORKERS` re-check so the child/worker can carry them.
        var wid_owned: ?[]u8 = null;
        errdefer if (wid_owned) |p| a.free(p);
        var worker_name_owned: ?[]u8 = null;
        errdefer if (worker_name_owned) |p| a.free(p);
        var mcp_url_snapshot: ?[]u8 = null;
        defer if (mcp_url_snapshot) |p| a.free(p);
        var board_hooks_snapshot: ?BoardHooks = null;

        self.mu.lockUncancelable(self.io);
        if (self.shutting_down.load(.acquire)) {
            self.mu.unlock(self.io);
            return error.ShuttingDown;
        }
        if (self.workers.items.len >= MAX_WORKERS) {
            self.mu.unlock(self.io);
            return error.TooManyWorkers;
        }
        // Reject an explicit name matching any existing worker's immutable `id` (even exited)
        // or any live worker's `name`.
        if (req_name) |n| {
            for (self.workers.items) |w| {
                if (std.mem.eql(u8, w.id, n)) {
                    self.mu.unlock(self.io);
                    return error.DuplicateWorkerName;
                }
                w.tel.mu.lockUncancelable(self.io);
                const live = w.tel.state != .exited;
                w.tel.mu.unlock(self.io);
                if (live and std.mem.eql(u8, w.name, n)) {
                    self.mu.unlock(self.io);
                    return error.DuplicateWorkerName;
                }
            }
        }
        // Advance `next_id` past any existing worker's `id` or `name` so auto-generated IDs
        // (and unnamed default names) never cross-collide with an earlier worker's name.
        var id_buf: [32]u8 = undefined;
        const wid_slice = while (true) {
            self.next_id += 1;
            const cand = std.fmt.bufPrint(&id_buf, "w{d}", .{self.next_id}) catch unreachable;
            var clash = false;
            for (self.workers.items) |w| {
                if (std.mem.eql(u8, w.id, cand) or std.mem.eql(u8, w.name, cand)) {
                    clash = true;
                    break;
                }
            }
            if (!clash) break cand;
        };
        wid_owned = a.dupe(u8, wid_slice) catch |err| {
            self.mu.unlock(self.io);
            return err;
        };
        worker_name_owned = blk: {
            const src = req_name orelse wid_owned.?;
            break :blk a.dupe(u8, src) catch |err| {
                self.mu.unlock(self.io);
                return err;
            };
        };
        mcp_url_snapshot = if (self.mcp_url) |u| a.dupe(u8, u) catch |err| {
            self.mu.unlock(self.io);
            return err;
        } else null;
        board_hooks_snapshot = self.board_hooks;
        self.mu.unlock(self.io);
        const wid = wid_owned.?;
        const worker_name = worker_name_owned.?;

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

        if (is_native) {
            var agent_exe_owned: ?[]u8 = try a.dupe(u8, "builtin:sushi");
            errdefer if (agent_exe_owned) |p| a.free(p);
            var ephemeral_dir_owned: ?[]u8 = try a.dupe(u8, "");
            errdefer if (ephemeral_dir_owned) |p| a.free(p);

            const worker = try a.create(Worker);
            worker.* = .{
                .allocator = a,
                .io = self.io,
                .id = wid,
                .name = worker_name,
                .agent_exe = agent_exe_owned.?,
                .flavor = .sushi,
                .cwd = confined_cwd,
                .model = chosen_model,
                .ephemeral_dir = ephemeral_dir_owned.?,
                .pid = 0,
                .reaped = true,
                .tel = .{
                    .allocator = a,
                    .io = self.io,
                    .last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds(),
                },
            };
            confined_cwd_owned = null;
            agent_exe_owned = null;
            chosen_model_owned = null;
            ephemeral_dir_owned = null;
            wid_owned = null;
            worker_name_owned = null;
            var worker_owned: ?*Worker = worker;
            errdefer if (worker_owned) |w| w.deinit();

            worker.tel.initLog(worker.id, worker.name) catch {};
            worker.native = try native_worker.NativeWorker.start(a, self.io, &worker.tel, .{
                .worker_id = worker.id,
                .worker_name = worker.name,
                .cwd = worker.cwd,
                .model = worker.model,
                .sushi_url = self.sushi_url,
                .api_key = self.api_key,
                .mcp_url = mcp_url_snapshot,
                .tools = req.tools,
                .thinking = req.thinking,
                .system_prompt = req.system_prompt,
                .append_system_prompt = req.append_system_prompt,
                .initial_prompt = req.prompt,
                .board_hooks = board_hooks_snapshot,
            });

            self.mu.lockUncancelable(self.io);
            if (self.shutting_down.load(.acquire)) {
                self.mu.unlock(self.io);
                return error.ShuttingDown;
            }
            if (self.workers.items.len >= MAX_WORKERS) {
                self.mu.unlock(self.io);
                return error.TooManyWorkers;
            }
            if (self.hasIdentityCollisionLocked(worker.id, worker.name)) {
                self.mu.unlock(self.io);
                return error.DuplicateWorkerName;
            }
            self.workers.append(a, worker) catch |err| {
                self.mu.unlock(self.io);
                return err;
            };
            self.mu.unlock(self.io);
            worker_owned = null;

            return std.fmt.allocPrint(
                a,
                "{{\"worker_id\":{f},\"name\":{f},\"pid\":0,\"agent\":{f},\"flavor\":\"sushi\",\"cwd\":{f},\"model\":{f},\"state\":\"running\",\"command_id\":\"prompt-1\"}}",
                .{
                    json_text.Str{ .s = worker.id },
                    json_text.Str{ .s = worker.name },
                    json_text.Str{ .s = worker.agent_exe },
                    json_text.Str{ .s = worker.cwd },
                    json_text.Str{ .s = worker.model },
                },
            );
        }

        var agent_exe_owned: ?[]u8 = resolveAgentExecutable(a, agent_spec) catch return error.AgentNotFound;
        errdefer if (agent_exe_owned) |p| a.free(p);
        const agent_exe = agent_exe_owned.?;
        const flavor = AgentFlavor.detect(agent_exe);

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
        const provider_model = try std.fmt.allocPrint(a, "sushi/{s}", .{chosen_model});
        defer a.free(provider_model);
        try appendWorkerBaseArgv(a, &argv, agent_exe, flavor, confined_cwd, ephemeral_dir, provider_model);
        if (req.tools) |tools| if (tools.len > 0) {
            try argv.appendSlice(a, &.{ "--tools", tools });
        };
        if (req.thinking) |thinking| if (thinking.len > 0) {
            try argv.appendSlice(a, &.{ "--thinking", thinking });
        };
        if (req.system_prompt) |sp| if (sp.len > 0) {
            try argv.appendSlice(a, &.{ "--system-prompt", sp });
        };
        const effective_append_sp = try resolveAppendSystemPrompt(a, mcp_url_snapshot, req.system_prompt, req.append_system_prompt);
        defer if (effective_append_sp) |s| a.free(s);
        if (effective_append_sp) |asp| if (asp.len > 0) {
            try argv.appendSlice(a, &.{ "--append-system-prompt", asp });
        };

        var env_map = try buildChildEnvironMap(a, ephemeral_dir, self.sushi_url, self.api_key, worker_name, mcp_url_snapshot);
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

        // Re-check `shutting_down`, `MAX_WORKERS`, and name uniqueness under `self.mu` right before registering.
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
        if (self.hasIdentityCollisionLocked(wid, worker_name)) {
            self.mu.unlock(self.io);
            cleanupRawChild(self.io, pid, stdin_f, stdout_f, stderr_f);
            return error.DuplicateWorkerName;
        }
        self.mu.unlock(self.io);

        const worker = a.create(Worker) catch |err| {
            cleanupRawChild(self.io, pid, stdin_f, stdout_f, stderr_f);
            return err;
        };
        worker.* = .{
            .allocator = a,
            .io = self.io,
            .id = wid,
            .name = worker_name,
            .agent_exe = agent_exe,
            .flavor = flavor,
            .cwd = confined_cwd,
            .model = chosen_model,
            .ephemeral_dir = ephemeral_dir,
            .pid = pid,
            .stdin_file = stdin_f,
            .stdout_file = stdout_f,
            .stderr_file = stderr_f,
            .tel = .{
                .allocator = a,
                .io = self.io,
                .last_event_ms = std.Io.Timestamp.now(self.io, .real).toMilliseconds(),
            },
        };
        // Transfer ownership of strings & child resources into `worker`.
        confined_cwd_owned = null;
        agent_exe_owned = null;
        chosen_model_owned = null;
        ephemeral_dir_owned = null;
        wid_owned = null;
        worker_name_owned = null;
        var worker_owned: ?*Worker = worker;
        errdefer if (worker_owned) |w| w.deinit();

        worker.tel.initLog(worker.id, worker.name) catch {};
        {
            const spawn_sum = std.fmt.allocPrint(a, "spawned {s} worker (model={s} cwd={s})", .{
                @tagName(worker.flavor),
                worker.model,
                worker.cwd,
            }) catch null;
            defer if (spawn_sum) |s| a.free(s);
            worker.tel.appendLog(.{
                .turn = 0,
                .category = .lifecycle,
                .kind = "spawn",
                .summary = spawn_sum orelse "spawned worker",
                .text = req.prompt,
            });
        }

        // Hand off stderr_f & stdout_f directly to reader threads and null fields immediately (zero double-close).
        const st = try std.Thread.spawn(.{}, Worker.stderrReaderMain, .{ worker, stderr_f });
        worker.stderr_file = null;
        worker.stderr_thread = st;

        const out_t = try std.Thread.spawn(.{}, Worker.stdoutReaderMain, .{ worker, stdout_f });
        worker.stdout_file = null;
        worker.stdout_thread = out_t;

        // Re-check `shutting_down`, `MAX_WORKERS`, and name uniqueness under `self.mu` right before registering.
        self.mu.lockUncancelable(self.io);
        if (self.shutting_down.load(.acquire)) {
            self.mu.unlock(self.io);
            return error.ShuttingDown;
        }
        if (self.workers.items.len >= MAX_WORKERS) {
            self.mu.unlock(self.io);
            return error.TooManyWorkers;
        }
        if (self.hasIdentityCollisionLocked(worker.id, worker.name)) {
            self.mu.unlock(self.io);
            return error.DuplicateWorkerName;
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
            "{{\"worker_id\":{f},\"name\":{f},\"pid\":{d},\"agent\":{f},\"flavor\":{f},\"cwd\":{f},\"model\":{f},\"state\":\"running\",\"command_id\":{f}}}",
            .{
                json_text.Str{ .s = worker.id },
                json_text.Str{ .s = worker.name },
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
        const cmd_id = if (w.native) |nw| try nw.steer(message) else blk: {
            const cid = try w.sendCommand("steer", message, null);
            w.tel.mu.lockUncancelable(self.io);
            const t = w.tel.turns;
            w.tel.mu.unlock(self.io);
            const sum = worker_log.makeCompactSummary(self.allocator, message, worker_log.MAX_SUMMARY_BYTES) catch null;
            defer if (sum) |s| self.allocator.free(s);
            w.tel.appendLog(.{
                .turn = t,
                .category = .board,
                .kind = "steer",
                .summary = sum orelse worker_log.truncateUtf8(message, worker_log.MAX_SUMMARY_BYTES),
                .text = message,
            });
            break :blk cid;
        };
        defer self.allocator.free(cmd_id);
        return std.fmt.allocPrint(
            self.allocator,
            "{{\"worker_id\":{f},\"name\":{f},\"command\":\"steer\",\"command_id\":{f},\"sent\":true}}",
            .{ json_text.Str{ .s = w.id }, json_text.Str{ .s = w.name }, json_text.Str{ .s = cmd_id } },
        );
    }

    /// Sends `prompt` with `"streamingBehavior":"followUp"`, which both `pi` v1.8.0 and `omp` v19.4.7
    /// start immediately when idle AND queue for after the current turn when streaming (no idle hang/TOCTOU).
    pub fn followUp(self: *Bridge, worker_id: []const u8, message: []const u8) ![]u8 {
        const w = self.findWorker(worker_id) orelse return error.WorkerNotFound;
        if (message.len == 0) return error.EmptyMessage;

        if (w.native) |nw| {
            const cmd_id = try nw.followUp(message);
            defer self.allocator.free(cmd_id);
            return std.fmt.allocPrint(
                self.allocator,
                "{{\"worker_id\":{f},\"name\":{f},\"command\":\"follow_up\",\"command_id\":{f},\"sent\":true}}",
                .{ json_text.Str{ .s = w.id }, json_text.Str{ .s = w.name }, json_text.Str{ .s = cmd_id } },
            );
        }

        // Hold `w.stdin_mu` across state transition + stdin write so a concurrent steer/wake
        // cannot write `steer` to an idle worker ahead of our `prompt`.
        w.stdin_mu.lockUncancelable(self.io);
        defer w.stdin_mu.unlock(self.io);

        w.tel.mu.lockUncancelable(self.io);
        const turn_snap = w.tel.turns;
        const prev_state = w.tel.state;
        const transitioned = (prev_state == .idle or prev_state == .@"error");
        if (transitioned) {
            w.tel.state = .running;
            w.tel.run_had_error = false;
        }
        w.tel.mu.unlock(self.io);

        const cmd_id = w.sendCommandLocked("prompt", message, "followUp") catch |err| {
            if (transitioned) {
                w.tel.mu.lockUncancelable(self.io);
                if (w.tel.state == .running) w.tel.state = prev_state;
                w.tel.mu.unlock(self.io);
                w.tel.cv.broadcast(self.io);
            }
            return err;
        };
        defer self.allocator.free(cmd_id);
        {
            const sum = worker_log.makeCompactSummary(self.allocator, message, worker_log.MAX_SUMMARY_BYTES) catch null;
            defer if (sum) |s| self.allocator.free(s);
            w.tel.appendLog(.{
                .turn = turn_snap,
                .category = .board,
                .kind = "follow_up",
                .summary = sum orelse worker_log.truncateUtf8(message, worker_log.MAX_SUMMARY_BYTES),
                .text = message,
            });
        }
        return std.fmt.allocPrint(
            self.allocator,
            "{{\"worker_id\":{f},\"name\":{f},\"command\":\"follow_up\",\"command_id\":{f},\"sent\":true}}",
            .{ json_text.Str{ .s = w.id }, json_text.Str{ .s = w.name }, json_text.Str{ .s = cmd_id } },
        );
    }

    pub const DeliverySummary = struct {
        steered: usize = 0,
        woken: usize = 0,
        queued: usize = 0,
        failed: usize = 0,
    };

    /// Auto-steers running workers and wakes idle/errored ones with a centralized board `@mention`
    /// using `.auto` delivery mode (back-compat wrapper over `deliverBoardNotificationWithMode`).
    pub fn deliverBoardNotification(
        self: *Bridge,
        sender: []const u8,
        seq: u64,
        text: []const u8,
        targets: []const []const u8,
        mention_all: bool,
    ) DeliverySummary {
        return self.deliverBoardNotificationWithMode(sender, seq, text, targets, mention_all, .auto);
    }

    /// Delivers a centralized board `@mention` to matching live workers according to `mode`:
    /// - `.auto` / `.steer`: steer running workers, wake idle/errored workers.
    /// - `.follow_up`: queue `"prompt"` with `"streamingBehavior":"followUp"` on running workers
    ///   (never mid-turn interrupt) and wake idle/errored workers.
    /// - `.none`: skip all worker delivery (`steered: 0, woken: 0, queued: 0, failed: 0`).
    ///
    /// Lock ordering: `Bridge.mu` is held only while snapshotting matching live `*Worker` pointers
    /// (and `w.state_mu` is only ever taken under `Bridge.mu`, matching `status(null)`); every worker
    /// stdin write happens after `Bridge.mu` is released. Snapshotted pointers stay valid because
    /// `Bridge.workers` only frees `Worker` objects in `deinit()` after `waitAllWorkers()`.
    pub fn deliverBoardNotificationWithMode(
        self: *Bridge,
        sender: []const u8,
        seq: u64,
        text: []const u8,
        targets: []const []const u8,
        mention_all: bool,
        mode: DeliveryMode,
    ) DeliverySummary {
        var summary: DeliverySummary = .{};
        if (mode == .none) return summary;
        var matched: [MAX_WORKERS]*Worker = undefined;
        var matched_len: usize = 0;

        self.mu.lockUncancelable(self.io);
        if (self.shutting_down.load(.acquire)) {
            self.mu.unlock(self.io);
            return summary;
        }
        for (self.workers.items) |w| {
            if (matched_len >= MAX_WORKERS) break;
            w.tel.mu.lockUncancelable(self.io);
            const exited = w.tel.state == .exited;
            w.tel.mu.unlock(self.io);
            if (exited) continue;
            // Never echo a board notification back to its author.
            if (std.mem.eql(u8, w.name, sender) or std.mem.eql(u8, w.id, sender)) continue;
            var hit = mention_all;
            if (!hit) {
                for (targets) |t| {
                    if (std.mem.eql(u8, t, w.name) or std.mem.eql(u8, t, w.id)) {
                        hit = true;
                        break;
                    }
                }
            }
            if (!hit) continue;
            matched[matched_len] = w;
            matched_len += 1;
        }
        self.mu.unlock(self.io);

        if (matched_len == 0) return summary;

        const msg = std.fmt.allocPrint(self.allocator, "[Board #{d} from @{s}]\n{s}", .{ seq, sender, text }) catch {
            summary.failed = matched_len;
            return summary;
        };
        defer self.allocator.free(msg);

        for (matched[0..matched_len]) |w| {
            if (w.native) |nw| {
                if (nw.deliverBoardMessage(msg, mode)) |outcome| {
                    switch (outcome) {
                        .steered => summary.steered += 1,
                        .woken => summary.woken += 1,
                        .queued => summary.queued += 1,
                        .exited => {},
                    }
                } else |_| {
                    summary.failed += 1;
                }
                continue;
            }
            // Serialize state check/transition + stdin write per worker under `w.stdin_mu`
            // (lock order: `w.stdin_mu` -> `w.tel.mu`; `w.tel.mu` never takes `w.stdin_mu`).
            w.stdin_mu.lockUncancelable(self.io);
            defer w.stdin_mu.unlock(self.io);

            w.tel.mu.lockUncancelable(self.io);
            const turn_snap = w.tel.turns;
            const st = w.tel.state;
            switch (st) {
                .exited => {
                    w.tel.mu.unlock(self.io);
                    continue;
                },
                .running => {
                    w.tel.mu.unlock(self.io);
                    if (mode == .follow_up) {
                        if (w.sendCommandLocked("prompt", msg, "followUp")) |cid| {
                            self.allocator.free(cid);
                            summary.queued += 1;
                            const sum = worker_log.makeCompactSummary(self.allocator, msg, worker_log.MAX_SUMMARY_BYTES) catch null;
                            defer if (sum) |s| self.allocator.free(s);
                            w.tel.appendLog(.{
                                .turn = turn_snap,
                                .category = .board,
                                .kind = "follow_up",
                                .summary = sum orelse worker_log.truncateUtf8(msg, worker_log.MAX_SUMMARY_BYTES),
                                .text = msg,
                            });
                        } else |_| summary.failed += 1;
                    } else {
                        if (w.sendCommandLocked("steer", msg, null)) |cid| {
                            self.allocator.free(cid);
                            summary.steered += 1;
                            const sum = worker_log.makeCompactSummary(self.allocator, msg, worker_log.MAX_SUMMARY_BYTES) catch null;
                            defer if (sum) |s| self.allocator.free(s);
                            w.tel.appendLog(.{
                                .turn = turn_snap,
                                .category = .board,
                                .kind = "steer",
                                .summary = sum orelse worker_log.truncateUtf8(msg, worker_log.MAX_SUMMARY_BYTES),
                                .text = msg,
                            });
                        } else |_| summary.failed += 1;
                    }
                },
                .idle, .@"error" => {
                    w.tel.state = .running;
                    w.tel.run_had_error = false;
                    w.tel.mu.unlock(self.io);
                    if (w.sendCommandLocked("prompt", msg, "followUp")) |cid| {
                        self.allocator.free(cid);
                        summary.woken += 1;
                        const sum = worker_log.makeCompactSummary(self.allocator, msg, worker_log.MAX_SUMMARY_BYTES) catch null;
                        defer if (sum) |s| self.allocator.free(s);
                        w.tel.appendLog(.{
                            .turn = turn_snap,
                            .category = .board,
                            .kind = "follow_up",
                            .summary = sum orelse worker_log.truncateUtf8(msg, worker_log.MAX_SUMMARY_BYTES),
                            .text = msg,
                        });
                    } else |_| {
                        w.tel.mu.lockUncancelable(self.io);
                        if (w.tel.state == .running) w.tel.state = st;
                        w.tel.mu.unlock(self.io);
                        w.tel.cv.broadcast(self.io);
                        summary.failed += 1;
                    }
                },
            }
        }
        return summary;
    }

    pub fn abort(self: *Bridge, worker_id: []const u8, terminate: bool) ![]u8 {
        const w = self.findWorker(worker_id) orelse return error.WorkerNotFound;
        if (terminate) {
            w.terminateAndJoin();
            w.tel.mu.lockUncancelable(self.io);
            const ec = w.tel.exit_code;
            w.tel.mu.unlock(self.io);
            if (ec) |code| {
                return std.fmt.allocPrint(
                    self.allocator,
                    "{{\"worker_id\":{f},\"name\":{f},\"command\":\"abort\",\"terminated\":true,\"state\":\"exited\",\"exit_code\":{d}}}",
                    .{ json_text.Str{ .s = w.id }, json_text.Str{ .s = w.name }, code },
                );
            }
            return std.fmt.allocPrint(
                self.allocator,
                "{{\"worker_id\":{f},\"name\":{f},\"command\":\"abort\",\"terminated\":true,\"state\":\"exited\"}}",
                .{ json_text.Str{ .s = w.id }, json_text.Str{ .s = w.name } },
            );
        }
        const cmd_id = if (w.native) |nw| try nw.softAbort() else try w.sendCommand("abort", null, null);
        defer self.allocator.free(cmd_id);
        return std.fmt.allocPrint(
            self.allocator,
            "{{\"worker_id\":{f},\"name\":{f},\"command\":\"abort\",\"command_id\":{f},\"terminated\":false,\"sent\":true}}",
            .{ json_text.Str{ .s = w.id }, json_text.Str{ .s = w.name }, json_text.Str{ .s = cmd_id } },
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
                w.tel.mu.lockUncancelable(self.io);
                defer w.tel.mu.unlock(self.io);
                try out.print(a, "{{\"worker_id\":{f},\"name\":{f},\"flavor\":{f},\"pid\":{d},\"state\":{f},\"turns\":{d},\"tool_calls\":{d},\"thinking_chars\":{d},\"streaming_chars\":{d},\"last_event_ms\":{d}", .{
                    json_text.Str{ .s = w.id },
                    json_text.Str{ .s = w.name },
                    json_text.Str{ .s = @tagName(w.flavor) },
                    w.pid,
                    json_text.Str{ .s = w.tel.state.name() },
                    w.tel.turns,
                    w.tel.tool_calls,
                    w.tel.thinking_chars,
                    w.tel.stream_text_buf.items.len,
                    w.tel.last_event_ms,
                });
                if (w.tel.prompt_tokens > 0 or w.tel.completion_tokens > 0) {
                    try out.print(a, ",\"prompt_tokens\":{d},\"completion_tokens\":{d},\"cached_tokens\":{d}", .{
                        w.tel.prompt_tokens,
                        w.tel.completion_tokens,
                        w.tel.cached_tokens,
                    });
                }
                const think_prev = w.tel.thinkingPreviewLocked();
                if (think_prev.len > 0) {
                    try out.print(a, ",\"thinking_preview\":{f}", .{json_text.Str{ .s = think_prev }});
                }
                if (w.tel.logPath()) |lp| {
                    try out.print(a, ",\"log_path\":{f}", .{json_text.Str{ .s = lp }});
                }
                if (w.tel.state == .exited) {
                    if (w.tel.exit_code) |ec| {
                        try out.print(a, ",\"exit_code\":{d}", .{ec});
                        if (ec != 0) {
                            if (firstNonEmptyLinePreview(w.tel.stderr_tail.items)) |prev| {
                                try out.print(a, ",\"stderr_preview\":{f}", .{json_text.Str{ .s = prev }});
                            }
                        }
                    }
                }
                try out.append(a, '}');
            }
            try out.appendSlice(a, "]}");
            return out.toOwnedSlice(a);
        }

        const w = self.findWorker(worker_id_opt.?) orelse return error.WorkerNotFound;
        const wait_ms = @min(wait_ms_raw, MAX_WAIT_MS);
        if (wait_ms > 0) {
            const deadline_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds() +
                @as(i96, @intCast(wait_ms)) * std.time.ns_per_ms;

            // Bind `cancel_slot` to `w.tel.cv` so cancellation wakes immediately without polling.
            const wake_bound = if (cancel_slot) |cs| cs.bindWake(self.io, &w.tel.mu, &w.tel.cv) else true;
            defer if (cancel_slot) |cs| cs.clearWake(self.io);

            if (wake_bound) {
                w.tel.mu.lockUncancelable(self.io);
                while (w.tel.state == .running) {
                    if (cancel_slot) |cs| if (cs.isCancelled(self.io)) break;
                    if (self.shutting_down.load(.acquire)) break;
                    const now_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds();
                    if (now_ns >= deadline_ns) break;
                    const rem_ns = deadline_ns - now_ns;
                    const rem_ms: i64 = @intCast(@max(@as(i96, 1), @divTrunc(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms)));
                    w.tel.cv.waitTimeout(self.io, &w.tel.mu, .{
                        .duration = .{ .raw = .fromMilliseconds(rem_ms), .clock = .awake },
                    }) catch {};
                }
                w.tel.mu.unlock(self.io);
            }
        }

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);

        w.tel.mu.lockUncancelable(self.io);
        defer w.tel.mu.unlock(self.io);

        try out.print(
            a,
            "{{\"worker_id\":{f},\"name\":{f},\"agent\":{f},\"flavor\":{f},\"cwd\":{f},\"model\":{f},\"pid\":{d},\"state\":{f},\"turns\":{d},\"tool_calls\":{d},\"thinking_chars\":{d},\"streaming_chars\":{d},\"last_event_ms\":{d},\"aborted\":{s}",
            .{
                json_text.Str{ .s = w.id },
                json_text.Str{ .s = w.name },
                json_text.Str{ .s = w.agent_exe },
                json_text.Str{ .s = @tagName(w.flavor) },
                json_text.Str{ .s = w.cwd },
                json_text.Str{ .s = w.model },
                w.pid,
                json_text.Str{ .s = w.tel.state.name() },
                w.tel.turns,
                w.tel.tool_calls,
                w.tel.thinking_chars,
                w.tel.stream_text_buf.items.len,
                w.tel.last_event_ms,
                if (w.tel.aborted) "true" else "false",
            },
        );
        if (w.tel.prompt_tokens > 0 or w.tel.completion_tokens > 0) {
            try out.print(a, ",\"prompt_tokens\":{d},\"completion_tokens\":{d},\"cached_tokens\":{d}", .{
                w.tel.prompt_tokens,
                w.tel.completion_tokens,
                w.tel.cached_tokens,
            });
        }
        const think_prev = w.tel.thinkingPreviewLocked();
        if (think_prev.len > 0) {
            try out.print(a, ",\"thinking_preview\":{f}", .{json_text.Str{ .s = think_prev }});
        }
        if (w.tel.logPath()) |lp| {
            try out.print(a, ",\"log_path\":{f}", .{json_text.Str{ .s = lp }});
        }
        if (w.tel.exit_code) |ec| {
            try out.print(a, ",\"exit_code\":{d}", .{ec});
            if (w.tel.state == .exited and ec != 0) {
                if (firstNonEmptyLinePreview(w.tel.stderr_tail.items)) |prev| {
                    try out.print(a, ",\"stderr_preview\":{f}", .{json_text.Str{ .s = prev }});
                }
            }
        }
        if (w.tel.active_tool) |at| {
            try out.print(a, ",\"active_tool\":{f}", .{json_text.Str{ .s = at }});
        }
        if (w.tel.last_error) |le| {
            try out.print(a, ",\"last_error\":{f}", .{json_text.Str{ .s = le }});
        }
        const assistant_text = if (w.tel.latest_assistant_text.items.len > 0)
            w.tel.latest_assistant_text.items
        else
            w.tel.stream_text_buf.items;
        try out.print(a, ",\"latest_assistant_text\":{f}", .{json_text.Str{ .s = assistant_text }});

        try out.appendSlice(a, ",\"recent_events\":[");
        const start_idx = if (w.tel.recent_events.items.len > max_events)
            w.tel.recent_events.items.len - max_events
        else
            0;
        for (w.tel.recent_events.items[start_idx..], 0..) |ev, i| {
            if (i > 0) try out.append(a, ',');
            try out.appendSlice(a, ev);
        }
        try out.append(a, ']');

        if (w.tel.stderr_tail.items.len > 0) {
            try out.print(a, ",\"stderr_tail\":{f}", .{json_text.Str{ .s = w.tel.stderr_tail.items }});
        }
        try out.append(a, '}');
        return out.toOwnedSlice(a);
    }

    /// Queries a worker's categorized action + thinking log (and live turn streaming snapshot)
    /// by worker `id` OR `name`.
    pub fn workerLog(
        self: *Bridge,
        allocator: std.mem.Allocator,
        worker_id_or_name: []const u8,
        category_opt: ?[]const u8,
        since: u64,
        limit_opt: ?usize,
    ) ![]u8 {
        const category = try worker_log.parseCategoryFilter(category_opt);
        const w = self.findWorker(worker_id_or_name) orelse return error.WorkerNotFound;
        const limit = limit_opt orelse worker_log.DEFAULT_QUERY_LIMIT;

        // Snapshot live stream & session telemetry under `w.tel.mu`, then release BEFORE locking `WorkerLog.mu`.
        var state_name: []const u8 = "running";
        var turns: u64 = 0;
        var tool_calls: u64 = 0;
        var prompt_tokens: u64 = 0;
        var completion_tokens: u64 = 0;
        var cached_tokens: u64 = 0;
        var thinking_chars: usize = 0;
        var streaming_chars: usize = 0;
        var live_thinking: []u8 = &.{};
        defer if (live_thinking.len > 0) allocator.free(live_thinking);
        var live_assistant: []u8 = &.{};
        defer if (live_assistant.len > 0) allocator.free(live_assistant);
        var active_tool_copy: ?[]u8 = null;
        defer if (active_tool_copy) |s| allocator.free(s);
        var active_tool_args_copy: ?[]u8 = null;
        defer if (active_tool_args_copy) |s| allocator.free(s);

        w.tel.mu.lockUncancelable(self.io);
        state_name = w.tel.state.name();
        turns = w.tel.turns;
        tool_calls = w.tel.tool_calls;
        prompt_tokens = w.tel.prompt_tokens;
        completion_tokens = w.tel.completion_tokens;
        cached_tokens = w.tel.cached_tokens;
        thinking_chars = w.tel.thinking_chars;
        streaming_chars = w.tel.stream_text_buf.items.len;
        const lt_slice = w.tel.liveThinkingTextLocked();
        if (lt_slice.len > 0) {
            live_thinking = allocator.dupe(u8, lt_slice) catch &.{};
        }
        const la_slice = w.tel.liveAssistantTextLocked();
        if (la_slice.len > 0) {
            live_assistant = allocator.dupe(u8, la_slice) catch &.{};
        }
        if (w.tel.active_tool) |at| {
            active_tool_copy = allocator.dupe(u8, at) catch null;
        }
        if (w.tel.active_tool_args) |ata| {
            active_tool_args_copy = allocator.dupe(u8, ata) catch null;
        }
        w.tel.mu.unlock(self.io);

        const snap: worker_log.LiveSnapshot = .{
            .state = state_name,
            .turns = turns,
            .tool_calls = tool_calls,
            .prompt_tokens = prompt_tokens,
            .completion_tokens = completion_tokens,
            .cached_tokens = cached_tokens,
            .thinking_text = live_thinking,
            .thinking_chars = thinking_chars,
            .assistant_text = live_assistant,
            .streaming_chars = streaming_chars,
            .active_tool = active_tool_copy,
            .active_tool_args = active_tool_args_copy,
        };

        if (w.tel.log) |wl| {
            return wl.queryJsonWithLive(allocator, w.id, w.name, category, since, limit, snap);
        }
        var empty_log = worker_log.WorkerLog{ .allocator = allocator, .io = self.io };
        defer empty_log.deinit();
        return empty_log.queryJsonWithLive(allocator, w.id, w.name, category, since, limit, snap);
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

const board_cli_system_hint = "Shared message board CLI tools are preinstalled on PATH: `board-post` (supports `--no-notify`, `--delivery auto|steer|follow_up|none`, `--agent`; for messages containing markdown, backticks, `$`, or quotes, pass via single-quoted stdin heredoc `board-post << 'EOF' ... EOF` so bash does not expand backticks), `board-read [--since N] [--limit N]`, and `board-wait [--since N] [--mention NAME] [--timeout-ms N]`.";

fn resolveAppendSystemPrompt(
    allocator: std.mem.Allocator,
    mcp_url_opt: ?[]const u8,
    system_prompt_opt: ?[]const u8,
    append_system_prompt_opt: ?[]const u8,
) !?[]u8 {
    const has_mcp = mcp_url_opt != null and mcp_url_opt.?.len > 0;
    const has_sys = system_prompt_opt != null and system_prompt_opt.?.len > 0;
    const caller_asp: ?[]const u8 = if (append_system_prompt_opt) |s| (if (s.len > 0) s else null) else null;

    if (has_mcp and !has_sys) {
        if (caller_asp) |asp| {
            return try std.fmt.allocPrint(allocator, "{s}\n\n{s}", .{ asp, board_cli_system_hint });
        }
        return try allocator.dupe(u8, board_cli_system_hint);
    }
    if (caller_asp) |asp| {
        return try allocator.dupe(u8, asp);
    }
    return null;
}

fn appendWorkerBaseArgv(
    allocator: std.mem.Allocator,
    argv: *std.ArrayList([]const u8),
    agent_exe: []const u8,
    flavor: AgentFlavor,
    confined_cwd: []const u8,
    ephemeral_dir: []const u8,
    provider_model: []const u8,
) !void {
    try argv.appendSlice(allocator, &.{ agent_exe, "--mode", "rpc", "--no-session" });
    switch (flavor) {
        .sushi => unreachable,
        .omp => {
            try argv.appendSlice(allocator, &.{
                "--no-lsp",
                "--no-pty",
                "--offline",
                "--no-extensions",
                "--no-skills",
                "--auto-approve",
                "--cwd",
                confined_cwd,
                "--model",
                provider_model,
            });
        },
        .pi => {
            try argv.appendSlice(allocator, &.{ "--offline", "--no-extensions", "--no-skills", "--agent-dir", ephemeral_dir, "--model", provider_model });
        },
        .generic => {
            try argv.appendSlice(allocator, &.{ "--model", provider_model });
        },
    }
}

fn buildChildEnvironMap(
    allocator: std.mem.Allocator,
    ephemeral_dir: []const u8,
    sushi_url: []const u8,
    api_key_opt: ?[]const u8,
    agent_name: []const u8,
    mcp_url_opt: ?[]const u8,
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
    try env_map.put("PI_OFFLINE", "1");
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
    // Let the child identify itself to the board and reach the MCP endpoint for `@mention` delivery.
    try env_map.put("SUSHI_AGENT_NAME", agent_name);
    if (mcp_url_opt) |u| {
        if (u.len > 0) {
            try env_map.put("SUSHI_MCP_URL", u);
        } else {
            _ = env_map.swapRemove("SUSHI_MCP_URL");
        }
    } else {
        _ = env_map.swapRemove("SUSHI_MCP_URL");
    }
    // Prepend `<ephemeral_dir>/bin` to `PATH` so workers can run `board-post`, `board-read`, `board-wait` directly.
    const bin_dir = try std.fs.path.join(allocator, &.{ ephemeral_dir, "bin" });
    defer allocator.free(bin_dir);
    const new_path = if (env_map.get("PATH")) |existing| (if (existing.len > 0)
        try std.fmt.allocPrint(allocator, "{s}:{s}", .{ bin_dir, existing })
    else
        try allocator.dupe(u8, bin_dir)) else try allocator.dupe(u8, bin_dir);
    defer allocator.free(new_path);
    try env_map.put("PATH", new_path);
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

const board_post_script =
    \\#!/usr/bin/env python3
    \\import argparse
    \\import json
    \\import os
    \\import sys
    \\import urllib.error
    \\import urllib.request
    \\
    \\
    \\def resolve_board_url(endpoint):
    \\    mcp_url = os.environ.get("SUSHI_MCP_URL", "").strip()
    \\    if mcp_url:
    \\        base = mcp_url.rstrip("/")
    \\        if base.endswith("/mcp"):
    \\            base = base[:-4].rstrip("/")
    \\        return f"{base}/board/{endpoint}"
    \\    sushi_url = os.environ.get("SUSHI_URL", "").strip()
    \\    if sushi_url:
    \\        base = sushi_url.rstrip("/")
    \\        return f"{base}/api/board/{endpoint}"
    \\    sys.stderr.write("board-post: neither SUSHI_MCP_URL nor SUSHI_URL is set\n")
    \\    sys.exit(1)
    \\
    \\
    \\def main():
    \\    p = argparse.ArgumentParser(prog="board-post", description="Post a message to the Sushi message board.")
    \\    p.add_argument("--agent", default=os.environ.get("SUSHI_AGENT_NAME", ""), help="Sender agent name (default: $SUSHI_AGENT_NAME)")
    \\    p.add_argument("--delivery", choices=["auto", "steer", "follow_up", "none"], default=None, help="Notification delivery mode")
    \\    p.add_argument("--no-notify", action="store_true", help="Record on board without steering or waking mentioned workers")
    \\    p.add_argument("text", nargs="*", help="Message text (reads stdin if omitted)")
    \\    args = p.parse_args()
    \\
    \\    agent = (args.agent or "").strip()
    \\    if not agent:
    \\        sys.stderr.write("board-post: --agent or SUSHI_AGENT_NAME is required\n")
    \\        sys.exit(1)
    \\
    \\    if args.text:
    \\        text = " ".join(args.text)
    \\    elif not sys.stdin.isatty():
    \\        text = sys.stdin.read()
    \\        if text.endswith("\r\n"):
    \\            text = text[:-2]
    \\        elif text.endswith("\n"):
    \\            text = text[:-1]
    \\    else:
    \\        text = ""
    \\
    \\    if not text:
    \\        sys.stderr.write("board-post: message text is required (pass as args or stdin)\n")
    \\        sys.exit(1)
    \\
    \\    payload = {"agent": agent, "text": text}
    \\    if args.no_notify:
    \\        payload["notify"] = False
    \\    elif args.delivery is not None:
    \\        payload["delivery"] = args.delivery
    \\
    \\    data = json.dumps(payload).encode("utf-8")
    \\    headers = {"Content-Type": "application/json"}
    \\    api_key = os.environ.get("SUSHI_API_KEY", "").strip()
    \\    if api_key:
    \\        headers["Authorization"] = f"Bearer {api_key}"
    \\
    \\    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    \\    req = urllib.request.Request(resolve_board_url("post"), data=data, headers=headers, method="POST")
    \\    try:
    \\        with opener.open(req, timeout=30) as resp:
    \\            body = resp.read().decode("utf-8", errors="replace")
    \\            sys.stdout.write(body + ("" if body.endswith("\n") else "\n"))
    \\    except urllib.error.HTTPError as e:
    \\        err_body = e.read().decode("utf-8", errors="replace")
    \\        sys.stderr.write(f"board-post: HTTP {e.code}: {err_body}\n")
    \\        sys.exit(1)
    \\    except Exception as e:
    \\        sys.stderr.write(f"board-post: {e}\n")
    \\        sys.exit(1)
    \\
    \\
    \\if __name__ == "__main__":
    \\    main()
    \\
;

const board_read_script =
    \\#!/usr/bin/env python3
    \\import argparse
    \\import os
    \\import sys
    \\import urllib.error
    \\import urllib.parse
    \\import urllib.request
    \\
    \\
    \\def resolve_board_url(endpoint):
    \\    mcp_url = os.environ.get("SUSHI_MCP_URL", "").strip()
    \\    if mcp_url:
    \\        base = mcp_url.rstrip("/")
    \\        if base.endswith("/mcp"):
    \\            base = base[:-4].rstrip("/")
    \\        return f"{base}/board/{endpoint}"
    \\    sushi_url = os.environ.get("SUSHI_URL", "").strip()
    \\    if sushi_url:
    \\        base = sushi_url.rstrip("/")
    \\        return f"{base}/api/board/{endpoint}"
    \\    sys.stderr.write("board-read: neither SUSHI_MCP_URL nor SUSHI_URL is set\n")
    \\    sys.exit(1)
    \\
    \\
    \\def main():
    \\    p = argparse.ArgumentParser(prog="board-read", description="Read messages from the Sushi message board.")
    \\    p.add_argument("--since", type=int, default=0, help="Return messages with seq > since")
    \\    p.add_argument("--limit", type=int, default=20, help="Maximum messages to return")
    \\    args = p.parse_args()
    \\
    \\    qs = urllib.parse.urlencode({"since": args.since, "limit": args.limit})
    \\    url = f"{resolve_board_url('messages')}?{qs}"
    \\    headers = {}
    \\    api_key = os.environ.get("SUSHI_API_KEY", "").strip()
    \\    if api_key:
    \\        headers["Authorization"] = f"Bearer {api_key}"
    \\
    \\    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    \\    req = urllib.request.Request(url, headers=headers, method="GET")
    \\    try:
    \\        with opener.open(req, timeout=30) as resp:
    \\            body = resp.read().decode("utf-8", errors="replace")
    \\            sys.stdout.write(body + ("" if body.endswith("\n") else "\n"))
    \\    except urllib.error.HTTPError as e:
    \\        err_body = e.read().decode("utf-8", errors="replace")
    \\        sys.stderr.write(f"board-read: HTTP {e.code}: {err_body}\n")
    \\        sys.exit(1)
    \\    except Exception as e:
    \\        sys.stderr.write(f"board-read: {e}\n")
    \\        sys.exit(1)
    \\
    \\
    \\if __name__ == "__main__":
    \\    main()
    \\
;

const board_wait_script =
    \\#!/usr/bin/env python3
    \\import argparse
    \\import os
    \\import sys
    \\import urllib.error
    \\import urllib.parse
    \\import urllib.request
    \\
    \\
    \\def resolve_board_url(endpoint):
    \\    mcp_url = os.environ.get("SUSHI_MCP_URL", "").strip()
    \\    if mcp_url:
    \\        base = mcp_url.rstrip("/")
    \\        if base.endswith("/mcp"):
    \\            base = base[:-4].rstrip("/")
    \\        return f"{base}/board/{endpoint}"
    \\    sushi_url = os.environ.get("SUSHI_URL", "").strip()
    \\    if sushi_url:
    \\        base = sushi_url.rstrip("/")
    \\        return f"{base}/api/board/{endpoint}"
    \\    sys.stderr.write("board-wait: neither SUSHI_MCP_URL nor SUSHI_URL is set\n")
    \\    sys.exit(1)
    \\
    \\
    \\def main():
    \\    p = argparse.ArgumentParser(prog="board-wait", description="Long-poll the Sushi message board.")
    \\    p.add_argument("--since", type=int, default=0, help="Wait for messages with seq > since")
    \\    p.add_argument("--mention", default=None, help="Optional target agent name (wakes on @<mention> or @all)")
    \\    p.add_argument("--limit", type=int, default=None, help="Maximum messages to return")
    \\    p.add_argument("--timeout-ms", type=int, default=30000, dest="timeout_ms", help="Maximum wait duration in ms")
    \\    args = p.parse_args()
    \\
    \\    params = {"since": args.since, "timeout_ms": args.timeout_ms}
    \\    if args.mention:
    \\        params["mention"] = args.mention
    \\    if args.limit is not None:
    \\        params["limit"] = args.limit
    \\
    \\    qs = urllib.parse.urlencode(params)
    \\    url = f"{resolve_board_url('wait')}?{qs}"
    \\    headers = {}
    \\    api_key = os.environ.get("SUSHI_API_KEY", "").strip()
    \\    if api_key:
    \\        headers["Authorization"] = f"Bearer {api_key}"
    \\
    \\    sock_timeout = max(35.0, (max(0, args.timeout_ms) / 1000.0) + 10.0)
    \\    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    \\    req = urllib.request.Request(url, headers=headers, method="GET")
    \\    try:
    \\        with opener.open(req, timeout=sock_timeout) as resp:
    \\            body = resp.read().decode("utf-8", errors="replace")
    \\            sys.stdout.write(body + ("" if body.endswith("\n") else "\n"))
    \\    except urllib.error.HTTPError as e:
    \\        err_body = e.read().decode("utf-8", errors="replace")
    \\        sys.stderr.write(f"board-wait: HTTP {e.code}: {err_body}\n")
    \\        sys.exit(1)
    \\    except Exception as e:
    \\        sys.stderr.write(f"board-wait: {e}\n")
    \\        sys.exit(1)
    \\
    \\
    \\if __name__ == "__main__":
    \\    main()
    \\
;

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

fn writeExecutableFile(allocator: std.mem.Allocator, io: std.Io, abs_path: []const u8, content: []const u8) !void {
    const path_z = try allocator.dupeSentinel(u8, abs_path, 0);
    defer allocator.free(path_z);
    const flags: posix.O = .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true };
    const fd = std.c.open(path_z.ptr, flags, @as(c_uint, 0o755));
    if (fd < 0) return error.FileCreateFailed;
    defer _ = std.c.close(fd);
    _ = io;
    try writeAllFd(fd, content);
    if (std.c.chmod(path_z.ptr, 0o755) != 0) return error.FileCreateFailed;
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

    // Create `<ephemeral_dir>/bin/{board-post,board-read,board-wait}` (0o755) for native worker CLI board access.
    const bin_dir = try std.fs.path.join(allocator, &.{ dir_path, "bin" });
    defer allocator.free(bin_dir);
    const bin_dir_z = try allocator.dupeSentinel(u8, bin_dir, 0);
    defer allocator.free(bin_dir_z);
    if (std.c.mkdir(bin_dir_z.ptr, 0o755) != 0) return error.DirCreateFailed;

    const post_path = try std.fs.path.join(allocator, &.{ bin_dir, "board-post" });
    defer allocator.free(post_path);
    try writeExecutableFile(allocator, io, post_path, board_post_script);

    const read_path = try std.fs.path.join(allocator, &.{ bin_dir, "board-read" });
    defer allocator.free(read_path);
    try writeExecutableFile(allocator, io, read_path, board_read_script);

    const wait_path = try std.fs.path.join(allocator, &.{ bin_dir, "board-wait" });
    defer allocator.free(wait_path);
    try writeExecutableFile(allocator, io, wait_path, board_wait_script);

    return dir_path;
}

fn cleanupEphemeralDir(io: std.Io, dir_path: []const u8) void {
    // Explicitly remove `<ephemeral_dir>/bin/*` and `<ephemeral_dir>/bin` before removing `<ephemeral_dir>`.
    if (std.Io.Dir.openDirAbsolute(io, dir_path, .{})) |dir_val| {
        var dir = dir_val;
        defer dir.close(io);
        if (dir.openDir(io, "bin", .{})) |bin_val| {
            var bin_dir = bin_val;
            defer bin_dir.close(io);
            bin_dir.deleteFile(io, "board-post") catch {};
            bin_dir.deleteFile(io, "board-read") catch {};
            bin_dir.deleteFile(io, "board-wait") catch {};
        } else |_| {}
        dir.deleteDir(io, "bin") catch {};
    } else |_| {}
    var parent = std.Io.Dir.openDirAbsolute(io, std.fs.path.dirname(dir_path) orelse return, .{}) catch return;
    defer parent.close(io);
    const base = std.fs.path.basename(dir_path);
    parent.deleteTree(io, base) catch {};
}

// ── Host Unit Tests ─────────────────────────────────────────────────────

/// Deterministic fake `omp`/`pi` `--mode rpc` executable used by the host tests.
const mock_rpc_agent_script =
    \\#!/usr/bin/env python3
    \\import json, os, sys
    \\assert "--mode" in sys.argv and "rpc" in sys.argv, f"bad argv: {sys.argv}"
    \\cfg_dir = os.environ.get("PI_CODING_AGENT_DIR", "")
    \\assert cfg_dir == os.environ.get("OMP_CODING_AGENT_DIR", ""), "missing OMP_CODING_AGENT_DIR"
    \\assert "OMP_PROFILE" not in os.environ, "OMP_PROFILE not unset"
    \\assert os.path.isfile(os.path.join(cfg_dir, "models.json")), "missing models.json"
    \\assert os.path.isfile(os.path.join(cfg_dir, "models.yml")), "missing models.yml"
    \\name = os.environ.get("SUSHI_AGENT_NAME", "")
    \\if name:
    \\    env_dst = os.path.join(os.getcwd(), "mock_env_" + name + ".json")
    \\    env_tmp = env_dst + ".tmp." + str(os.getpid())
    \\    with open(env_tmp, "w") as f:
    \\        json.dump({"agent_name": name, "mcp_url": os.environ.get("SUSHI_MCP_URL")}, f)
    \\        f.flush()
    \\    os.replace(env_tmp, env_dst)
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

/// Writes the mock RPC agent into `dir_path` and returns its owned absolute path.
fn writeMockRpcAgentScript(a: std.mem.Allocator, io: std.Io, dir_path: []const u8) ![]u8 {
    const script_path = try std.fs.path.join(a, &.{ dir_path, "mock_rpc_agent.py" });
    errdefer a.free(script_path);
    try writePrivateFile(a, io, script_path, mock_rpc_agent_script);
    const script_z = try a.dupeSentinel(u8, script_path, 0);
    defer a.free(script_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(script_z.ptr, 0o700));
    return script_path;
}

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
    const script_path = try writeMockRpcAgentScript(a, io, root_real);
    defer a.free(script_path);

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

test "mcp_pi_bridge: worker name validation, duplicate live-name rejection, and findWorker by name/id" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expect(isValidWorkerName("a"));
    try std.testing.expect(isValidWorkerName("1"));
    try std.testing.expect(isValidWorkerName("alpha-1_beta"));
    const name32: [32]u8 = @splat('a');
    const name33: [33]u8 = @splat('a');
    try std.testing.expect(isValidWorkerName(&name32));
    try std.testing.expect(!isValidWorkerName(""));
    try std.testing.expect(!isValidWorkerName("all"));
    try std.testing.expect(!isValidWorkerName("Alpha"));
    try std.testing.expect(!isValidWorkerName("-alpha"));
    try std.testing.expect(!isValidWorkerName("_alpha"));
    try std.testing.expect(!isValidWorkerName("al pha"));
    try std.testing.expect(!isValidWorkerName(&name33));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);
    const script_path = try writeMockRpcAgentScript(a, io, root_real);
    defer a.free(script_path);

    var bridge = Bridge.init(a, io, "http://127.0.0.1:1", root_real, "test-key", script_path);
    defer bridge.deinit();

    try std.testing.expectError(error.InvalidWorkerName, bridge.spawn(.{ .prompt = "hi", .name = "all" }, null));
    try std.testing.expectError(error.InvalidWorkerName, bridge.spawn(.{ .prompt = "hi", .name = "Bad Name" }, null));

    const spawn_json = try bridge.spawn(.{ .prompt = "hello", .model = "mock-model", .name = "alpha" }, null);
    defer a.free(spawn_json);
    var spawn_p = try std.json.parseFromSlice(std.json.Value, a, spawn_json, .{});
    defer spawn_p.deinit();
    try std.testing.expectEqualStrings("alpha", spawn_p.value.object.get("name").?.string);
    const wid = spawn_p.value.object.get("worker_id").?.string;

    // A second live worker may not reuse the name.
    try std.testing.expectError(error.DuplicateWorkerName, bridge.spawn(.{ .prompt = "hi", .model = "mock-model", .name = "alpha" }, null));

    // Lookup by name and by id resolve the same worker.
    const by_name = bridge.findWorker("alpha") orelse return error.TestUnexpectedResult;
    const by_id = bridge.findWorker(wid) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(by_name, by_id);

    // `status` accepts a name and echoes it in both the single and list views.
    const st = try bridge.status("alpha", 0, 5, null);
    defer a.free(st);
    var st_p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
    defer st_p.deinit();
    try std.testing.expectEqualStrings("alpha", st_p.value.object.get("name").?.string);

    const list = try bridge.status(null, 0, 5, null);
    defer a.free(list);
    var list_p = try std.json.parseFromSlice(std.json.Value, a, list, .{});
    defer list_p.deinit();
    try std.testing.expectEqualStrings("alpha", list_p.value.object.get("workers").?.array.items[0].object.get("name").?.string);

    // Canonical worker_id + name echoed by steer/followUp/abort even when addressed by name.
    const ab = try bridge.abort("alpha", true);
    defer a.free(ab);
    var ab_p = try std.json.parseFromSlice(std.json.Value, a, ab, .{});
    defer ab_p.deinit();
    try std.testing.expectEqualStrings(wid, ab_p.value.object.get("worker_id").?.string);
    try std.testing.expectEqualStrings("alpha", ab_p.value.object.get("name").?.string);

    // Immutable worker_id (`w1`) cannot be shadowed as a new worker's name even after `w1` exited.
    try std.testing.expectError(error.DuplicateWorkerName, bridge.spawn(.{ .prompt = "hi", .model = "mock-model", .name = wid }, null));

    // An exited worker releases its name; `findWorker` then prefers the live replacement.
    const respawn_json = try bridge.spawn(.{ .prompt = "hello", .model = "mock-model", .name = "alpha" }, null);
    defer a.free(respawn_json);
    var respawn_p = try std.json.parseFromSlice(std.json.Value, a, respawn_json, .{});
    defer respawn_p.deinit();
    const new_wid = respawn_p.value.object.get("worker_id").?.string;
    try std.testing.expect(!std.mem.eql(u8, new_wid, wid));
    const live = bridge.findWorker("alpha") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings(new_wid, live.id);

    // After the 2nd "alpha" also exits, `findWorker("alpha")` returns the LATEST exited match (`new_wid`).
    const ab2 = try bridge.abort("alpha", true);
    defer a.free(ab2);
    const latest_exited = bridge.findWorker("alpha") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings(new_wid, latest_exited.id);

    // Reverse ID-vs-name collision: naming a worker `"w4"` forces the next unnamed worker to skip `"w4"` -> `"w5"` with default `name == worker_id`.
    const clash_json = try bridge.spawn(.{ .prompt = "hello", .model = "mock-model", .name = "w4" }, null);
    defer a.free(clash_json);
    var clash_p = try std.json.parseFromSlice(std.json.Value, a, clash_json, .{});
    defer clash_p.deinit();
    try std.testing.expectEqualStrings("w3", clash_p.value.object.get("worker_id").?.string);
    try std.testing.expectEqualStrings("w4", clash_p.value.object.get("name").?.string);

    const unnamed_json = try bridge.spawn(.{ .prompt = "hello", .model = "mock-model" }, null);
    defer a.free(unnamed_json);
    var unnamed_p = try std.json.parseFromSlice(std.json.Value, a, unnamed_json, .{});
    defer unnamed_p.deinit();
    try std.testing.expectEqualStrings("w5", unnamed_p.value.object.get("worker_id").?.string);
    try std.testing.expectEqualStrings("w5", unnamed_p.value.object.get("name").?.string);
}

test "mcp_pi_bridge: SUSHI_AGENT_NAME and SUSHI_MCP_URL are exported, replaced, and scrubbed when unset" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);
    const script_path = try writeMockRpcAgentScript(a, io, root_real);
    defer a.free(script_path);

    var bridge = Bridge.init(a, io, "http://127.0.0.1:1", root_real, "test-key", script_path);
    defer bridge.deinit();
    try bridge.setMcpUrl("http://127.0.0.1:4321/mcp");
    // Replace URL before spawning to confirm old URL is freed and updated.
    try bridge.setMcpUrl("http://127.0.0.1:5432");

    const spawn_json = try bridge.spawn(.{ .prompt = "hello", .model = "mock-model", .name = "envcheck" }, null);
    defer a.free(spawn_json);

    // The mock agent atomically records its inherited env into `mock_env_<name>.json` at startup.
    const env_path = try std.fs.path.join(a, &.{ root_real, "mock_env_envcheck.json" });
    defer a.free(env_path);
    var env_body: ?[]u8 = null;
    defer if (env_body) |b| a.free(b);
    for (0..100) |_| {
        env_body = std.Io.Dir.cwd().readFileAlloc(io, env_path, a, .limited(4096)) catch null;
        if (env_body != null) break;
        std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
    }
    const env_json = env_body orelse return error.TestUnexpectedResult;
    var env_p = try std.json.parseFromSlice(std.json.Value, a, env_json, .{});
    defer env_p.deinit();
    try std.testing.expectEqualStrings("envcheck", env_p.value.object.get("agent_name").?.string);
    try std.testing.expectEqualStrings("http://127.0.0.1:5432", env_p.value.object.get("mcp_url").?.string);

    // Clearing `mcp_url` scrubs `SUSHI_MCP_URL` from newly spawned children.
    try bridge.setMcpUrl("");
    const spawn_unset = try bridge.spawn(.{ .prompt = "hello", .model = "mock-model", .name = "envunset" }, null);
    defer a.free(spawn_unset);
    const unset_path = try std.fs.path.join(a, &.{ root_real, "mock_env_envunset.json" });
    defer a.free(unset_path);
    var unset_body: ?[]u8 = null;
    defer if (unset_body) |b| a.free(b);
    for (0..100) |_| {
        unset_body = std.Io.Dir.cwd().readFileAlloc(io, unset_path, a, .limited(4096)) catch null;
        if (unset_body != null) break;
        std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
    }
    const unset_json = unset_body orelse return error.TestUnexpectedResult;
    var unset_p = try std.json.parseFromSlice(std.json.Value, a, unset_json, .{});
    defer unset_p.deinit();
    try std.testing.expectEqualStrings("envunset", unset_p.value.object.get("agent_name").?.string);
    try std.testing.expect(unset_p.value.object.get("mcp_url").? == .null);

    // Direct check: `buildChildEnvironMap` removes `SUSHI_MCP_URL` and `SUSHI_API_KEY` when null/empty.
    var clean_env = try buildChildEnvironMap(a, root_real, "http://127.0.0.1:1", null, "scrub", null);
    defer clean_env.deinit();
    try std.testing.expect(clean_env.get("SUSHI_MCP_URL") == null);
    try std.testing.expect(clean_env.get("SUSHI_API_KEY") == null);
    try std.testing.expectEqualStrings("scrub", clean_env.get("SUSHI_AGENT_NAME").?);
}

test "mcp_pi_bridge: deliverBoardNotification steers running, wakes idle, skips self, and broadcasts mention_all" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);
    const script_path = try writeMockRpcAgentScript(a, io, root_real);
    defer a.free(script_path);

    var bridge = Bridge.init(a, io, "http://127.0.0.1:1", root_real, "test-key", script_path);
    defer bridge.deinit();

    // `alpha` stays `.running` (the mock never ends a plain `prompt` turn); `beta` is driven to `.idle`.
    const alpha_json = try bridge.spawn(.{ .prompt = "hello", .model = "mock-model", .name = "alpha" }, null);
    defer a.free(alpha_json);
    const beta_json = try bridge.spawn(.{ .prompt = "hello", .model = "mock-model", .name = "beta" }, null);
    defer a.free(beta_json);
    const beta_fu = try bridge.followUp("beta", "settle");
    defer a.free(beta_fu);
    var beta_fu_p = try std.json.parseFromSlice(std.json.Value, a, beta_fu, .{});
    defer beta_fu_p.deinit();
    try std.testing.expectEqualStrings("w2", beta_fu_p.value.object.get("worker_id").?.string);
    try std.testing.expectEqualStrings("beta", beta_fu_p.value.object.get("name").?.string);
    const beta_idle = try bridge.status("beta", 3000, 5, null);
    defer a.free(beta_idle);
    var beta_idle_p = try std.json.parseFromSlice(std.json.Value, a, beta_idle, .{});
    defer beta_idle_p.deinit();
    try std.testing.expectEqualStrings("idle", beta_idle_p.value.object.get("state").?.string);

    // 1. A running worker receives `steer` with the formatted board message.
    const s1 = bridge.deliverBoardNotification("beta", 1, "pivot", &.{"alpha"}, false);
    try std.testing.expectEqual(@as(usize, 1), s1.steered);
    try std.testing.expectEqual(@as(usize, 0), s1.woken);
    try std.testing.expectEqual(@as(usize, 0), s1.failed);
    const alpha_after = try bridge.status("alpha", 3000, 5, null);
    defer a.free(alpha_after);
    var alpha_p = try std.json.parseFromSlice(std.json.Value, a, alpha_after, .{});
    defer alpha_p.deinit();
    try std.testing.expectEqualStrings("steered:[Board #1 from @beta]\npivot", alpha_p.value.object.get("latest_assistant_text").?.string);

    // 2. Self-delivery is suppressed when `sender` equals the worker name.
    const s2 = bridge.deliverBoardNotification("alpha", 2, "self", &.{"alpha"}, false);
    try std.testing.expectEqual(@as(usize, 0), s2.steered + s2.woken + s2.failed);

    // 3. An idle worker is woken with `prompt` + `streamingBehavior: "followUp"`.
    const s3 = bridge.deliverBoardNotification("alpha", 3, "wake up", &.{"beta"}, false);
    try std.testing.expectEqual(@as(usize, 0), s3.steered);
    try std.testing.expectEqual(@as(usize, 1), s3.woken);
    try std.testing.expectEqual(@as(usize, 0), s3.failed);
    const beta_after = try bridge.status("beta", 3000, 5, null);
    defer a.free(beta_after);
    var beta_p = try std.json.parseFromSlice(std.json.Value, a, beta_after, .{});
    defer beta_p.deinit();
    try std.testing.expectEqualStrings("followup:[Board #3 from @alpha]\nwake up", beta_p.value.object.get("latest_assistant_text").?.string);
    try std.testing.expectEqualStrings("idle", beta_p.value.object.get("state").?.string);

    // 4. `mention_all` broadcasts to every other live worker (never the sender).
    const s4 = bridge.deliverBoardNotification("alpha", 4, "everyone", &.{}, true);
    try std.testing.expectEqual(@as(usize, 0), s4.steered);
    try std.testing.expectEqual(@as(usize, 1), s4.woken);
    try std.testing.expectEqual(@as(usize, 0), s4.failed);
    const beta_all = try bridge.status("beta", 3000, 5, null);
    defer a.free(beta_all);
    var beta_all_p = try std.json.parseFromSlice(std.json.Value, a, beta_all, .{});
    defer beta_all_p.deinit();
    try std.testing.expectEqualStrings("followup:[Board #4 from @alpha]\neveryone", beta_all_p.value.object.get("latest_assistant_text").?.string);

    // 5. Deduplicates targets referencing the same worker by both `name` and `worker_id` (`w2` == `beta`).
    const s5 = bridge.deliverBoardNotification("alpha", 5, "dedup", &.{ "beta", "w2" }, false);
    try std.testing.expectEqual(@as(usize, 0), s5.steered);
    try std.testing.expectEqual(@as(usize, 1), s5.woken);
    try std.testing.expectEqual(@as(usize, 0), s5.failed);
    const beta_dedup = try bridge.status("beta", 3000, 5, null);
    defer a.free(beta_dedup);

    // 6. Skips exited workers (`alpha` terminated -> mention does not deliver).
    const ab_alpha = try bridge.abort("alpha", true);
    defer a.free(ab_alpha);
    const s6 = bridge.deliverBoardNotification("beta", 6, "ghost", &.{"alpha"}, false);
    try std.testing.expectEqual(@as(usize, 0), s6.steered + s6.woken + s6.failed);

    // 7. Post-`shutdownAll` delivers nothing.
    bridge.shutdownAll();
    const s7 = bridge.deliverBoardNotification("coordinator", 7, "after-stop", &.{"beta"}, true);
    try std.testing.expectEqual(@as(usize, 0), s7.steered + s7.woken + s7.failed);
}

test "mcp_pi_bridge: omp argv includes --offline, PI_OFFLINE=1, SUSHI_API_KEY forward/scrub, PATH prepend, CLI hint, and ephemeral bin lifecycle" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Verify `.omp` argv includes `--offline` (omp 19+) alongside headless isolation flags.
    var omp_argv: std.ArrayList([]const u8) = .empty;
    defer omp_argv.deinit(a);
    try appendWorkerBaseArgv(a, &omp_argv, "/usr/local/bin/omp", .omp, "/work/repo", "/tmp/eph", "sushi/qwen");
    var has_offline = false;
    var has_no_lsp = false;
    var has_no_pty = false;
    var has_no_ext = false;
    var has_no_skills = false;
    var has_auto_approve = false;
    var has_cwd = false;
    for (omp_argv.items) |arg| {
        if (std.mem.eql(u8, arg, "--offline")) has_offline = true;
        if (std.mem.eql(u8, arg, "--no-lsp")) has_no_lsp = true;
        if (std.mem.eql(u8, arg, "--no-pty")) has_no_pty = true;
        if (std.mem.eql(u8, arg, "--no-extensions")) has_no_ext = true;
        if (std.mem.eql(u8, arg, "--no-skills")) has_no_skills = true;
        if (std.mem.eql(u8, arg, "--auto-approve")) has_auto_approve = true;
        if (std.mem.eql(u8, arg, "--cwd")) has_cwd = true;
    }
    try std.testing.expect(has_offline);
    try std.testing.expect(has_no_lsp);
    try std.testing.expect(has_no_pty);
    try std.testing.expect(has_no_ext);
    try std.testing.expect(has_no_skills);
    try std.testing.expect(has_auto_approve);
    try std.testing.expect(has_cwd);

    // 2. Verify `.pi` argv retains `--offline` and `--agent-dir`.
    var pi_argv: std.ArrayList([]const u8) = .empty;
    defer pi_argv.deinit(a);
    try appendWorkerBaseArgv(a, &pi_argv, "/usr/local/bin/pi", .pi, "/work/repo", "/tmp/eph", "sushi/qwen");
    var pi_offline = false;
    var pi_agent_dir = false;
    for (pi_argv.items) |arg| {
        if (std.mem.eql(u8, arg, "--offline")) pi_offline = true;
        if (std.mem.eql(u8, arg, "--agent-dir")) pi_agent_dir = true;
    }
    try std.testing.expect(pi_offline);
    try std.testing.expect(pi_agent_dir);

    // 3. Ephemeral dir creates `bin/{board-post,board-read,board-wait}` with mode 0o755; env exports PI_OFFLINE=1, forwards/scrubs SUSHI_API_KEY, & prepends bin to PATH.
    const eph_dir = try createEphemeralAgentConfigDir(a, io, "http://127.0.0.1:12345", "sushi", "test-model", &.{});
    defer a.free(eph_dir);

    for ([_][]const u8{ "board-post", "board-read", "board-wait" }) |tool_name| {
        const p = try std.fs.path.join(a, &.{ eph_dir, "bin", tool_name });
        defer a.free(p);
        const pz = try a.dupeSentinel(u8, p, 0);
        defer a.free(pz);
        var st: std.c.Stat = undefined;
        try std.testing.expectEqual(@as(c_int, 0), std.c.stat(pz.ptr, &st));
        try std.testing.expectEqual(@as(std.c.mode_t, 0o755), st.mode & 0o777);
        try std.testing.expect(isExecutableFile(a, p));
    }

    var env_map = try buildChildEnvironMap(a, eph_dir, "http://127.0.0.1:12345", "tok-secret", "w1", "http://127.0.0.1:12346");
    defer env_map.deinit();
    try std.testing.expectEqualStrings("1", env_map.get("PI_OFFLINE").?);
    try std.testing.expectEqualStrings("tok-secret", env_map.get("SUSHI_API_KEY").?);
    const bin_prefix = try std.fmt.allocPrint(a, "{s}/bin", .{eph_dir});
    defer a.free(bin_prefix);
    const child_path = env_map.get("PATH").?;
    try std.testing.expect(std.mem.startsWith(u8, child_path, bin_prefix));
    if (child_path.len > bin_prefix.len) {
        try std.testing.expectEqual(@as(u8, ':'), child_path[bin_prefix.len]);
    }

    var env_no_key = try buildChildEnvironMap(a, eph_dir, "http://127.0.0.1:12345", "", "w1", "http://127.0.0.1:12346");
    defer env_no_key.deinit();
    try std.testing.expect(env_no_key.get("SUSHI_API_KEY") == null);

    // 4. Built-in board CLI discovery hint via `resolveAppendSystemPrompt`.
    {
        const h1 = (try resolveAppendSystemPrompt(a, "http://127.0.0.1:12346", null, null)).?;
        defer a.free(h1);
        try std.testing.expect(std.mem.indexOf(u8, h1, "board-post") != null);
        try std.testing.expect(std.mem.indexOf(u8, h1, "<< 'EOF'") != null);
        try std.testing.expect(std.mem.indexOf(u8, h1, "board-read") != null);
        try std.testing.expect(std.mem.indexOf(u8, h1, "board-wait") != null);

        const h2 = (try resolveAppendSystemPrompt(a, "http://127.0.0.1:12346", null, "Custom rule.")).?;
        defer a.free(h2);
        try std.testing.expect(std.mem.startsWith(u8, h2, "Custom rule.\n\n"));
        try std.testing.expect(std.mem.indexOf(u8, h2, "board-post") != null);

        // Explicit `system_prompt` suppresses automatic board CLI hint; caller append still passes through.
        try std.testing.expect((try resolveAppendSystemPrompt(a, "http://127.0.0.1:12346", "Full override", null)) == null);
        const h3 = (try resolveAppendSystemPrompt(a, "http://127.0.0.1:12346", "Full override", "Extra")).?;
        defer a.free(h3);
        try std.testing.expectEqualStrings("Extra", h3);

        // No MCP URL -> no automatic board CLI hint.
        try std.testing.expect((try resolveAppendSystemPrompt(a, null, null, null)) == null);
    }

    // 5. `cleanupEphemeralDir` removes `bin/*`, `bin`, and `<ephemeral_dir>`.
    cleanupEphemeralDir(io, eph_dir);
    const eph_z = try a.dupeSentinel(u8, eph_dir, 0);
    defer a.free(eph_z);
    var st_after: std.c.Stat = undefined;
    try std.testing.expect(std.c.stat(eph_z.ptr, &st_after) != 0);
}

test "mcp_pi_bridge: deliverBoardNotificationWithMode supports auto, steer, follow_up, and none" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);
    const script_path = try writeMockRpcAgentScript(a, io, root_real);
    defer a.free(script_path);

    var bridge = Bridge.init(a, io, "http://127.0.0.1:1", root_real, "test-key", script_path);
    defer bridge.deinit();

    // `alpha` stays `.running`, `beta` transitions to `.idle`.
    const alpha_j = try bridge.spawn(.{ .prompt = "boot", .model = "mock", .name = "alpha" }, null);
    defer a.free(alpha_j);
    const beta_j = try bridge.spawn(.{ .prompt = "boot", .model = "mock", .name = "beta" }, null);
    defer a.free(beta_j);
    const beta_fu = try bridge.followUp("beta", "settle");
    defer a.free(beta_fu);
    const beta_s = try bridge.status("beta", 3000, 5, null);
    defer a.free(beta_s);

    // 1. `.none` skips both running and idle workers (zero steers, wakes, or queues).
    const s_none = bridge.deliverBoardNotificationWithMode("coordinator", 1, "silent @alpha @beta", &.{ "alpha", "beta" }, true, .none);
    try std.testing.expectEqual(@as(usize, 0), s_none.steered);
    try std.testing.expectEqual(@as(usize, 0), s_none.woken);
    try std.testing.expectEqual(@as(usize, 0), s_none.queued);
    try std.testing.expectEqual(@as(usize, 0), s_none.failed);

    // 2. `.follow_up` on running `alpha` queues `prompt` with `streamingBehavior: "followUp"` (never steers!),
    //    and wakes idle `beta`.
    const s_fu = bridge.deliverBoardNotificationWithMode("coordinator", 2, "next @alpha @beta", &.{ "alpha", "beta" }, false, .follow_up);
    try std.testing.expectEqual(@as(usize, 0), s_fu.steered);
    try std.testing.expectEqual(@as(usize, 1), s_fu.queued);
    try std.testing.expectEqual(@as(usize, 1), s_fu.woken);
    try std.testing.expectEqual(@as(usize, 0), s_fu.failed);

    const alpha_after = try bridge.status("alpha", 3000, 5, null);
    defer a.free(alpha_after);
    var alpha_p = try std.json.parseFromSlice(std.json.Value, a, alpha_after, .{});
    defer alpha_p.deinit();
    try std.testing.expectEqualStrings("followup:[Board #2 from @coordinator]\nnext @alpha @beta", alpha_p.value.object.get("latest_assistant_text").?.string);

    const beta_after = try bridge.status("beta", 3000, 5, null);
    defer a.free(beta_after);
    var beta_p = try std.json.parseFromSlice(std.json.Value, a, beta_after, .{});
    defer beta_p.deinit();
    try std.testing.expectEqualStrings("followup:[Board #2 from @coordinator]\nnext @alpha @beta", beta_p.value.object.get("latest_assistant_text").?.string);
}

test "mcp_pi_bridge: thinking_chars, streaming_chars, last_event_ms, and crash stderr_preview in list and single status" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Script 1: emits thinking_delta, thinking_end, text_delta, then settles on steer with a new turn_start.
    const think_script = try std.fs.path.join(a, &.{ root_real, "think_agent.py" });
    defer a.free(think_script);
    try writeExecutableFile(a, io, think_script,
        \\#!/usr/bin/env python3
        \\import json, sys
        \\def emit(o):
        \\    sys.stdout.write(json.dumps(o) + "\n")
        \\    sys.stdout.flush()
        \\for raw in sys.stdin:
        \\    raw = raw.strip()
        \\    if not raw: continue
        \\    c = json.loads(raw)
        \\    t = c.get("type")
        \\    if t == "prompt":
        \\        emit({"type": "agent_start"})
        \\        emit({"type": "turn_start"})
        \\        emit({"type": "message_update", "assistantMessageEvent": {"type": "thinking_delta", "delta": "step 1 "}})
        \\        emit({"type": "message_update", "assistantMessageEvent": {"type": "thinking_delta", "delta": "step 2"}})
        \\        emit({"type": "message_update", "assistantMessageEvent": {"type": "thinking_end", "content": "step 1 step 2"}})
        \\        emit({"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": "hello stream"}})
        \\    elif t == "steer":
        \\        emit({"type": "turn_start"})
        \\        emit({"type": "message_update", "assistantMessageEvent": {"type": "thinking_delta", "delta": "abc"}})
        \\        emit({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "done"}]}})
        \\        emit({"type": "turn_end"})
        \\        emit({"type": "agent_end", "willRetry": False})
        \\
    );

    // Script 2: crashes immediately with exit code 2 and a long (>160 byte) stderr line after blank lines.
    const crash_script = try std.fs.path.join(a, &.{ root_real, "crash_agent.py" });
    defer a.free(crash_script);
    try writeExecutableFile(a, io, crash_script,
        \\#!/usr/bin/env python3
        \\import sys
        \\sys.stderr.write("\n   \nError: unknown option --offline " + ("Z" * 200) + "\nsecond line\n")
        \\sys.stderr.flush()
        \\sys.exit(2)
        \\
    );

    // Script 3: exits cleanly with exit code 0 despite stderr noise (must NOT emit stderr_preview).
    const ok_script = try std.fs.path.join(a, &.{ root_real, "ok_agent.py" });
    defer a.free(ok_script);
    try writeExecutableFile(a, io, ok_script,
        \\#!/usr/bin/env python3
        \\import sys
        \\sys.stderr.write("harmless warning\n")
        \\sys.stderr.flush()
        \\sys.exit(0)
        \\
    );

    // 1. Verify thinking_chars, streaming_chars, and last_event_ms in both status(wid) and status(null).
    {
        var bridge = Bridge.init(a, io, "http://127.0.0.1:1", root_real, "test-key", think_script);
        defer bridge.deinit();

        const sj = try bridge.spawn(.{ .prompt = "think", .model = "mock", .name = "thinker" }, null);
        defer a.free(sj);

        var saw_streaming = false;
        var prev_event_ms: i64 = 0;
        for (0..80) |_| {
            const st = try bridge.status("thinker", 0, 10, null);
            defer a.free(st);
            var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
            defer p.deinit();
            const tc = p.value.object.get("thinking_chars").?.integer;
            const sc = p.value.object.get("streaming_chars").?.integer;
            const lm = p.value.object.get("last_event_ms").?.integer;
            if (tc == 13 and sc == 12) {
                try std.testing.expect(lm > 0);
                prev_event_ms = lm;
                saw_streaming = true;
                break;
            }
            std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
        }
        try std.testing.expect(saw_streaming);

        // Check `status(null)` summary also reports thinking_chars, streaming_chars, last_event_ms.
        const list_j = try bridge.status(null, 0, 10, null);
        defer a.free(list_j);
        var lp = try std.json.parseFromSlice(std.json.Value, a, list_j, .{});
        defer lp.deinit();
        const w0 = lp.value.object.get("workers").?.array.items[0].object;
        try std.testing.expectEqual(@as(i64, 13), w0.get("thinking_chars").?.integer);
        try std.testing.expectEqual(@as(i64, 12), w0.get("streaming_chars").?.integer);
        try std.testing.expect(w0.get("last_event_ms").?.integer >= prev_event_ms);

        // Steer triggers a new `turn_start` -> resets thinking_chars, adds 3 ("abc"), then `message_end` resets both thinking_chars and streaming_chars to 0 (#109/#111).
        const st_cmd = try bridge.steer("thinker", "finish");
        defer a.free(st_cmd);
        const after_j = try bridge.status("thinker", 3000, 10, null);
        defer a.free(after_j);
        var ap = try std.json.parseFromSlice(std.json.Value, a, after_j, .{});
        defer ap.deinit();
        try std.testing.expectEqualStrings("idle", ap.value.object.get("state").?.string);
        try std.testing.expectEqual(@as(i64, 0), ap.value.object.get("thinking_chars").?.integer);
        try std.testing.expectEqual(@as(i64, 0), ap.value.object.get("streaming_chars").?.integer);
        try std.testing.expect(ap.value.object.get("last_event_ms").?.integer >= prev_event_ms);
    }

    // 2. Verify crash exit_code + truncated stderr_preview (<=160 bytes) in both list and single status.
    {
        var bridge = Bridge.init(a, io, "http://127.0.0.1:1", root_real, "test-key", crash_script);
        defer bridge.deinit();

        const sj = bridge.spawn(.{ .prompt = "boom", .model = "mock", .name = "crasher" }, null) catch |err| blk: {
            // If child exits before prompt write finishes, the worker is already registered and terminated; inspect it below.
            if (err == error.PromptWriteFailed) break :blk try a.dupe(u8, "{}");
            return err;
        };
        defer a.free(sj);

        const st = try bridge.status("crasher", 3000, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try std.testing.expectEqualStrings("exited", p.value.object.get("state").?.string);
        try std.testing.expectEqual(@as(i64, 2), p.value.object.get("exit_code").?.integer);
        const prev = p.value.object.get("stderr_preview").?.string;
        try std.testing.expect(std.mem.startsWith(u8, prev, "Error: unknown option --offline "));
        try std.testing.expect(prev.len <= MAX_EVENT_FIELD_BYTES);

        const list_j = try bridge.status(null, 0, 10, null);
        defer a.free(list_j);
        var lp = try std.json.parseFromSlice(std.json.Value, a, list_j, .{});
        defer lp.deinit();
        const w0 = lp.value.object.get("workers").?.array.items[0].object;
        try std.testing.expectEqual(@as(i64, 2), w0.get("exit_code").?.integer);
        try std.testing.expectEqualStrings(prev, w0.get("stderr_preview").?.string);
    }

    // 3. Clean exit (exit_code == 0) exposes exit_code == 0 and omits stderr_preview.
    {
        var bridge = Bridge.init(a, io, "http://127.0.0.1:1", root_real, "test-key", ok_script);
        defer bridge.deinit();

        const sj = bridge.spawn(.{ .prompt = "ok", .model = "mock", .name = "clean" }, null) catch |err| blk: {
            if (err == error.PromptWriteFailed) break :blk try a.dupe(u8, "{}");
            return err;
        };
        defer a.free(sj);

        const st = try bridge.status("clean", 3000, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try std.testing.expectEqualStrings("exited", p.value.object.get("state").?.string);
        try std.testing.expectEqual(@as(i64, 0), p.value.object.get("exit_code").?.integer);
        try std.testing.expect(p.value.object.get("stderr_preview") == null);

        const list_j = try bridge.status(null, 0, 10, null);
        defer a.free(list_j);
        var lp = try std.json.parseFromSlice(std.json.Value, a, list_j, .{});
        defer lp.deinit();
        const w0 = lp.value.object.get("workers").?.array.items[0].object;
        try std.testing.expectEqual(@as(i64, 0), w0.get("exit_code").?.integer);
        try std.testing.expect(w0.get("stderr_preview") == null);
    }
}

test "mcp_pi_bridge: built-in sushi native flavor reports token telemetry in single and list status" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const listen_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(listen_raw >= 0);
    const listen_fd: posix.socket_t = @intCast(listen_raw);
    defer _ = std.c.close(listen_fd);
    _ = std.c.fcntl(listen_fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));

    const one: c_int = 1;
    _ = std.c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
    var bind_addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.bind(listen_fd, @ptrCast(&bind_addr), @sizeOf(posix.sockaddr.in)));
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 8));
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const MockSrv = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),

        fn sendChunk(cfd: posix.socket_t, data: []const u8) void {
            var buf: [64]u8 = undefined;
            const hdr = std.fmt.bufPrint(&buf, "{x}\r\n", .{data.len}) catch return;
            _ = std.c.write(cfd, hdr.ptr, hdr.len);
            if (data.len > 0) _ = std.c.write(cfd, data.ptr, data.len);
            _ = std.c.write(cfd, "\r\n", 2);
        }

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                defer _ = std.c.close(cfd);

                var req_buf: [32768]u8 = undefined;
                var total: usize = 0;
                while (total < req_buf.len) {
                    const n = std.c.read(cfd, req_buf[total..].ptr, req_buf.len - total);
                    if (n <= 0) break;
                    total += @intCast(n);
                    if (std.mem.indexOf(u8, req_buf[0..total], "\r\n\r\n")) |sep| {
                        var cl: usize = 0;
                        if (std.ascii.findIgnoreCase(req_buf[0..sep], "content-length:")) |ci| {
                            const rest = req_buf[ci + "content-length:".len .. sep];
                            const eol = std.mem.indexOf(u8, rest, "\r\n") orelse rest.len;
                            cl = std.fmt.parseInt(usize, std.mem.trim(u8, rest[0..eol], " \t"), 10) catch 0;
                        }
                        if (total >= sep + 4 + cl) break;
                    }
                }
                const req = req_buf[0..total];
                if (std.mem.startsWith(u8, req, "GET /v1/models ")) {
                    const body = "{\"data\":[{\"id\":\"sushi-test-model\",\"loaded\":true}]}";
                    var hbuf: [256]u8 = undefined;
                    const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len}) catch continue;
                    _ = std.c.write(cfd, h.ptr, h.len);
                    _ = std.c.write(cfd, body.ptr, body.len);
                } else if (std.mem.startsWith(u8, req, "POST /v1/chat/completions ")) {
                    const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                    _ = std.c.write(cfd, hdr.ptr, hdr.len);
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"native-bridge-ok\"}}]}\n\n");
                    sendChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":420,\"completion_tokens\":18,\"prompt_tokens_details\":{\"cached_tokens\":300}}}\n\n");
                    sendChunk(cfd, "data: [DONE]\n\n");
                    sendChunk(cfd, "");
                }
            }
        }
    };

    var srv = MockSrv{ .lfd = listen_fd };
    const srv_t = try std.Thread.spawn(.{}, MockSrv.run, .{&srv});
    defer {
        srv.stop.store(true, .release);
        _ = std.c.shutdown(listen_fd, std.c.SHUT.RDWR);
        const wake = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            var wa: posix.sockaddr.in = .{
                .family = posix.AF.INET,
                .port = bound_addr.port,
                .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
            };
            _ = std.c.connect(wake, @ptrCast(&wa), @sizeOf(posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(url);

    var bridge = Bridge.init(a, io, url, root_real, null, "omp");
    defer bridge.deinit();

    const sp = try bridge.spawn(.{ .prompt = "hello native", .agent = "sushi", .name = "nat1" }, null);
    defer a.free(sp);
    var sp_p = try std.json.parseFromSlice(std.json.Value, a, sp, .{});
    defer sp_p.deinit();
    try std.testing.expectEqualStrings("sushi", sp_p.value.object.get("flavor").?.string);
    try std.testing.expectEqualStrings("builtin:sushi", sp_p.value.object.get("agent").?.string);
    try std.testing.expectEqual(@as(i64, 0), sp_p.value.object.get("pid").?.integer);
    try std.testing.expectEqualStrings("sushi-test-model", sp_p.value.object.get("model").?.string);

    const st = try bridge.status("nat1", 3000, 10, null);
    defer a.free(st);
    var st_p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
    defer st_p.deinit();
    try std.testing.expectEqualStrings("idle", st_p.value.object.get("state").?.string);
    try std.testing.expectEqualStrings("native-bridge-ok", st_p.value.object.get("latest_assistant_text").?.string);
    try std.testing.expectEqual(@as(i64, 420), st_p.value.object.get("prompt_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 18), st_p.value.object.get("completion_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 300), st_p.value.object.get("cached_tokens").?.integer);

    // List view (`status(null)`) also exposes token telemetry.
    const list_j = try bridge.status(null, 0, 10, null);
    defer a.free(list_j);
    var lp = try std.json.parseFromSlice(std.json.Value, a, list_j, .{});
    defer lp.deinit();
    const w0 = lp.value.object.get("workers").?.array.items[0].object;
    try std.testing.expectEqualStrings("sushi", w0.get("flavor").?.string);
    try std.testing.expectEqual(@as(i64, 420), w0.get("prompt_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 18), w0.get("completion_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 300), w0.get("cached_tokens").?.integer);

    // Terminating abort exits cleanly with exit_code 0.
    const ab = try bridge.abort("nat1", true);
    defer a.free(ab);
    try std.testing.expect(std.mem.indexOf(u8, ab, "\"terminated\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, ab, "\"exit_code\":0") != null);
}
