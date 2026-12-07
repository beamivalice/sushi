//! Rewrites Inkling-2's special-token reply stream into the Qwen-style text the rest of the server parses:
//! a THINK block for reasoning, plain text for the answer, and a TOOLCALL block with `{"name": ..., "arguments": ...}`
//! for a call. Tokens arrive one at a time through `push`; `flush` closes whatever is still open at end of stream.
//! The key `"args"` becomes `"arguments"` by buffering each tool body (up to 64 KiB) and re-stringifying it with
//! `std.json` at the end-message token; an invalid body, or one without `"name"`, passes through unchanged.
const std = @import("std");

// The literal spellings are built by concatenation so no source line carries them whole.
const think_open = "<" ++ "think>";
const think_close = "</think>";
const tool_open = "<" ++ "tool_call>";
const tool_close = "</tool_call>";

/// The special token ids of Inkling-2's release tokenizer; each special-token spelling is one token.
pub const Ids = struct {
    message_model: u32 = 200001,
    content_text: u32 = 200004,
    eos: u32 = 200006,
    content_thinking: u32 = 200008,
    end_message: u32 = 200010,
    content_tool_error: u32 = 200022,
    invoke_tool_json: u32 = 200049,
    invoke_tool_text: u32 = 200057,
};

const State = enum {
    /// Outside any message; everything is written through.
    between,
    /// Right after the message-model token; tokens are held until a content token arrives.
    header,
    thinking,
    text,
    tool_json,
};

const header_limit = 64;
const body_limit = 64 * 1024;

/// The reply translator: feed it generated tokens one at a time, then `flush` at end of stream.
pub const Translator = struct {
    ids: Ids = .{},
    state: State = .between,
    /// Bytes held between the message-model token and the next content token (the tool or speaker name).
    held: std.ArrayList(u8) = .empty,
    /// Tool-call JSON body buffered for conversion, up to 64 KiB.
    body: std.ArrayList(u8) = .empty,

    pub fn deinit(self: *Translator, allocator: std.mem.Allocator) void {
        self.held.deinit(allocator);
        self.body.deinit(allocator);
        self.* = undefined;
    }

    /// Translate one generated token: `id` is the token id and `text` is what it decodes to (the literal special
    /// spelling for special tokens, which is ignored - the id decides). Appends the translated bytes to `out`.
    pub fn push(self: *Translator, allocator: std.mem.Allocator, id: u32, text: []const u8, out: *std.ArrayList(u8)) !void {
        if (id == self.ids.message_model) return self.beginHeader(out);
        if (id == self.ids.content_thinking) {
            self.discardHeader();
            try out.appendSlice(allocator, think_open);
            self.state = .thinking;
            return;
        }
        if (id == self.ids.content_text or id == self.ids.content_tool_error or id == self.ids.invoke_tool_text) {
            self.discardHeader();
            self.state = .text;
            return;
        }
        if (id == self.ids.invoke_tool_json) {
            self.discardHeader();
            self.body.clearRetainingCapacity();
            try out.appendSlice(allocator, tool_open);
            self.state = .tool_json;
            return;
        }
        if (id == self.ids.end_message) return self.endMessage(allocator, out);
        if (id == self.ids.eos) return;
        return self.pushOther(allocator, text, out);
    }

    /// End of stream: close an open tool call (body unconverted), an open thought, or dump held header bytes.
    /// Resets the translator.
    pub fn flush(self: *Translator, allocator: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
        switch (self.state) {
            .tool_json => {
                try out.appendSlice(allocator, self.body.items);
                try out.appendSlice(allocator, tool_close);
            },
            .thinking => try out.appendSlice(allocator, think_close),
            .header => try out.appendSlice(allocator, self.held.items),
            else => {},
        }
        self.reset();
    }

    /// Whether `flush` would write anything: an open thought, an open tool body, or held header bytes. A stream's
    /// end-of-stream flush asks this before it drains the translator.
    pub fn holds(self: *const Translator) bool {
        return switch (self.state) {
            .header => self.held.items.len > 0,
            .thinking, .tool_json => true,
            .between, .text => false,
        };
    }

    fn beginHeader(self: *Translator, out: *std.ArrayList(u8)) !void {
        _ = out;
        self.held.clearRetainingCapacity();
        self.state = .header;
    }

    fn endMessage(self: *Translator, allocator: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
        switch (self.state) {
            .thinking => try out.appendSlice(allocator, think_close),
            .tool_json => {
                try writeConvertedBody(allocator, out, self.body.items);
                try out.appendSlice(allocator, tool_close);
            },
            else => {},
        }
        self.state = .between;
    }

    fn pushOther(self: *Translator, allocator: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u8)) !void {
        switch (self.state) {
            .thinking, .text, .between => try out.appendSlice(allocator, text),
            .tool_json => {
                if (self.body.items.len + text.len <= body_limit) try self.body.appendSlice(allocator, text);
            },
            .header => {
                try self.held.appendSlice(allocator, text);
                if (self.held.items.len > header_limit) {
                    // More than 64 bytes held: it is not a name. Write it through as plain text and leave
                    // header state; everything after this point is pass-through until the stream ends.
                    try out.appendSlice(allocator, self.held.items);
                    self.held.clearRetainingCapacity();
                    self.state = .between;
                }
            },
        }
    }

    fn discardHeader(self: *Translator) void {
        self.held.clearRetainingCapacity();
    }

    fn reset(self: *Translator) void {
        self.state = .between;
        self.held.clearRetainingCapacity();
        self.body.clearRetainingCapacity();
    }
};

/// Appends the tool body to `out` as `{"name": ..., "arguments": ...}` with compact `std.json`; when the body is
/// not a JSON object or has no `"name"`, appends it unchanged.
fn writeConvertedBody(allocator: std.mem.Allocator, out: *std.ArrayList(u8), body: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const parsed = std.json.parseFromSlice(std.json.Value, arena.allocator(), body, .{}) catch {
        return out.appendSlice(allocator, body);
    };
    if (parsed.value != .object) return out.appendSlice(allocator, body);
    const obj = parsed.value.object;
    const name = obj.get("name") orelse return out.appendSlice(allocator, body);
    const args = obj.get("args") orelse std.json.Value{ .object = .{} };
    const text = try std.json.Stringify.valueAlloc(allocator, .{
        .name = name,
        .arguments = args,
    }, .{});
    defer allocator.free(text);
    try out.appendSlice(allocator, text);
}

// --------------------------------------------------------------------------- tests

const testing = std.testing;

const Item = struct { id: u32, text: []const u8 };

/// Joins the parts into one owned string.
fn cat(allocator: std.mem.Allocator, parts: []const []const u8) ![]const u8 {
    var l = std.ArrayList(u8).empty;
    errdefer l.deinit(allocator);
    for (parts) |part| try l.appendSlice(allocator, part);
    return l.toOwnedSlice(allocator);
}

/// Runs a whole stream through a fresh translator and returns the translated text; frees everything it made.
fn run(ids: Ids, pairs: []const Item) ![]const u8 {
    var t = Translator{ .ids = ids };
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(testing.allocator);
    defer t.deinit(testing.allocator);
    for (pairs) |p| try t.push(testing.allocator, p.id, p.text, &out);
    try t.flush(testing.allocator, &out);
    return try out.toOwnedSlice(testing.allocator);
}

fn expectOut(items: []const Item, want: []const u8) !void {
    const out = try run(.{}, items);
    defer testing.allocator.free(out);
    try testing.expectEqualStrings(want, out);
}

test "thinking then answer" {
    const ids = Ids{};
    const items = [_]Item{
        .{ .id = ids.message_model, .text = "<|message_model|>" },
        .{ .id = ids.content_thinking, .text = "<|content_thinking|>" },
        .{ .id = 100, .text = "Let me" },
        .{ .id = 101, .text = " think" },
        .{ .id = ids.end_message, .text = "<|end_message|>" },
        .{ .id = ids.message_model, .text = "<|message_model|>" },
        .{ .id = ids.content_text, .text = "<|content_text|>" },
        .{ .id = 102, .text = "Hi" },
        .{ .id = 103, .text = "!" },
        .{ .id = ids.end_message, .text = "<|end_message|>" },
        .{ .id = ids.eos, .text = "<|content_model_end_sampling|>" },
    };
    const want = try cat(testing.allocator, &.{ think_open, "Let me think", think_close, "Hi!" });
    defer testing.allocator.free(want);
    try expectOut(&items, want);
}

test "tool call with the name tokens before it" {
    const ids = Ids{};
    const items = [_]Item{
        .{ .id = ids.message_model, .text = "<|message_model|>" },
        .{ .id = 100, .text = "look" },
        .{ .id = 101, .text = "up" },
        .{ .id = ids.invoke_tool_json, .text = "<|content_invoke_tool_json|>" },
        .{ .id = 102, .text = "{\"name\":\"lookup\"," },
        .{ .id = 103, .text = "\"args\":{\"q\":\"" },
        .{ .id = 104, .text = "cats\",\"n\":2}}" },
        .{ .id = ids.end_message, .text = "<|end_message|>" },
        .{ .id = ids.eos, .text = "<|content_model_end_sampling|>" },
    };
    const want = try cat(testing.allocator, &.{ tool_open, "{\"name\":\"lookup\",\"arguments\":{\"q\":\"cats\",\"n\":2}}", tool_close });
    defer testing.allocator.free(want);
    try expectOut(&items, want);
}

test "thinking, text, then two tool calls in a row" {
    const ids = Ids{};
    const items = [_]Item{
        .{ .id = ids.content_thinking, .text = "<|content_thinking|>" },
        .{ .id = 100, .text = "hmm" },
        .{ .id = ids.end_message, .text = "<|end_message|>" },
        .{ .id = ids.content_text, .text = "<|content_text|>" },
        .{ .id = 101, .text = "sure" },
        .{ .id = ids.end_message, .text = "<|end_message|>" },
        .{ .id = ids.invoke_tool_json, .text = "<|content_invoke_tool_json|>" },
        .{ .id = 102, .text = "{\"name\":\"a\",\"args\":{}}" },
        .{ .id = ids.end_message, .text = "<|end_message|>" },
        .{ .id = ids.invoke_tool_json, .text = "<|content_invoke_tool_json|>" },
        .{ .id = 103, .text = "{\"name\":\"b\",\"args\":{\"x\":1}}" },
        .{ .id = ids.end_message, .text = "<|end_message|>" },
    };
    const want = try cat(testing.allocator, &.{ think_open, "hmm", think_close, "sure", tool_open, "{\"name\":\"a\",\"arguments\":{}}", tool_close, tool_open, "{\"name\":\"b\",\"arguments\":{\"x\":1}}", tool_close });
    defer testing.allocator.free(want);
    try expectOut(&items, want);
}

test "text only, no message_model" {
    const ids = Ids{};
    const items = [_]Item{
        .{ .id = ids.content_text, .text = "<|content_text|>" },
        .{ .id = 100, .text = "ok" },
        .{ .id = ids.end_message, .text = "<|end_message|>" },
    };
    try expectOut(&items, "ok");
}

test "invalid JSON tool call passes through unchanged" {
    const ids = Ids{};
    const items = [_]Item{
        .{ .id = ids.invoke_tool_json, .text = "<|content_invoke_tool_json|>" },
        .{ .id = 100, .text = "{\"name\":\"x\",\"args\":{oops" },
        .{ .id = ids.end_message, .text = "<|end_message|>" },
    };
    const want = try cat(testing.allocator, &.{ tool_open, "{\"name\":\"x\",\"args\":{oops", tool_close });
    defer testing.allocator.free(want);
    try expectOut(&items, want);
}

test "stream ends inside a thought: flush closes it" {
    const ids = Ids{};
    const items = [_]Item{
        .{ .id = ids.content_thinking, .text = "<|content_thinking|>" },
        .{ .id = 100, .text = "still thinking" },
    };
    const want = try cat(testing.allocator, &.{ think_open, "still thinking", think_close });
    defer testing.allocator.free(want);
    try expectOut(&items, want);
}

test "header longer than 64 bytes is written through as text" {
    const ids = Ids{};
    var long_buf: [65]u8 = undefined;
    @memset(long_buf[0..], 'x');
    const items = [_]Item{
        .{ .id = ids.message_model, .text = "<|message_model|>" },
        .{ .id = 100, .text = long_buf[0..] },
        .{ .id = 101, .text = "tail" },
    };
    var exp = std.ArrayList(u8).empty;
    defer exp.deinit(testing.allocator);
    try exp.appendSlice(testing.allocator, long_buf[0..]);
    try exp.appendSlice(testing.allocator, "tail");
    try expectOut(&items, exp.items);
}

test "a header that overflows across several tokens writes every held byte" {
    const ids = Ids{};
    const ys: [63]u8 = @splat('y');
    const items = [_]Item{
        .{ .id = ids.message_model, .text = "<|message_model|>" },
        .{ .id = 100, .text = "abc" },
        .{ .id = 101, .text = &ys },
        .{ .id = 102, .text = "!" },
    };
    try expectOut(&items, "abc" ++ ys ++ "!");
}
