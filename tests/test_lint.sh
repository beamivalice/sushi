#!/bin/bash
# sushi-test: tier=hermetic
# test_lint.sh — scripts/lint/, which `zig build lint` (and so `zig build test`) runs over src/: per rule a red probe
# in a temporary tree, the allowlist, a stale entry, and the real tree with the real allowlist. Compile only, no GPU;
# it obeys the QUIET marker like any build. A new rule adds its probe cases here.
#
# Usage: ./tests/test_lint.sh

set -u
cd "$(dirname "$0")/.." || exit 1
REPO="$PWD"
ZIG="${ZIG:-$REPO/.zig-toolchain/zig}"
QUIET=$HOME/.sushi/runs/QUIET
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
FAIL=0
fail() { FAIL=$((FAIL + 1)); echo "  FAIL: $1"; sed 's/^/    /' "$TMP/out" | head -12; }

while [ -e "$QUIET" ]; do sleep 5; done
taskpolicy -a "$ZIG" build-exe scripts/lint/main.zig "-femit-bin=$TMP/lint" >"$TMP/out" 2>&1 || { fail "the lint builds"; echo "FAIL"; exit 1; }

# A tree is src/ plus an allowlist; the lint runs from its root so reports name src/<file>.
tree() { rm -rf "$TMP/t"; mkdir -p "$TMP/t/src"; : > "$TMP/t/allow"; }
lint() { (cd "$TMP/t" && "$TMP/lint" src allow) >"$TMP/out" 2>&1; }
expect_red() { # <what> <text the report holds>
  if lint; then fail "$1 should fail"; elif ! grep -q -- "$2" "$TMP/out"; then fail "$1 should report '$2'"; fi
}
expect_green() { lint || fail "$1 should pass"; [ ! -s "$TMP/out" ] || fail "$1 should print nothing"; }

# rule shape-offset-write
tree
printf '%s\n' 'const max_dims = 8;' 'fn f(dims: []const c_int) void {' '    var shape: [max_dims]c_int = undefined;' '    @memcpy(shape[1..][0..dims.len], dims);' '}' > "$TMP/t/src/p.zig"
expect_red "an offset write into a shape buffer" "src/p.zig:4:5 \[shape-offset-write\] f: @memcpy into shape buffer 'shape' at an offset"

tree
printf '%s\n' 'const core = struct { const max_dims = 8; };' 'fn g(dims: []const c_int, at: usize) void {' '    var s: [core.max_dims]c_int = undefined;' '    @memcpy(s[at..][0..dims.len], dims);' '}' > "$TMP/t/src/p.zig"
expect_red "an offset write into a core.max_dims buffer" "\[shape-offset-write\] g: @memcpy into shape buffer 's'"

tree
printf '%s\n' 'const max_dims = 8;' 'fn h(dims: []const c_int) void {' '    var shape: [max_dims]c_int = undefined;' '    @memcpy(shape[0..dims.len], dims);' '    _ = shape;' '}' > "$TMP/t/src/p.zig"
expect_green "a write from axis 0"

# rule const-write
tree
printf '%s\n' 'const S = struct { x: u32 };' 'fn f(self: *const S) void {' '    @constCast(self).x = 1;' '}' > "$TMP/t/src/p.zig"
expect_red "a *const param cast" "src/p.zig:3:5 \[const-write\] f: @constCast of const param 'self'"

tree
printf '%s\n' 'fn g(buf: []const u8) void {' '    @constCast(buf.ptr)[0] = 1;' '}' > "$TMP/t/src/p.zig"
expect_red "a []const param cast" "\[const-write\] g: @constCast of const param 'buf'"

tree
printf '%s\n' 'const Job = struct { n: u32 };' 'fn h() void {' '    const job = Job{ .n = 0 };' '    @constCast(&job).n = 1;' '}' > "$TMP/t/src/p.zig"
expect_red "a const local cast" "\[const-write\] h: @constCast of const local 'job'"

tree
printf '%s\n' 'fn o(p: ?*const u8) void {' '    @constCast(p.?).* = 1;' '}' > "$TMP/t/src/p.zig"
expect_red "a ?*const param cast" "const param 'p'"

tree
printf '%s\n' 'const S = struct { x: u32 };' 'fn m(self: *S, other: []const u8) void {' '    var s: S = .{ .x = 0 };' \
  '    @constCast(self).x = 1;' '    @constCast(&s).x = 1;' '    { const job = S{ .x = 0 }; _ = job; }' \
  '    var job: S = .{ .x = 0 };' '    @constCast(&job).x = 2;' '    _ = other;' '}' > "$TMP/t/src/p.zig"
expect_green "a cast of a mutable param, a var local and a name reused after its const scope"

# rule unused-import
tree
printf '%s\n' 'const std = @import("std");' 'const dead = @import("dead.zig");' 'pub fn f() void { _ = std; }' > "$TMP/t/src/p.zig"
expect_red "an unused import" "src/p.zig:2:7 \[unused-import\] dead: unused import 'dead'"

tree
printf '%s\n' 'const std = @import("std");' 'const Foo = std.mem.Allocator;' 'const Bar = std;' 'pub fn f() void { _ = std; }' > "$TMP/t/src/p.zig"
expect_red "an unused alias" "\[unused-import\] Foo: unused alias 'Foo'"

tree
printf '%s\n' 'const std = @import("std");' 'const note = @import("note.zig");' 'pub fn f() void {' '    _ = std; // note' '    _ = "note";' \
  '    _ = std.note;' '}' > "$TMP/t/src/p.zig"
expect_red "a name only in a comment, a string and a field" "\[unused-import\] note:"

tree
printf '%s\n' 'const std = @import("std");' 'const used = @import("used.zig");' 'const Alias = std.mem.Allocator;' \
  'const only_test = @import("t.zig");' 'const @"odd name" = @import("odd.zig");' 'pub const exported = @import("e.zig");' \
  'pub const Exported = std.mem.Allocator;' 'comptime { _ = @"odd name"; }' 'const _ = @import("side.zig");' \
  'pub fn f(a: Alias) void { _ = used; _ = a; }' 'test "t" { _ = only_test; }' > "$TMP/t/src/p.zig"
expect_green "used, pub, test-only, quoted and discard imports"

# rule reply-bypass
tree
printf '%s\n' 'const tc = @import("tool_calls.zig");' 'pub fn f(a: u8) void {' '    _ = tc.parseToolCalls(a, "x");' '}' > "$TMP/t/src/anthropic.zig"
expect_red "a surface calling the raw parser" "src/anthropic.zig:3:12 \[reply-bypass\] f: parseToolCalls: read calls"

tree
printf '%s\n' 'pub fn f() void {' '    _ = .{ .text = "", .prefill_tps = 0.0 };' '}' > "$TMP/t/src/responses_api.zig"
expect_red "a surface building a GenerationResult" "src/responses_api.zig:2:25 \[reply-bypass\] f: a GenerationResult literal"

tree
printf '%s\n' 'const tc = @import("tool_calls.zig");' 'pub fn f(a: u8) void {' '    _ = tc.parseToolCalls(a, "x");' '}' 'test "t" { _ = .{ .prefill_tps = 0.0 }; }' > "$TMP/t/src/other.zig"
printf '%s\n' 'test "t" { _ = .{ .prefill_tps = 0.0 }; }' > "$TMP/t/src/generation_stream.zig"
expect_green "the raw parser outside a surface, and a result literal in a test or in generation_stream.zig"

tree
printf '%s\n' 'pub fn f() void {' '    _ = .{ .stops = 0, .normalize = true };' '}' > "$TMP/t/src/generation_stream.zig"
expect_red "a surface writing an Ask's normalize as a literal" "src/generation_stream.zig:2:25 \[reply-bypass\] f: normalize"

tree
printf '%s\n' 'pub fn f(c: u8) void {' '    _ = .{ .stops = 0, .normalize = !routed(c) };' '}' > "$TMP/t/src/anthropic.zig"
printf '%s\n' 'test "t" { _ = .{ .normalize = true }; }' > "$TMP/t/src/responses_api.zig"
expect_green "a normalize that reads the one predicate, and a literal in a test"

tree
printf '%s\n' 'const think_tags = @import("think_tags.zig");' 'pub fn f(b: []const u8, s: anytype) void {' '    _ = think_tags.streamThinkGateScan(b, true, false, false, s);' '}' > "$TMP/t/src/responses_api.zig"
expect_red "a surface calling streamThinkGateScan directly" "src/responses_api.zig:3:20 \[reply-bypass\] f: streamThinkGateScan"

tree
printf '%s\n' 'const think_tags = @import("think_tags.zig");' 'pub fn g(b: []const u8, s: anytype) void {' '    _ = think_tags.streamShouldBufferForToolsScan(b, s);' '}' > "$TMP/t/src/anthropic.zig"
expect_red "a surface calling streamShouldBufferForToolsScan directly" "src/anthropic.zig:3:20 \[reply-bypass\] g: streamShouldBufferForToolsScan"

tree
printf '%s\n' 'const think_tags = @import("think_tags.zig");' 'pub fn h(a: anytype, s: []const u8) !void {' '    _ = try think_tags.parseCloseTail(.text, a, s);' '}' > "$TMP/t/src/generation_stream.zig"
expect_red "a surface calling parseCloseTail directly" "src/generation_stream.zig:3:24 \[reply-bypass\] h: parseCloseTail"

tree
printf '%s\n' 'const think_tags = @import("think_tags.zig");' \
  'pub fn s1(b: []const u8) void { _ = think_tags.streamThinkGate(.text, b, true, false); }' \
  'pub fn s2(b: []const u8) void { _ = think_tags.streamThinkGate2(.text, b, true, false, false); }' \
  'pub fn s3(b: []const u8) void { _ = think_tags.streamShouldBufferForTools(.text, b); }' > "$TMP/t/src/completions.zig"
printf '%s\n' 'const think_tags = @import("think_tags.zig");' \
  'pub fn s4(b: []const u8) void { _ = think_tags.heldThoughtSoFar(.text, b, true, false); }' \
  'pub fn s5(b: []const u8, h: anytype, t: anytype) void { _ = think_tags.heldThoughtSoFarScan(b, true, false, h, t); }' \
  'pub fn s6(b: []const u8) void { _ = think_tags.openThoughtFlush(.text, b, false); }' > "$TMP/t/src/server.zig"
expect_red "a surface calling streamThinkGate directly" "src/completions.zig:2:48 \[reply-bypass\] s1: streamThinkGate"
expect_red "a surface calling streamThinkGate2 directly" "src/completions.zig:3:48 \[reply-bypass\] s2: streamThinkGate2"
expect_red "a surface calling streamShouldBufferForTools directly" "src/completions.zig:4:48 \[reply-bypass\] s3: streamShouldBufferForTools"
expect_red "a surface calling heldThoughtSoFar directly" "src/server.zig:2:48 \[reply-bypass\] s4: heldThoughtSoFar"
expect_red "a surface calling heldThoughtSoFarScan directly" "src/server.zig:3:72 \[reply-bypass\] s5: heldThoughtSoFarScan"
expect_red "a surface calling openThoughtFlush directly" "src/server.zig:4:48 \[reply-bypass\] s6: openThoughtFlush"

tree
printf '%s\n' 'const think_tags = @import("think_tags.zig");' 'pub fn f(a: anytype, b: []const u8, s: anytype, h: anytype, t: anytype) !void {' \
  '    _ = think_tags.streamThinkGate(.text, b, true, false);' \
  '    _ = think_tags.streamThinkGate2(.text, b, true, false, false);' \
  '    _ = think_tags.streamThinkGateScan(b, true, false, false, s);' \
  '    _ = think_tags.streamShouldBufferForTools(.text, b);' \
  '    _ = think_tags.streamShouldBufferForToolsScan(b, s);' \
  '    _ = think_tags.heldThoughtSoFar(.text, b, true, false);' \
  '    _ = think_tags.heldThoughtSoFarScan(b, true, false, h, t);' \
  '    _ = think_tags.openThoughtFlush(.text, b, false);' \
  '    _ = try think_tags.parseCloseTail(.text, a, b);' '}' > "$TMP/t/src/reply_stream.zig"
printf '%s\n' 'const think_tags = @import("think_tags.zig");' 'pub fn f(a: anytype, b: []const u8, s: anytype, h: anytype, t: anytype) !void {' \
  '    _ = think_tags.streamThinkGate(.text, b, true, false);' \
  '    _ = think_tags.streamThinkGate2(.text, b, true, false, false);' \
  '    _ = think_tags.streamThinkGateScan(b, true, false, false, s);' \
  '    _ = think_tags.streamShouldBufferForTools(.text, b);' \
  '    _ = think_tags.streamShouldBufferForToolsScan(b, s);' \
  '    _ = think_tags.heldThoughtSoFar(.text, b, true, false);' \
  '    _ = think_tags.heldThoughtSoFarScan(b, true, false, h, t);' \
  '    _ = think_tags.openThoughtFlush(.text, b, false);' \
  '    _ = try think_tags.parseCloseTail(.text, a, b);' '}' > "$TMP/t/src/stream_pump.zig"
printf '%s\n' 'const think_tags = @import("think_tags.zig");' 'test "t" {' \
  '    _ = think_tags.streamThinkGate(.text, "", true, false);' \
  '    _ = think_tags.streamThinkGate2(.text, "", true, false, false);' \
  '    _ = think_tags.streamThinkGateScan("", true, false, false, undefined);' \
  '    _ = think_tags.streamShouldBufferForTools(.text, "");' \
  '    _ = think_tags.streamShouldBufferForToolsScan("", undefined);' \
  '    _ = think_tags.heldThoughtSoFar(.text, "", true, false);' \
  '    _ = think_tags.heldThoughtSoFarScan("", true, false, undefined, undefined);' \
  '    _ = think_tags.openThoughtFlush(.text, "", false);' \
  '    _ = try think_tags.parseCloseTail(.text, undefined, "");' '}' > "$TMP/t/src/responses_api.zig"
expect_green "raw stream helpers in reply_stream.zig, stream_pump.zig, and tests"

# rule request-bool-read
tree
printf '%s\n' 'fn f(root: Obj) bool {' '    return if (root.get("stream")) |v| v == .bool and v.bool else false;' '}' > "$TMP/t/src/server.zig"
expect_red "a request bool read that takes its default for another type" "src/server.zig:2:42 \[request-bool-read\] f: a bool compared with .bool"

tree
printf '%s\n' 'fn f(root: Obj) bool {' '    return if (root.get("stream")) |v| v == .bool and v.bool else false;' '}' > "$TMP/t/src/other.zig"
printf '%s\n' 'fn g(v: Value) bool {' '    return switch (v) { .bool => |b| b, else => false };' '}' 'test "t" { _ = v == .bool; }' > "$TMP/t/src/server.zig"
expect_green "a bool compared in a file that reads no request, a switch prong and a test"

# rule error-body-literal
tree
printf '%s\n' 'fn f(s: *S) !void {' '    try send(s, "{\"error\":\"metrics off\"}");' '}' > "$TMP/t/src/p.zig"
expect_red "a hand-built OpenAI error body" "src/p.zig:2:17 \[error-body-literal\] f: an error envelope spelled by hand"

tree
printf '%s\n' 'fn g(s: *S) !void {' '    try send(s,' '        \\{{"type":"error","error":{{"type":"x"}}}}' '    );' '}' > "$TMP/t/src/p.zig"
expect_red "a hand-built Anthropic error body in a multiline literal" "src/p.zig:3:9 \[error-body-literal\] g: an error envelope spelled by hand"

# Each spelling of the envelope's key: spaced, a format argument, split, "type": "error", a JSON writer's field,
# a multiline literal, a newline after the brace.
spellings=(
  'fn a1(m: []const u8) !void {|    _ = try std.fmt.allocPrint(alloc, "{{ \"error\": {{\"message\":\"{s}\"}}}}", .{m});|}|2:39'
  'fn a2(m: []const u8) !void {|    _ = try std.fmt.allocPrint(alloc, "{{\"{s}\":{{\"message\":\"{s}\"}}}}", .{ "error", m });|}|2:81'
  'fn a3(s: *S) !void {|    try send(s, "{" ++ "\"error\":{\"message\":\"x\"}}");|}|2:24'
  'fn a4(s: *S) !void {|    try send(s, "{\"type\": \"error\",\"error\":{\"type\":\"x\"}}");|}|2:17'
  'fn a5(w: *W, m: []const u8) !void {|    try w.write(.{ .@"error" = .{ .message = m } });|}|2:21'
  'fn a6(s: *S) !void {|    try send(s,|        \\{ "error": { "message": "x" } }|    );|}|3:9'
  'fn a7(s: *S) !void {|    try send(s, "{\n\"error\":{\"message\":\"x\"}}");|}|2:17'
)
for case in "${spellings[@]}"; do
  tree
  IFS='|' read -r -a lines <<< "$case"
  at="${lines[${#lines[@]}-1]}"
  unset 'lines[${#lines[@]}-1]'
  printf '%s\n' "${lines[@]}" > "$TMP/t/src/p.zig"
  expect_red "an error envelope spelled as in ${lines[0]%%(*}" "src/p.zig:$at \[error-body-literal\]"
done

# The hunter's 26 probes: 16 spell an envelope, 10 are near misses. A near miss may trip another rule, so each is judged
# by this rule's own tag.
while IFS= read -r line; do
  case "$line" in ''|'#'*) continue ;; esac
  IFS='|' read -r -a parts <<< "$line"
  tree
  printf '%s\n' "${parts[@]:2}" > "$TMP/t/src/p.zig"
  lint
  if grep -q '\[error-body-literal\]' "$TMP/out"; then got=R; else got=G; fi
  [ "$got" = "${parts[0]}" ] || fail "probe ${parts[1]} is ${parts[0]} and the lint says $got"
done < tests/guards/error_body_probes.txt

tree
printf '%s\n' 'fn g(m: []const u8, n: u32) !void {' '    _ = try std.fmt.allocPrint(alloc, ",\"{s}\":{d}", .{ "error", n });' \
  '    _ = .{ .ok = true, .@"error" = m };' '    _ = parsed.value.@"error".message;' '    _ = "{\"errors\": [], \"type\": \"error_rate\"}";' \
  '    _ = "a" ++ ",\"error\":null";' '    _ = std.mem.eql(u8, kind, "error");' '}' > "$TMP/t/src/p.zig"
expect_green "an error field after another, a parsed error read, other keys and values, and a plain \"error\" string"

tree
printf '%s\n' 'fn f(s: *S) !void {' '    try send(s, "{\"error\":\"x\"}");' '}' > "$TMP/t/src/http.zig"
printf '%s\n' 'fn g() []const u8 {' '    return ",\"error\":null";' '}' 'test "t" { try expect(body, "{\"error\":{\"message\":\"x\"}}"); }' > "$TMP/t/src/p.zig"
printf '%s\n' 'fn h() []const u8 {' '    return "{\"error\":{\"message\":\"x\"}}";' '}' > "$TMP/t/src/p_test.zig"
expect_green "the sender's own file, an error field, a test's expected body and a test file"

tree
printf '%s\n' 'fn f(m: []const u8) !void {' '    const e = http.ErrorEnvelope.of("400 Bad Request", types, m, null);' '    _ = e;' '}' \
  'fn g(e: http.ErrorEnvelope) ErrorEnvelope {' '    return e;' '}' 'fn h() !ErrorEnvelope {' '    return ErrorEnvelope.refusal(400, "x", "y");' '}' > "$TMP/t/src/p.zig"
expect_green "an envelope made by its constructors, taken as a parameter, and returned by a fn"

# rule std-xxhash3
tree
printf '%s\n' 'const std = @import("std");' 'pub fn f(b: []const u8) u64 {' '    return std.hash.XxHash3.hash(0, b);' '}' > "$TMP/t/src/p.zig"
expect_red "the standard library's XxHash3" "src/p.zig:3:21 \[std-xxhash3\] -: std.hash.XxHash3"

tree
printf '%s\n' 'const std = @import("std");' 'const XxHash3 = struct {};' 'pub fn f(b: []const u8) u64 {' '    _ = XxHash3;' '    return std.hash.Wyhash.hash(0, b);' '}' > "$TMP/t/src/p.zig"
expect_green "another hash and a local type of the same name"

# rule tag-lead-named
tree
printf '%s\n' 'const reply_tags = @import("reply_tags.zig");' 'pub fn f(t: []const u8) bool {' '    return std.mem.startsWith(u8, t, reply_tags.tag_lead);' '}' > "$TMP/t/src/p.zig"
expect_red "a file naming the tag lead" "src/p.zig:3:49 \[tag-lead-named\] -: tag_lead"

tree
printf '%s\n' 'pub const tag_lead = "x";' 'pub fn f() []const u8 {' '    return tag_lead;' '}' > "$TMP/t/src/reply_tags.zig"
printf '%s\n' 'const reply_tags = @import("reply_tags.zig");' 'pub fn g(a: []const u8) !?[]u8 {' '    return reply_tags.withoutLead(undefined, a);' '}' > "$TMP/t/src/p.zig"
expect_green "reply_tags naming the lead and a file that takes it off through withoutLead"

# rule folder-bytes-compare
tree
printf '%s\n' 'const std = @import("std");' 'fn same(a: []const u8, path: []const u8) bool {' '    return std.mem.eql(u8, std.mem.trimEnd(u8, a, "/"), path);' '}' > "$TMP/t/src/model_registry.zig"
expect_red "a registry comparison of a folder's path bytes" "src/model_registry.zig:3:20 \[folder-bytes-compare\] same: std.mem.eql over 'path'"

tree
printf '%s\n' 'const std = @import("std");' 'fn same(a: []const u8, b: []const u8, path: []const u8) bool {' '    _ = path;' '    return std.mem.eql(u8, a, b);' '}' > "$TMP/t/src/model_registry.zig"
printf '%s\n' 'const std = @import("std");' 'fn same(path: []const u8) bool {' '    return std.mem.eql(u8, path, "/");' '}' > "$TMP/t/src/other.zig"
expect_green "a comparison of other bytes, and a path comparison outside the registry and downloads"

# rule undefined-nested-write
tree
printf '%s\n' 'const Cfg = struct { a: u32 = 0, b: u32 = 0 };' 'const T = struct { config: Cfg, n: u32 };' \
  'test "nested write" {' '    var t: T = undefined;' '    t.n = 1;' '    t.config.a = 2;' '    t.config.b = 3;' '}' > "$TMP/t/src/p.zig"
expect_red "a field written into the nested struct of an undefined local" "src/p.zig:6:5 \[undefined-nested-write\] nested_write: 't.config' is written field by field into an undefined 't'"

tree
printf '%s\n' 'const Cfg = struct { a: u32 = 0 };' 'const T = struct { config: Cfg, n: u32 };' 'fn init(t: *T) void { t.* = undefined; }' \
  'test "near misses" {' '    var whole: T = undefined;' '    whole.config = .{};' '    whole.config.a = 1;' \
  '    var all: T = undefined;' '    all = .{ .config = .{}, .n = 0 };' '    all.config.a = 1;' \
  '    var flat: T = undefined;' '    flat.n = 1;' '    var typed = T{ .config = .{}, .n = 0 };' '    typed.config.a = 1;' \
  '    var method: T = undefined;' '    method.reset();' '    method.config.a = 1;' \
  '    var in_fn: T = undefined;' '    _ = &in_fn;' '}' \
  'fn notATest() void {' '    var t: T = undefined;' '    t.config.a = 1;' '}' > "$TMP/t/src/p.zig"
expect_green "a whole assignment first, a flat write, an initialized local, a method call and a write outside a test"

# rule undefined-partial-pass
tree
printf '%s\n' 'const Row = struct { a: ?u32, b: u32, c: u32 };' 'fn use(s: []Row) void { _ = s; }' \
  'test "partial" {' '    var dummy: [2]Row = undefined;' '    dummy[0].a = null;' '    dummy[1].a = null;' '    use(&dummy);' '}' > "$TMP/t/src/p.zig"
expect_red "an array of structs undefined with one field written per element, then passed" "src/p.zig:7:5 \[undefined-partial-pass\] partial: 'dummy' is declared undefined and only 1 of its fields"

tree
printf '%s\n' 'const Row = struct { a: ?u32, b: u32 };' 'const Opaque = struct { a: u32 };' 'fn use(s: []Row) void { _ = s; }' 'fn reset(s: []Row) void { _ = s; }' \
  'test "near misses" {' \
  '    var zeroed = std.mem.zeroes([2]Row);' '    zeroed[0].a = null;' '    use(&zeroed);' \
  '    var every: [2]Row = undefined;' '    every[0].a = null;' '    every[0].b = 1;' '    use(&every);' \
  '    var cleared: [2]Row = undefined;' '    @memset(&cleared, .{ .a = null, .b = 0 });' '    cleared[0].a = null;' '    use(&cleared);' \
  '    var whole: [2]Row = undefined;' '    whole[0] = .{ .a = null, .b = 0 };' '    whole[0].a = null;' '    use(&whole);' \
  '    var unpassed: [2]Row = undefined;' '    unpassed[0].a = null;' '    _ = &unpassed;' \
  '    var late: [2]Row = undefined;' '    use(&late);' '    late[0].a = null;' \
  '    var plain: Row = undefined;' '    plain.a = null;' '    use((&plain)[0..1]);' \
  '    var unknown: [2]Elsewhere = undefined;' '    _ = &unknown;' '}' > "$TMP/t/src/p.zig"
expect_green "a zeroed array, every field written, a memset, a whole element, no pass, a pass first and a plain struct local"

# rule mlx-extern
tree
printf '%s\n' 'fn f() void {' '    const c = struct {' '        extern "c" fn mlx_matmul(a: u32) c_int;' '    };' '    _ = c;' '}' > "$TMP/t/src/p.zig"
expect_red "an extern fn of mlx-c beside its user" "src/p.zig:3:[0-9]* \[mlx-extern\] mlx_matmul: extern fn 'mlx_matmul': declare it in src/mlx.zig"

tree
printf '%s\n' 'extern "c" fn _mlx_array_is_available(res: *bool) c_int;' > "$TMP/t/src/p.zig"
expect_red "an extern fn of mlx-c with the private prefix" "\[mlx-extern\] _mlx_array_is_available:"

tree
printf '%s\n' 'extern "c" var mlx_flag: c_int;' > "$TMP/t/src/p.zig"
expect_red "an extern var of mlx-c" "\[mlx-extern\] mlx_flag: extern var"

tree
printf '%s\n' 'const F = fn () callconv(.c) c_int;' 'fn f() *const F {' '    return @extern(*const F, .{ .name = "mlx_eval" });' '}' > "$TMP/t/src/p.zig"
expect_red "an @extern of an mlx-c name" "src/p.zig:3:[0-9]* \[mlx-extern\] mlx_eval: @extern of 'mlx_eval'"

tree
printf '%s\n' 'extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;' 'fn mlx_helper() void {}' \
  'const Fn = fn () callconv(.c) c_int;' 'fn g() *const Fn { return @extern(*const Fn, .{ .name = "sysctlbyname" }); }' \
  'const label = "mlx_eval";' 'pub fn h() void { _ = label; mlx_helper(); }' > "$TMP/t/src/p.zig"
printf '%s\n' 'extern "c" fn mlx_array_new() u32;' 'extern "c" var mlx_flag: c_int;' > "$TMP/t/src/mlx.zig"
expect_green "another extern, a Zig fn named mlx_, a string and the seam itself"

tree
printf '%s\n' 'extern "c" fn mlx_array_new() u32;' > "$TMP/t/src/p.zig"
echo 'mlx-extern src/p.zig:mlx_array_new reaches a symbol mlx.zig cannot name' > "$TMP/t/allow"
expect_green "an allowlisted mlx-c extern"

# rule errdefer-handover
tree
printf '%s\n' 'const A = struct { ctx: ?*u8 = null };' 'fn mlx_array_free(a: A) c_int { _ = a; return 0; }' 'const Next = struct { array: A, fn landed(_: Next) !void {} };' \
  'fn write(up: *A) !Next { return .{ .array = up.* }; }' 'fn put(buf: *A) !void {' '    var up: A = .{};' '    errdefer _ = mlx_array_free(up);' \
  '    const next = try write(&up);' '    buf.* = next.array;' '    try next.landed();' '}' > "$TMP/t/src/p.zig"
expect_red "a handle written through its address and stored before a try" "src/p.zig:10:5 \[errdefer-handover\] put: 'up' went to its owner on line 9, and the errdefer on line 7"

tree
printf '%s\n' 'const A = struct { ctx: ?*u8 = null };' 'fn mlx_array_free(a: A) c_int { _ = a; return 0; }' 'const InPlace = struct { array: A, fn adopt(a: A) InPlace { return .{ .array = a }; } };' \
  'fn make(z: *A) !void { _ = z; }' 'fn eval(a: A) !void { _ = a; }' 'fn mark(slot: *InPlace) !void {' '    var zeros: A = .{};' '    errdefer _ = mlx_array_free(zeros);' \
  '    try make(&zeros);' '    slot.* = InPlace.adopt(zeros);' '    try eval(slot.array);' '}' > "$TMP/t/src/p.zig"
expect_red "a handle an owner adopts before a try" "\[errdefer-handover\] mark: 'zeros' went to its owner"

tree
printf '%s\n' 'const A = struct { ctx: ?*u8 = null };' 'fn mlx_array_free(a: A) c_int { _ = a; return 0; }' 'const Next = struct { array: A, fn landed(_: Next) !void {} };' \
  'fn write(up: *A) !Next { return .{ .array = up.* }; }' 'fn put(buf: *A) !void {' '    const next = blk: {' '        var up: A = .{};' '        errdefer _ = mlx_array_free(up);' \
  '        break :blk try write(&up);' '    };' '    buf.* = next.array;' '    try next.landed();' '}' > "$TMP/t/src/p.zig"
expect_green "an errdefer whose block ends before the store"

tree
printf '%s\n' 'const A = struct { ctx: ?*u8 = null };' 'fn mlx_array_free(a: A) c_int { _ = a; return 0; }' 'fn more() !void {}' 'const S = struct { last: A = .{} };' \
  'fn keep(self: *S, made: A) !void {' '    var h = made;' '    errdefer _ = mlx_array_free(h);' '    self.last = h;' '    h = .{};' '    try more();' '}' > "$TMP/t/src/p.zig"
expect_green "a handle set again after its store"

tree
printf '%s\n' 'const A = struct { ctx: ?*u8 = null };' 'fn mlx_array_free(a: A) c_int { _ = a; return 0; }' 'fn add(a: A) !A { return a; }' 'fn mean(a: A) !A { return a; }' \
  'fn acc(slot: *A, g: A, first: bool) !void {' '    errdefer _ = mlx_array_free(g);' '    if (first) {' '        slot.* = g;' '    } else {' '        slot.* = try mean(g);' \
  '        _ = try add(g);' '    }' '}' > "$TMP/t/src/p.zig"
expect_green "a try in the branch beside the store, and a new array made from the handle"

tree
printf '%s\n' 'const A = struct { ctx: ?*u8 = null, n: u32 = 0 };' 'fn mlx_array_free(a: A) c_int { _ = a; return 0; }' 'fn mlx_fill(a: *A) c_int { _ = a; return 0; }' 'fn more() !u32 { return 1; }' 'const S = struct { last: A = .{}, n: u32 = 0, code: c_int = 0, slots: [2]A = .{ .{}, .{} } };' \
  'fn read(self: *S, h: A) !void {' '    errdefer _ = mlx_array_free(h);' '    self.n = h.n;' '    _ = try more();' '}' \
  'fn status(self: *S, made: A) !void {' '    var h = made;' '    errdefer _ = mlx_array_free(h);' '    const rc = mlx_fill(&h);' '    self.code = rc;' '    _ = try more();' '}' \
  'fn local(h: A) !S {' '    errdefer _ = mlx_array_free(h);' '    var out: S = .{};' '    out.last = h;' '    _ = try more();' '    return out;' '}' \
  'fn prong(self: *S, h: A, k: u8) !void {' '    errdefer _ = mlx_array_free(h);' '    switch (k) {' '        0 => {' '            self.last = h;' '        },' '        1 => _ = try more(),' '        else => {},' '    }' '}' \
  'fn early(self: *S, h: A, c: bool) !void {' '    errdefer _ = mlx_array_free(h);' '    if (c) {' '        self.last = h;' '        return;' '    }' '    _ = try more();' '}' \
  'fn counted(slots: []A, h: A) !void {' '    errdefer _ = mlx_array_free(h);' '    slots[0] = h;' '    _ = try more();' '}' > "$TMP/t/src/p.zig"
expect_green "a field read from the handle, a status code, a local value, a sibling prong, a branch that returns and an element store"

tree
printf '%s\n' 'const A = struct { ctx: ?*u8 = null, n: u32 = 0 };' 'fn mlx_array_free(a: A) c_int { _ = a; return 0; }' 'fn mlx_fill(a: *A) c_int { _ = a; return 0; }' 'fn more() !u32 { return 1; }' 'const S = struct { last: A = .{}, n: u32 = 0, code: c_int = 0, slots: [2]A = .{ .{}, .{} } };' \
  'fn f(self: *S, made: A, c: bool) !void {' '    const h = made;' '    errdefer _ = mlx_array_free(h);' '    if (c) self.last = h;' '    _ = try more();' '}' > "$TMP/t/src/p.zig"
expect_red "a store a one-line if guards" "src/p.zig:10:9 \[errdefer-handover\] f: 'h' went to its owner on line 9"

tree
printf '%s\n' 'const A = struct { ctx: ?*u8 = null, n: u32 = 0 };' 'fn mlx_array_free(a: A) c_int { _ = a; return 0; }' 'fn mlx_fill(a: *A) c_int { _ = a; return 0; }' 'fn more() !u32 { return 1; }' 'const S = struct { last: A = .{}, n: u32 = 0, code: c_int = 0, slots: [2]A = .{ .{}, .{} } };' \
  'fn f(self: *S, made: A) !void {' '    const h = made;' '    errdefer _ = mlx_array_free(h);' '    self.last = h;' '    if (self.n == 0) return error.Empty;' '}' > "$TMP/t/src/p.zig"
expect_red "a store and a return of an error" "src/p.zig:10:22 \[errdefer-handover\] f: 'h' went to its owner on line 9"

tree
printf '%s\n' 'const A = struct { ctx: ?*u8 = null, n: u32 = 0 };' 'fn mlx_array_free(a: A) c_int { _ = a; return 0; }' 'fn mlx_fill(a: *A) c_int { _ = a; return 0; }' 'fn more() !u32 { return 1; }' 'const S = struct { last: A = .{}, n: u32 = 0, code: c_int = 0, slots: [2]A = .{ .{}, .{} } };' \
  'fn f(self: *S, made: A) !void {' '    const h = made;' '    errdefer _ = mlx_array_free(h);' '    self.last = h;' '    self.n = more() catch |e| return e;' '}' > "$TMP/t/src/p.zig"
expect_red "a store and a catch that returns its error" "src/p.zig:10:31 \[errdefer-handover\] f: 'h' went to its owner on line 9"

# rule double-free
tree
printf '%s\n' 'fn free(x: u32) void { _ = x; }' 'fn work(x: u32) !u32 { return x; }' 'fn f(fold: bool) !u32 {' '    const y: u32 = 1;' \
  '    errdefer free(y);' '    if (fold) return y;' '    defer free(y);' '    return work(y);' '}' > "$TMP/t/src/p.zig"
expect_red "a handle freed by an errdefer and a later defer" "src/p.zig:7:5 \[double-free\] f: 'y' is freed by the errdefer on line 5 and by this defer"

tree
printf '%s\n' 'fn free(x: u32) void { _ = x; }' 'fn join(p: []u32) !void { _ = p; }' 'fn v(parts: []u32) !void {' '    var built: usize = 0;' \
  '    errdefer for (parts[0..built]) |p| free(p);' '    built = parts.len;' '    defer for (parts) |p| free(p);' '    try join(parts);' '}' > "$TMP/t/src/p.zig"
expect_red "a slice freed by an errdefer loop and a later defer loop" "src/p.zig:7:5 \[double-free\] v: 'parts' is freed by the errdefer on line 5 and by this defer"

tree
printf '%s\n' 'const m = struct { fn free(x: u32) u32 { return x; } };' 'test "two frees" {' '    const y: u32 = 1;' \
  '    errdefer _ = m.free(y);' '    {' '        defer _ = m.free(y);' '    }' '}' > "$TMP/t/src/p.zig"
expect_red "the same call through a namespace, discarded, in a nested block" "\[double-free\] two_frees: 'y' is freed"

tree
printf '%s\n' 'fn free(x: u32) void { _ = x; }' 'fn other(x: u32) void { _ = x; }' 'fn g() !void {' '    const a: u32 = 1;' '    const b: u32 = 2;' \
  '    errdefer free(a);' '    defer free(b);' '    defer other(a);' '    {' '        const c: u32 = 3;' '        errdefer free(c);' '    }' \
  '    const c: u32 = 4;' '    defer free(c);' '}' 'fn h() void {' '    const a: u32 = 1;' '    defer free(a);' '}' > "$TMP/t/src/p.zig"
expect_green "another name, another call, a defer after the errdefer's block closed, and another fn"

# rule engine-hold-end
tree
mkdir -p "$TMP/t/src/arch" "$TMP/t/src/tensor"
printf '%s\n' 'const mlx = struct { const engine = struct { fn hold() void {} fn unhold() void {} }; };' \
  'fn load() void {' '    mlx.engine.hold();' '    errdefer mlx.engine.unhold();' '}' > "$TMP/t/src/p.zig"
expect_red "a hold ended by hand" "src/p.zig:4:18 \[engine-hold-end\] load: 'engine.unhold' ends a hold by hand"

tree
mkdir -p "$TMP/t/src/arch" "$TMP/t/src/tensor"
printf '%s\n' 'const mlx = struct { const engine = struct { fn unhold() void {} }; };' 'pub fn engineHoldEnd() void {' '    mlx.engine.unhold();' '}' > "$TMP/t/src/arch/handle.zig"
printf '%s\n' 'const engine = struct { pub fn unhold() void {} };' 'fn turnEnd() void {' '    engine.unhold();' '}' > "$TMP/t/src/tensor/route.zig"
printf '%s\n' 'const mlx = struct { const engine = struct { fn unhold() void {} }; };' 'pub fn engineHoldEnd() void {' '    mlx.engine.unhold();' '}' > "$TMP/t/src/p.zig"
expect_red "the owner's name in another file" "src/p.zig:3:9 \[engine-hold-end\] engineHoldEnd"
rm "$TMP/t/src/p.zig"
expect_green "the owner and the engine's own files"

# rule scope-state
tree
printf '%s\n' 'const mlx = struct { const engine = struct { var active: bool = false; var enabled: bool = false; }; };' \
  'fn forward() void {' '    const was = mlx.engine.active;' '    mlx.engine.active = true;' '    mlx.engine.active = was;' '}' > "$TMP/t/src/p.zig"
expect_red "the engine's side written by hand around a forward" "src/p.zig:4:9 \[scope-state\] forward: 'engine.active' is written by hand"

tree
printf '%s\n' 'const mlx = struct { const engine = struct { var active: bool = false; var enabled: bool = false; }; };' \
  'fn load() void {' '    mlx.engine.enabled = true;' '}' 'test "leaves the side on" {' '    mlx.engine.active = false;' '}' > "$TMP/t/src/p.zig"
expect_red "the engine turned on by hand outside a test" "\[scope-state\] load: 'engine.enabled' is written by hand"
expect_red "the engine's side written by hand in a test" "\[scope-state\] leaves_the_side_on: 'engine.active' is written by hand"

tree
printf '%s\n' 'const mlx = struct { const engine = struct { var active: bool = false; var enabled: bool = false; }; };' \
  'fn reads() bool {' '    return mlx.engine.active == mlx.engine.enabled;' '}' 'test "turns the engine on for its span" {' \
  '    const was = mlx.engine.enabled;' '    mlx.engine.enabled = true;' '    defer mlx.engine.enabled = was;' '}' > "$TMP/t/src/p.zig"
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const engine = struct { var active: bool = false; };' 'pub fn makers(own: bool) void {' '    engine.active = own;' '}' > "$TMP/t/src/tensor/route.zig"
expect_green "a read, a test that turns the engine on, and the owner's own file"

# rule template-runtime-safety
tree
mkdir -p "$TMP/t/src/template"
printf '%s\n' 'fn lex(s: []const u8) usize {' '    return s.len;' '}' > "$TMP/t/src/template/p.zig"
expect_red "a template fn without runtime safety" "src/template/p.zig:1:4 \[template-runtime-safety\] lex: fn 'lex' does not start with @setRuntimeSafety(true)"

tree
mkdir -p "$TMP/t/src/template"
printf '%s\n' 'fn f(s: []const u8) usize {' '    const n = s.len;' '    @setRuntimeSafety(true);' '    return n;' '}' \
  'fn g() void {' '    @setRuntimeSafety(false);' '}' 'const S = struct {' '    fn h() void {' '        @setRuntimeSafety(true);' \
  '        const inner = struct {' '            fn k() void {}' '        };' '        _ = inner;' '    }' '};' > "$TMP/t/src/template/p.zig"
expect_red "safety set late" "\[template-runtime-safety\] f:"
expect_red "safety turned off" "\[template-runtime-safety\] g:"
expect_red "a fn nested in a struct inside a fn" "\[template-runtime-safety\] k:"

tree
mkdir -p "$TMP/t/src/template"
printf '%s\n' 'fn f(s: []const u8) usize {' '    @setRuntimeSafety(true);' '    {' '        @setRuntimeSafety(false);' '        return s.len;' '    }' '}' \
  'comptime {' '    @setRuntimeSafety(false);' '}' > "$TMP/t/src/template/p.zig"
expect_red "safety turned off in a nested block" "src/template/p.zig:4:9 \[template-runtime-safety\] f: @setRuntimeSafety(false) under src/template/"
expect_red "safety turned off outside any fn" "\[template-runtime-safety\] -: @setRuntimeSafety(false)"

tree
mkdir -p "$TMP/t/src/template"
printf '%s\n' 'fn f(s: []const u8) usize {' '    @setRuntimeSafety(true);' '    return s.len;' '}' \
  'extern "c" fn time(t: ?*c_long) c_long;' 'test "t" { _ = f("x"); }' > "$TMP/t/src/template/p.zig"
printf '%s\n' 'fn outside() void {}' > "$TMP/t/src/p.zig"
expect_green "a safe fn, an extern, a test and a fn outside src/template/"

# rule template-unchecked-utf8
tree
mkdir -p "$TMP/t/src/template"
printf '%s\n' 'const std = @import("std");' 'fn f(s: []const u8) usize {' '    var it = std.unicode.Utf8View.initUnchecked(s).iterator();' '    var n: usize = 0;' '    while (it.nextCodepointSlice()) |_| n += 1;' '    return n;' '}' 'test "t" { _ = std.unicode.Utf8View.initUnchecked("x"); }' > "$TMP/t/src/template/p.zig"
expect_red "an unchecked UTF-8 view under src/template/" "src/template/p.zig:3:35 \[template-unchecked-utf8\] f: Utf8View.initUnchecked under src/template/"

tree
printf '%s\n' 'const std = @import("std");' 'fn f(s: []const u8) void { _ = std.unicode.Utf8View.initUnchecked(s); }' > "$TMP/t/src/p.zig"
expect_green "an unchecked UTF-8 view outside src/template/"

# rule utf8-decode-raw
tree
printf '%s\n' 'const std = @import("std");' 'fn f(s: []const u8) u21 {' '    return std.unicode.utf8Decode(s) catch 0;' '}' > "$TMP/t/src/p.zig"
expect_red "a raw utf8Decode on a slice" "src/p.zig:3:24 \[utf8-decode-raw\] f: std.unicode.utf8Decode: decode with utf8_seq.decode"

tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'const std = @import("std");' 'pub fn decode(s: []const u8) ?u21 {' '    return std.unicode.utf8Decode(s) catch null;' '}' > "$TMP/t/src/text/utf8_seq.zig"
printf '%s\n' 'const std = @import("std");' 'fn f(s: []const u8) usize {' '    return std.unicode.utf8ByteSequenceLength(s[0]) catch 1;' '}' > "$TMP/t/src/p.zig"
expect_green "text/utf8_seq.zig itself, and utf8ByteSequenceLength elsewhere"

# rule refusing-eager
tree
printf '%s\n' 'const core = @import("core.zig");' 'fn f(g: ?usize) core.Error!usize {' '    const negative = core.refusing("a negative width", error.TensorUnsupported);' \
  '    return g orelse negative;' '}' > "$TMP/t/src/p.zig"
expect_red "a refusal reason bound before any refusal" "src/p.zig:3:27 \[refusing-eager\] f: core.refusing bound to 'negative' before it refuses"

tree
printf '%s\n' 'const core = @import("core.zig");' 'fn f(g: ?usize) core.Error!usize {' '    return g orelse core.refusing("a negative width", error.TensorUnsupported);' \
  '}' 'pub fn refusing(comptime why: []const u8, e: core.Error) core.Error {' '    _ = why;' '    return e;' '}' > "$TMP/t/src/p.zig"
expect_green "a refusal reason given where it refuses, and refusing's own definition"

# rule refusal-unnamed
tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const core = @import("core.zig");' 'fn f(n: usize) core.Error!usize {' '    if (n == 0) return error.TensorUnsupported;' '    return n;' '}' > "$TMP/t/src/tensor/p.zig"
expect_red "an engine refusal with no reason" "src/tensor/p.zig:3:24 \[refusal-unnamed\] f: error.TensorUnsupported refused with no reason: give one through core.refusing"

tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const core = @import("core.zig");' 'fn f(n: usize) core.Error!usize {' '    if (n == 0) return error.TensorDtype;' '    return n;' '}' > "$TMP/t/src/tensor/p.zig"
expect_red "a dtype refusal with no reason" "src/tensor/p.zig:3:24 \[refusal-unnamed\] f: error.TensorDtype refused with no reason: give one through core.refusing"

tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const core = @import("core.zig");' 'fn f(n: usize) core.Error!usize {' '    if (n == 0) return core.refusing("an empty tensor", error.TensorUnsupported);' \
  '    return n;' '}' 'fn g(e: core.Error) bool {' '    return switch (e) {' '        error.TensorUnsupported => true,' '        else => e == error.TensorUnsupported,' '    };' '}' > "$TMP/t/src/tensor/p.zig"
printf '%s\n' 'fn h(n: usize) !usize {' '    if (n == 0) return error.TensorUnsupported;' '    return n;' '}' > "$TMP/t/src/q.zig"
expect_green "a refusal with its reason, a prong or comparison, and a file outside src/tensor/"

# rule disk-read-stream
tree
printf '%s\n' 'fn load() void {' '    const cpu = mlx.mlx_default_cpu_stream_new();' '    _ = cpu;' '}' > "$TMP/t/src/kv_disk_cache.zig"
expect_red "a disk-tier read on its own CPU stream" "src/kv_disk_cache.zig:2:21 \[disk-read-stream\] load: a CPU stream of its own in the disk tier"

tree
printf '%s\n' 'fn reading() void {' '    _ = mlx.mlx_default_cpu_stream_new();' '}' 'test "t" {' '    _ = mlx.mlx_default_cpu_stream_new();' '}' > "$TMP/t/src/kv_disk_cache.zig"
printf '%s\n' 'fn other() void {' '    _ = mlx.mlx_default_cpu_stream_new();' '}' > "$TMP/t/src/model.zig"
expect_green "reading itself, a test, and a file outside the disk tier"

# rule cache-gpu-stream
tree
printf '%s\n' 'fn restore(e: *E) !void {' '    try patch(mlx.gpuStream(), e);' '}' > "$TMP/t/src/ssm_cache.zig"
expect_red "MLX's stream in the SSM cache" "src/ssm_cache.zig:2:19 \[cache-gpu-stream\] restore: MLX's stream in the cache"

tree
printf '%s\n' 'fn arraysStream(self: *const C) mlx.mlx_stream {' '    return self.arrays_on orelse mlx.gpuStream();' '}' \
  'fn seed() void {' '    _ = mlx.gpuStream();' '}' 'test "t" {' '    seed();' '    _ = mlx.gpuStream();' '}' > "$TMP/t/src/prefix_cache.zig"
printf '%s\n' 'fn other() void {' '    _ = mlx.gpuStream();' '}' > "$TMP/t/src/model.zig"
expect_green "arraysStream's fallback, a test and a fn only tests reach, and a file outside the caches"

# rule in-place-write
tree
printf '%s\n' 'fn put(buf: *A, x: A, s: S) !void {' '    var up = mlx.mlx_array_new();' '    try mlx.check(mlx.mlx_slice_update(&up, buf.*, x, &a, 2, &b, 2, &c, 2, s));' '    buf.* = up;' '}' > "$TMP/t/src/p.zig"
expect_red "a write into a buffer another fn made" "src/p.zig:3:23 \[in-place-write\] put: an in-place write outside mlx_pages"

tree
printf '%s\n' 'fn mine(a: A) InPlace {' '    return InPlace{ .array = a };' '}' > "$TMP/t/src/p.zig"
expect_red "an InPlace literal outside mlx_pages" "src/p.zig:2:12 \[in-place-write\] mine: an InPlace built outside mlx_pages"

tree
printf '%s\n' 'fn mine(a: A) Holder {' '    return .{ .array = a, .capacity_bytes = 0 };' '}' > "$TMP/t/src/p.zig"
expect_red "a recorded capacity set outside mlx_pages" "src/p.zig:2:28 \[in-place-write\] mine: an InPlace built outside mlx_pages"

tree
printf '%s\n' 'fn grow(buf: *A, s: S) !void {' '    var z = mlx.mlx_array_new();' '    try mlx.check(mlx.mlx_zeros(&z, &shape, 2, dt, s));' '    try mlx.check(mlx.mlx_slice_update(&up, z, buf.*, &a, 2, &b, 2, &c, 2, s));' '}' > "$TMP/t/src/p.zig"
expect_red "a buffer made by mlx_zeros and written in the same fn" "src/p.zig:4:23 \[in-place-write\] grow: an in-place write outside mlx_pages"

tree
printf '%s\n' 'fn ring(sc: *Sc, row: A) !A {' '    var r = try sc.zeros(&.{ 8, 512 }, dt);' '    r = try sc.res(mlx.mlx_slice_update(&up, r, row, &a, 2, &b, 2, &c, 2, sc.s), &up);' '}' > "$TMP/t/src/p.zig"
expect_red "a scope's slice_update" "\[in-place-write\] ring: an in-place write outside mlx_pages"

tree
printf '%s\n' 'const write = mlx.mlx_slice_update;' > "$TMP/t/src/p.zig"
expect_red "the call taken as a value outside any fn" "src/p.zig:1:19 \[in-place-write\] -: an in-place write outside mlx_pages"

tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'fn fill(z: A, s: S) !void {' '    try mlx.check(mlx.mlx_slice_update(&up, z, x, &a, 2, &b, 2, &c, 2, s));' '}' \
  'test "t" {' '    try mlx.check(mlx.mlx_slice_update(&up, z, x, &a, 2, &b, 2, &c, 2, s));' '}' > "$TMP/t/src/mlx_pages.zig"
printf '%s\n' 'pub fn mlx_slice_update(res: *A) c_int {' '    return 0;' '}' > "$TMP/t/src/tensor/route.zig"
printf '%s\n' 'pub const mlx_slice_update = routed("mlx_slice_update", fn () c_int);' > "$TMP/t/src/mlx.zig"
printf '%s\n' 'fn pad() void {}' 'fn seed(z: A, s: S) !void {' '    try mlx.check(mlx.mlx_slice_update(&up, z, x, &a, 2, &b, 2, &c, 2, s));' '}' 'test "t" {' '    try seed(z, s);' \
  '    try mlx.check(mlx.mlx_slice_update(&up, z, x, &a, 2, &b, 2, &c, 2, s));' '}' > "$TMP/t/src/p.zig"
printf '%s\n' 'fn f(z: A, s: S) !void {' '    try mlx.check(mlx.mlx_slice_update(&up, z, x, &a, 2, &b, 2, &c, 2, s));' '}' > "$TMP/t/src/kv_test.zig"
printf '%s\n' 'test "t" {' '    const Run = struct {' '        fn f(z: A, s: S) !void {' '            try mlx.check(mlx.mlx_slice_update(&up, z, x, &a, 2, &b, 2, &c, 2, s));' '        }' '    }.f;' '    _ = Run;' '}' > "$TMP/t/src/r.zig"
printf '%s\n' 'fn put(buf: *Buf, x: A, s: S) !void {' '    buf.* = try buf.write(&up, x, &a, &b, s);' '    return Buf.adopt(x, .paged).array;' '}' \
  'fn made(s: S) !mlx_pages.InPlace {' '    return try mlx_pages.inPlaceBuffer(&shape, dt, s);' '}' 'fn two(a: *Buf) [2]*mlx_pages.InPlace {' '    return [_]*mlx_pages.InPlace{ &a.x, &a.y };' '}' > "$TMP/t/src/q.zig"
expect_green "mlx_pages, the binding, the engine, a test, a fn only tests reach, a _test file, a fn a test declares, a call of write and adopt, a return type and an array of the type"

# rule cache-room
tree
printf '%s\n' 'fn grow(s: S) !void {' '    mlx.engine.roomFor(&shape, dt);' '    buf = try mlx_pages.inPlaceBuffer(&shape, dt, s);' '}' > "$TMP/t/src/kv_cache.zig"
expect_red "the engine's room taken beside a constructor" "src/kv_cache.zig:2:16 \[cache-room\] grow: the engine's room taken outside mlx_pages"

tree
printf '%s\n' 'fn zeros(s: S) !A {' '    mlx.engine.roomFor(&shape, dt);' '}' > "$TMP/t/src/mlx_pages.zig"
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'pub fn roomFor(dims: []const c_int) void {' '    room(dims);' '}' 'fn other() void {' '    roomFor(&shape);' '}' > "$TMP/t/src/tensor/route.zig"
printf '%s\n' 'test "t" {' '    mlx.engine.roomFor(&shape, dt);' '}' > "$TMP/t/src/p.zig"
expect_green "mlx_pages, the engine itself and a test"

# rule entry-checkout
tree
printf '%s\n' 'fn refuse(e: *Entry) void {' '    e.checkout = null;' '}' > "$TMP/t/src/scheduler.zig"
expect_red "an entry's checkout cleared outside the hot cache" "src/scheduler.zig:2:7 \[entry-checkout\] refuse: an entry's checkout written by hand"

tree
printf '%s\n' 'fn retake(e: *Entry) void {' '    if (e.checkout) |*c| c.slot = 1;' '}' 'fn redonate(e: *Entry) void {' '    e.checkout.?.donated = 4;' '}' > "$TMP/t/src/prefix_cache_evict.zig"
expect_red "a checkout written through a capture" "src/prefix_cache_evict.zig:2:11 \[entry-checkout\] retake"
expect_red "a checkout written through .?" "src/prefix_cache_evict.zig:5:7 \[entry-checkout\] redonate"

tree
printf '%s\n' 'fn beginCheckout(e: *Entry) void {' '    e.checkout = .{ .slot = 1, .kind = .whole };' '}' 'fn donateCheckout(e: *Entry) void {' '    if (e.checkout) |*c| c.donated = 4;' '}' \
  'fn endCheckout(e: *Entry) void {' '    e.checkout = null;' '}' 'fn held(e: *const Entry) bool {' '    return e.checkout != null and e.checkout.?.slot == 1;' '}' \
  'fn stub(e: *Entry) void {' '    e.checkout = null;' '}' 'test "t" {' '    stub(undefined);' '}' > "$TMP/t/src/prefix_cache_evict.zig"
printf '%s\n' 'test "t" {' '    e.checkout = null;' '}' > "$TMP/t/src/scheduler.zig"
expect_green "the hot cache's checkout calls, a read, a test and a fn only tests reach"

# rule cooler-side-query
tree
printf '%s\n' \
  'fn side(c: *const C) bool {' '    return c.cooler.ask == .none;' '}' \
  'fn local(c: *const C) bool {' '    const cooler = c.cooler;' '    return cooler.ask == .none;' '}' \
  'fn testSide(c: *const C) bool {' '    return c.cooler.for_test orelse false;' '}' \
  'fn stampAsk(c: *C) void {' '    c.cooler = .{ .ask = .flag };' '}' \
  'fn stampTest(c: *C) void {' '    c.cooler = .{ .for_test = true };' '}' \
  'fn ctor() CoolerPolicy {' '    return CoolerPolicy{ .ask = .setting };' '}' > "$TMP/t/src/p.zig"
expect_red "a side input read or initialized outside cooler_side" \
  "src/p.zig:2:21 \[cooler-side-query\] side: cooler.ask outside src/cooler_side.zig" \
  "src/p.zig:6:19 \[cooler-side-query\] local: cooler.ask outside src/cooler_side.zig" \
  "src/p.zig:9:21 \[cooler-side-query\] testSide: cooler.for_test outside src/cooler_side.zig" \
  "src/p.zig:12:20 \[cooler-side-query\] stampAsk: cooler.ask outside src/cooler_side.zig" \
  "src/p.zig:15:20 \[cooler-side-query\] stampTest: cooler.for_test outside src/cooler_side.zig" \
  "src/p.zig:18:27 \[cooler-side-query\] ctor: cooler.ask outside src/cooler_side.zig"

tree
printf '%s\n' 'fn side(c: *const C) bool {' '    return c.cooler.ask == .none;' '}' > "$TMP/t/src/cooler_side.zig"
printf '%s\n' \
  'fn other(o: *const Other, c: *const C) bool {' \
  '    return o.for_test or c.cooler.flag != null or c.cooler.setting_stray != null;' \
  '}' \
  'fn otherInit() Other {' '    return Other{ .for_test = true };' '}' \
  'test "t" {' '    c.cooler.for_test = true;' '    c.cooler = .{ .ask = .flag };' '}' > "$TMP/t/src/p.zig"
expect_green "cooler_side itself, unrelated for_test, non-side cooler fields, and a test"

# rule detached-global-read
tree
printf '%s\n' 'fn spawn() void {' '    const t = std.Thread.spawn(.{}, worker, .{}) catch return;' '    t.detach();' '}' 'fn worker() void {' '    const r = server_state.global_registry orelse return;' '    r.rescan();' '}' > "$TMP/t/src/p.zig"
expect_red "a detached thread's fn that reads the registry global" "src/p.zig:6:28 \[detached-global-read\] worker: server_state.global_registry read"

tree
printf '%s\n' 'fn spawn() void {' '    const t = std.Thread.spawn(.{}, worker, .{}) catch return;' '    t.join();' '}' 'fn worker() void {' '    _ = server_state.global_scheduler;' '}' > "$TMP/t/src/p.zig"
printf '%s\n' 'fn handler() void {' '    _ = server_state.global_scheduler;' '}' 'fn go() void {' '    t.detach();' '}' 'test "t" {' '    _ = server_state.global_registry;' '}' 'const F = struct { fn deinit() void { server_state.global_registry = null; } };' > "$TMP/t/src/q.zig"
printf '%s\n' 'detached-global-read src/q.zig:handler a connection thread the shutdown waits for' > "$TMP/t/allow"
expect_green "a joined thread, an allowlisted handler, a test and a fixture after it"

# A file of no token, and one whose first token is its test: the rule's scans start past token 0.
tree
: > "$TMP/t/src/p.zig"
printf '%s\n' '// A note and no code.' > "$TMP/t/src/q.zig"
expect_green "an empty file and a file of one comment"

tree
printf '%s\n' 'test "t" {' '    t.detach();' '}' 'fn worker() void {' '    _ = server_state.global_registry;' '}' > "$TMP/t/src/p.zig"
expect_green "a file that opens with the test that detaches"

# rule promise-active
tree
printf '%s\n' 'fn contextNow(c: *const C) u32 {' '    const active = gpu_mem.activeBytes();' '    return contextAt(c, active);' '}' > "$TMP/t/src/p.zig"
expect_red "a pinned context read off the raw active bytes" "src/p.zig:2:28 \[promise-active\] contextNow: the active bytes read raw"

tree
printf '%s\n' 'fn contextNow(c: *const C) u32 {' '    const active = gpu_mem.activeBytes();' '    return contextAt(ceilingOf(active), promisedActive(active));' '}' \
  'test "t" {' '    _ = gpu_mem.activeBytes();' '}' > "$TMP/t/src/p.zig"
printf '%s\n' 'pub fn activeBytes() usize {' '    return 0;' '}' 'fn floor() usize {' '    return activeBytes();' '}' > "$TMP/t/src/gpu_mem.zig"
expect_green "a reading through promisedActive, a test, and gpu_mem's own"

# rule ceiling-raw-read
tree
printf '%s\n' 'fn headroom(c: *const C) u64 {' '    return gpu_mem.getGpuWorkingSetLimit() - c.active;' '}' > "$TMP/t/src/p.zig"
expect_red "a headroom off the raw working set" "src/p.zig:2:20 \[ceiling-raw-read\] headroom: getGpuWorkingSetLimit read raw"

tree
printf '%s\n' 'fn warn() void {' '    log(launch_state.wiredMarginBytes());' '}' > "$TMP/t/src/p.zig"
expect_red "a text off the raw margin" "src/p.zig:2:22 \[ceiling-raw-read\] warn: wiredMarginBytes read raw"

tree
mkdir -p "$TMP/t/src/billing"
printf '%s\n' 'fn parse(v: u64) void {' '    server_state.wired_margin_flag_bytes = v;' '}' 'test "t" {' '    _ = gpu_mem.getGpuWorkingSetLimit();' '}' > "$TMP/t/src/p.zig"
printf '%s\n' 'fn declaredWiredLimit() ?u64 {' '    return wiredLimitBytes();' '}' 'fn ceilingNow() C {' '    return .{ .declared = declaredWiredLimit(), .margin = launch_state.wiredMarginBytes() };' '}' > "$TMP/t/src/bills_machine.zig"
printf '%s\n' 'fn declaredWiredLimit() ?u64 {' '    return wiredLimitBytes();' '}' 'fn ceilingNow() C {' '    return .{ .declared = declaredWiredLimit(), .margin = launch_state.wiredMarginBytes() };' '}' > "$TMP/t/src/billing/machine.zig"
printf '%s\n' 'pub fn getGpuWorkingSetLimit() u64 {' '    return mlx.maxRecommendedWorkingSet();' '}' > "$TMP/t/src/gpu_mem.zig"
expect_green "a margin write, a test, the Ceiling's own readers and gpu_mem's"

tree
mkdir -p "$TMP/t/src/billing"
printf '%s\n' 'fn helper() u64 {' '    return gpu_mem.getGpuWorkingSetLimit();' '}' > "$TMP/t/src/billing/machine.zig"
expect_red "non-owner helper in src/billing/machine.zig reading raw working set" "src/billing/machine.zig:2:20 \[ceiling-raw-read\] helper: getGpuWorkingSetLimit read raw"

# rule response-store-field
tree
printf '%s\n' 'fn take(store: *S, id: []const u8) void {' '    _ = store.by_id.fetchRemove(id);' '}' > "$TMP/t/src/p.zig"
expect_red "the Responses store's map outside its file" "src/p.zig:2:15 \[response-store-field\] take: by_id outside src/responses.zig: go through ResponseStore's methods"

tree
printf '%s\n' 'fn take(self: *S, id: []const u8) void {' '    _ = self.by_id.fetchRemove(id);' '    self.recency.remove(id);' '}' > "$TMP/t/src/responses.zig"
expect_green "the store's own file"

# rule engine-lifecycle
tree
printf '%s\n' 'fn load() void {' '    mlx.engine.hold();' '    mlx.engine.own_weights = true;' '}' > "$TMP/t/src/p.zig"
expect_red "a load's engine hold outside the shared seam" "src/p.zig:2:16 \[engine-lifecycle\] load: engine.hold outside the shared Cooler seam"

tree
mkdir -p "$TMP/t/src/arch"
printf '%s\n' 'fn load() void {' '    mlx.engine.hold();' '}' > "$TMP/t/src/arch/cooler.zig"
printf '%s\n' 'fn wrap() bool {' '    return mlx.engine.own_weights;' '}' 'test "t" {' '    mlx.engine.seal(true);' '}' > "$TMP/t/src/p.zig"
expect_green "the seam itself, a read of own_weights, and a test"

# rule random-draw-seam
tree
printf '%s\n' 'fn draw(o: *A, l: A, k: A, s: S) void {' '    _ = mlx.mlx_random_categorical(o, l, -1, k, s);' '}' > "$TMP/t/src/p.zig"
expect_red "a draw keyed outside the sampler" "src/p.zig:2:13 \[random-draw-seam\] draw: a categorical draw outside src/sampler.zig"

tree
printf '%s\n' 'fn draw(o: *A, l: A, k: A, s: S) void {' '    _ = mlx.mlx_random_categorical(o, l, -1, k, s);' '}' > "$TMP/t/src/sampler.zig"
printf '%s\n' 'test "t" {' '    _ = mlx.mlx_random_categorical(o, l, -1, k, s);' '}' > "$TMP/t/src/p.zig"
expect_green "the sampler itself, and a test"

# rule host-maker-unchecked
tree
printf '%s\n' 'fn ids(v: *const i32) A {' '    return mlx.mlx_array_new_data(v, &.{1}, 1, .int32);' '}' > "$TMP/t/src/p.zig"
expect_red "a raw maker on the shared path" "src/p.zig:2:16 \[host-maker-unchecked\] ids: mlx_array_new_data unchecked"

tree
mkdir -p "$TMP/t/src/glm5"
printf '%s\n' 'fn ids(v: *const i32) !A {' '    const a = try host_side.made(mlx.mlx_array_new_data(v, &.{1}, 1, .int32));' '    _ = try cache.put(0, 1, mlx.mlx_array_new_int(1));' '    return a;' '}' > "$TMP/t/src/p.zig"
printf '%s\n' 'fn one() A {' '    return mlx.mlx_array_new_int(1);' '}' > "$TMP/t/src/glm5/g.zig"
printf '%s\n' 'test "t" {' '    _ = mlx.mlx_array_new_float(1);' '}' > "$TMP/t/src/q.zig"
expect_green "a maker made or put, an MLX-only arch, and a test"

# rule closure-compile-seam
tree
printf '%s\n' 'const arch_state = @import("arch_state.zig");' 'fn load(x: *T) void {' '    x.compileMoeRouting();' '    arch_state.compile(x, .gates);' '}' > "$TMP/t/src/p.zig"
expect_red "a loader compiling its own closures" "src/p.zig:3:7 \[closure-compile-seam\] load: 'compileMoeRouting' compiled outside model_load/weights.compileClosures"

tree
mkdir -p "$TMP/t/src/model_load"
printf '%s\n' 'const arch_state = @import("../arch/arch_state.zig");' 'pub fn compileClosures(x: *T) void {' '    x.compileMoeRouting();' '    arch_state.compile(x, .all);' '}' > "$TMP/t/src/model_load/weights.zig"
printf '%s\n' 'fn f(x: *T) void {' '    x.compile();' '}' 'test "t" {' '    x.compileMoeRouting();' '}' > "$TMP/t/src/p.zig"
printf '%s\n' 'fn g(x: *T) void {' '    x.compileGelu();' '}' > "$TMP/t/src/p_test.zig"
expect_green "the seam itself, another compile, a test, and a test file"

# rule error-fallback
tree
printf '%s\n' 'fn fused() !?u8 { return null; }' 'fn f() u8 {' '    blk: {' '        const v = (fused() catch null) orelse break :blk;' '        return v;' '    }' '    return 0;' '}' > "$TMP/t/src/p.zig"
expect_red "an error caught into the null fallback" "src/p.zig:4:28 \[error-fallback\] f: an error caught into the null fallback"

tree
printf '%s\n' 'fn fused() !?u8 { return null; }' 'fn f() !u8 {' '    blk: {' '        const v = (try fused()) orelse break :blk;' '        return v;' '    }' '    return 0;' '}' \
  'fn g() ?u8 {' '    return (fused() catch null) orelse return null;' '}' > "$TMP/t/src/p.zig"
expect_green "a tried fused arm, and a catch null that is not a fallback break"

# rule caught-error-unsettled
tree
printf '%s\n' 'fn f(slot: anytype) void {' '    g() catch |e| {' '        slot.markError(@errorName(e));' '    };' '}' 'fn g() !void {}' > "$TMP/t/src/scheduler.zig"
expect_red "an inference-thread failure named by @errorName" "src/scheduler.zig:3:24 \[caught-error-unsettled\] f: @errorName(e) of a caught failure"

tree
printf '%s\n' 'const log = @import("log.zig");' 'fn f() ?u8 {' '    return g() catch |err| blk: {' '        log.warn("{s}\\n", .{@errorName(err)});' '        break :blk null;' '    };' '}' 'fn g() !u8 { return 0; }' > "$TMP/t/src/mtp_tick.zig"
expect_red "a labelled handler" "src/mtp_tick.zig:4:30 \[caught-error-unsettled\] f: @errorName(err)"

tree
printf '%s\n' 'const mlx = @import("mlx.zig");' 'fn f(slot: anytype) void {' '    g() catch |e| slot.markError(mlx.settledErrorName(e));' '    mlx.checkErrorDecode() catch |e| slot.markError(@errorName(e));' '    g() catch |e| slot.markError(@errorName(error.Other));' '    _ = e2;' '}' 'const e2 = 0;' 'fn g() !void {}' > "$TMP/t/src/scheduler.zig"
printf '%s\n' 'fn f(slot: anytype) void {' '    g() catch |e| slot.markError(@errorName(e));' '}' 'fn g() !void {}' > "$TMP/t/src/p.zig"
expect_green "a settled name, a checkpoint's own error, another error's name, and a file off the inference thread"

# rule config-free-stale
tree
printf '%s\n' 'const mlx = @import("mlx.zig");' 'var cfg: ?u8 = null;' 'fn f() !void {' '    if (cfg) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);' '    try build();' '}' 'fn build() !void {}' > "$TMP/t/src/p.zig"
expect_red "a freed config left in its slot" "src/p.zig:4:5 \[config-free-stale\] f: a kernel config freed and left in its slot"

tree
printf '%s\n' 'const mlx = @import("mlx.zig");' 'var cfgs: [2]?u8 = .{ null, null };' 'fn f(i: usize) void {' '    if (cfgs[i]) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);' '    cfgs[i] = null;' '}' \
  'fn g(i: usize, n: u8) void {' '    if (cfgs[i]) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);' '    cfgs[i] = n;' '}' > "$TMP/t/src/p.zig"
expect_green "a freed slot nulled or given the new config next"

# rule returned-handle-unguarded
tree
printf '%s\n' 'const mlx = @import("mlx.zig");' 'fn f(x: mlx.mlx_array) !mlx.mlx_array {' '    var out = mlx.mlx_array_new();' '    try mlx.check(mlx.mlx_sigmoid(&out, x, null));' '    return out;' '}' > "$TMP/t/src/p.zig"
expect_red "a returned handle with no errdefer" "src/p.zig:5:5 \[returned-handle-unguarded\] f: 'out' is returned, and an error before it leaks it"

tree
printf '%s\n' 'const mlx = @import("mlx.zig");' 'fn f(x: mlx.mlx_array) !mlx.mlx_array {' '    var out = mlx.mlx_array_new();' '    errdefer _ = mlx.mlx_array_free(out);' '    try mlx.check(mlx.mlx_sigmoid(&out, x, null));' '    return out;' '}' \
  'fn g(x: mlx.mlx_array) !void {' '    var t = mlx.mlx_array_new();' '    defer _ = mlx.mlx_array_free(t);' '    try mlx.check(mlx.mlx_sigmoid(&t, x, null));' '}' 'fn h() mlx.mlx_array {' '    var e = mlx.mlx_array_new();' '    return e;' '}' > "$TMP/t/src/p.zig" \
  && printf '%s\n' 'const mlx = @import("mlx.zig");' 'fn k(x: mlx.mlx_array) !mlx.mlx_array {' '    var out = mlx.mlx_array_new();' '    try mlx.check(mlx.mlx_sigmoid(&out, x, null));' '    return out;' '}' > "$TMP/t/src/p_test.zig"
expect_green "a guarded returned handle, a deferred local, a return with no try, and a _test file"

# rule array-unowned-across-try
tree
printf '%s\n' 'const mlx = @import("mlx.zig");' 'fn f(x: mlx.mlx_array, out: *mlx.mlx_array) !void {' '    var m = mlx.mlx_array_new();' '    try mlx.check(mlx.mlx_sigmoid(&m, x, null));' '    try mlx.check(mlx.mlx_array_eval(m));' '    out.* = m;' '}' \
  'fn g(x: mlx.mlx_array) !mlx.mlx_array {' '    const parts = [_]mlx.mlx_array{' '        try h(x),' '        try h(x),' '    };' '    return parts[0];' '}' 'fn h(x: mlx.mlx_array) !mlx.mlx_array {' '    return x;' '}' > "$TMP/t/src/p.zig"
expect_red "a filled local across a later try" "src/p.zig:5:5 \[array-unowned-across-try\] f: 'm' holds a filled array across this try"
expect_red "an array literal of several trys" "src/p.zig:11:9 \[array-unowned-across-try\] g: an array literal of mlx arrays made by several trys"

tree
printf '%s\n' 'const mlx = @import("mlx.zig");' 'const Sc = struct {' '    fn keep(_: Sc, x: mlx.mlx_array) !mlx.mlx_array {' '        return x;' '    }' '    fn res(_: Sc, rc: c_int, o: *const mlx.mlx_array) !mlx.mlx_array {' '        try mlx.check(rc);' '        return o.*;' '    }' '};' \
  'fn f(x: mlx.mlx_array, out: *mlx.mlx_array) !void {' '    var m = mlx.mlx_array_new();' '    errdefer _ = mlx.mlx_array_free(m);' '    try mlx.check(mlx.mlx_sigmoid(&m, x, null));' '    try mlx.check(mlx.mlx_array_eval(m));' '    out.* = m;' '}' \
  'fn g(x: mlx.mlx_array, out: *mlx.mlx_array, sc: Sc) !void {' '    var a = mlx.mlx_array_new();' '    try mlx.check(mlx.mlx_sigmoid(&a, x, null));' '    out.* = a;' '    try mlx.check(mlx.mlx_array_eval(x));' \
  '    var b = mlx.mlx_array_new();' '    try mlx.check(mlx.mlx_sigmoid(&b, x, null));' '    _ = try sc.keep(b);' \
  '    var c = mlx.mlx_array_new();' '    const r = try sc.res(mlx.mlx_sigmoid(&c, x, null), &c);' '    try mlx.check(mlx.mlx_array_eval(r));' '}' \
  'fn h(x: mlx.mlx_array, out: *mlx.mlx_array, wide: bool) !void {' '    var d = mlx.mlx_array_new();' '    if (wide) try mlx.check(mlx.mlx_sigmoid(&d, x, null)) else try mlx.check(mlx.mlx_exp(&d, x, null));' '    out.* = d;' '}' > "$TMP/t/src/p.zig" \
  && printf '%s\n' 'const mlx = @import("mlx.zig");' 'fn k(x: mlx.mlx_array) !void {' '    var m = mlx.mlx_array_new();' '    try mlx.check(mlx.mlx_sigmoid(&m, x, null));' '    try mlx.check(mlx.mlx_array_eval(m));' '}' > "$TMP/t/src/p_test.zig"
expect_green "a guarded local, a hand-off before the try, a scope's keep and res, fills on two branches, and a _test file"

tree
printf '%s\n' 'const mlx = @import("mlx.zig");' 'fn take(e: *E, s: mlx.mlx_stream) !void {' '    const own = e.aux;' '    e.aux = .{ .ctx = null };' '    try work(s);' '    e.aux = own;' '}' > "$TMP/t/src/p.zig"
expect_red "a field's array taken out across a try" "src/p.zig:5:5 \[array-unowned-across-try\] take: 'own' holds an array it took from its owner across this try"

tree
printf '%s\n' 'const mlx = @import("mlx.zig");' 'fn take(e: *E, s: mlx.mlx_stream) !void {' '    const own = e.aux;' '    e.aux = .{ .ctx = null };' '    errdefer e.aux = own;' '    try work(s);' '    e.aux = own;' '}' \
  'fn give(e: *E, r: *R) !void {' '    const pre = e.state;' '    e.state = .{ .ctx = null };' '    try r.hold(pre);' '}' > "$TMP/t/src/p.zig"
expect_green "a taken array returned by an errdefer, and one a call takes"

# rule json-unchecked-shape
tree
printf '%s\n' 'const std = @import("std");' 'pub fn f(parsed: std.json.Parsed(std.json.Value)) ?std.json.Value {' '    const root = parsed.value.object;' \
  '    return root.get("k").?.object.get("j");' '}' > "$TMP/t/src/p.zig"
expect_red "a parsed document read as an object unchecked" "src/p.zig:3:31 \[json-unchecked-shape\] f: unchecked JSON shape 'parsed.value.object'"
expect_red "an unwrapped field read as an object unchecked" "src/p.zig:4:28 \[json-unchecked-shape\] f: unchecked JSON shape 'root.get(\"k\").?.object'"

tree
printf '%s\n' 'const std = @import("std");' 'pub fn g(parsed: std.json.Parsed(std.json.Value)) !?std.json.Value {' '    if (parsed.value != .object) return error.Shape;' \
  '    const v = parsed.value.object.get("k") orelse return null;' '    return if (v == .object) v.object.get("j") else null;' '}' \
  'fn helper(parsed: std.json.Parsed(std.json.Value)) std.json.ObjectMap { return parsed.value.object; }' \
  'fn h(x: anytype) void { _ = x.hidden.?.array(0); }' 'test "t" { _ = helper; }' > "$TMP/t/src/p.zig"
printf '%s\n' 'const std = @import("std");' 'pub fn k(parsed: std.json.Parsed(std.json.Value)) std.json.ObjectMap { return parsed.value.object; }' > "$TMP/t/src/p_test.zig"
expect_green "a checked tag, a test-only helper, a method named like a tag and a test file"

tree
printf '%s\n' 'const std = @import("std");' 'pub fn f(m: std.json.ObjectMap, v: std.json.Value) !u32 {' '    var it = m.iterator();' \
  '    while (it.next()) |e| _ = e.value_ptr.string;' '    return @intCast(v.integer);' '}' > "$TMP/t/src/p.zig"
expect_red "a map entry read as a string unchecked" "src/p.zig:4:43 \[json-unchecked-shape\] f: unchecked JSON shape 'e.value_ptr.string'"
expect_red "an @intCast of a JSON integer" "src/p.zig:5:12 \[json-unchecked-shape\] f: @intCast of a JSON integer"

tree
printf '%s\n' 'const std = @import("std");' 'pub fn g(m: std.json.ObjectMap, v: std.json.Value) !u32 {' '    var it = m.iterator();' \
  '    while (it.next()) |e| if (e.value_ptr.* == .string) {' '        _ = e.value_ptr.string;' '    };' \
  '    if (v != .integer or v.integer < 0 or v.integer > 9) return error.Range;' '    return @intCast(v.integer);' '}' > "$TMP/t/src/p.zig"
expect_green "a map entry checked through .*, and an integer bounded before its cast"

tree
printf '%s\n' 'const std = @import("std");' 'pub fn f(v: std.json.Value) ?u32 {' '    return switch (v) {' \
  '        .integer => |i| if (i < 0) null else @intCast(i),' '        .float => |x| @intFromFloat(x),' '        else => null,' '    };' '}' > "$TMP/t/src/p.zig"
expect_red "an @intCast of an .integer prong's capture" "src/p.zig:4:46 \[json-unchecked-shape\] f: @intCast of a JSON integer"

tree
printf '%s\n' 'const std = @import("std");' 'pub fn g(v: std.json.Value, w: u64) ?u32 {' '    return switch (v) {' \
  '        .integer => |i| std.math.cast(u32, i),' '        .string => |i| @intCast(i.len + w),' '        else => @intCast(w),' '    };' '}' > "$TMP/t/src/p.zig"
expect_green "an .integer capture narrowed by std.math.cast, and a cast in another prong"

# rule owned-insert-arg
tree
printf '%s\n' 'const std = @import("std");' 'pub fn f(a: std.mem.Allocator, xs: *std.ArrayList([]u8), s: []const u8) !void {' \
  '    try xs.append(a, try a.dupe(u8, s));' '}' > "$TMP/t/src/p.zig"
expect_red "a copy made inside an append" "src/p.zig:3:22 \[owned-insert-arg\] f: 'dupe' makes an owned value inside 'append'"

tree
printf '%s\n' 'const std = @import("std");' 'pub fn g(a: std.mem.Allocator, xs: *std.ArrayList([]u8), s: []const u8) !void {' \
  '    try xs.ensureUnusedCapacity(a, 1);' '    xs.appendAssumeCapacity(try a.dupe(u8, s));' '    try appendRow(a, try a.dupe(u8, s));' '}' \
  'fn appendRow(a: std.mem.Allocator, s: []u8) !void { a.free(s); }' > "$TMP/t/src/p.zig"
expect_green "a reserved insert, and a free function named like an insert"

# rule template-superlinear-std
tree
mkdir -p "$TMP/t/src/template"
printf '%s\n' 'const std = @import("std");' 'const mem = std.mem;' 'fn f(s: []const u8, xs: []u8) ?usize {' '    @setRuntimeSafety(true);' \
  '    std.sort.block(u8, xs, {}, std.sort.asc(u8));' '    _ = mem.count(u8, s, "ab");' '    return std.mem.lastIndexOf(u8, s, "ab");' '}' > "$TMP/t/src/template/p.zig"
expect_red "a std sort under src/template/" "src/template/p.zig:5:9 \[template-superlinear-std\] f: std.sort under src/template/"
expect_red "a substring count through an alias" "\[template-superlinear-std\] f: mem.count"
expect_red "a substring search" "\[template-superlinear-std\] f: mem.lastIndexOf"

tree
mkdir -p "$TMP/t/src/template"
printf '%s\n' 'const std = @import("std");' 'fn f(s: []const u8) ?usize {' '    @setRuntimeSafety(true);' '    return std.mem.indexOfScalar(u8, s, 0x2c);' '}' \
  'test "an oracle" { _ = std.mem.indexOf(u8, "ab", "b"); }' > "$TMP/t/src/template/p.zig"
printf '%s\n' 'const std = @import("std");' 'fn outside(s: []const u8) ?usize {' '    return std.mem.indexOf(u8, s, "ab");' '}' > "$TMP/t/src/p.zig"
expect_green "a scalar search, a test oracle and a search outside src/template/"

# rule arch-test-unlisted
tree
mkdir -p "$TMP/t/src/arch1"
printf '%s\n' 'pub const tests = .{' '    @import("listed.zig"),' '};' > "$TMP/t/src/arch1/arch_tests.zig"
printf '%s\n' 'pub fn f() void {}' 'test "listed" { f(); }' > "$TMP/t/src/arch1/listed.zig"
printf '%s\n' 'pub fn g() void {}' 'test "never run" { g(); }' > "$TMP/t/src/arch1/un.zig"
expect_red "a file with a test its arch_tests.zig does not list" "src/arch1/un.zig:2:1 \[arch-test-unlisted\] -: un.zig declares a test and src/arch1/arch_tests.zig does not list it"

tree
mkdir -p "$TMP/t/src/arch1" "$TMP/t/src/shared"
printf '%s\n' 'pub const tests = .{' '    @import("listed.zig"),' '};' '// @import("comment.zig")' > "$TMP/t/src/arch1/arch_tests.zig"
printf '%s\n' 'pub fn f() void {}' 'test "listed" { f(); }' > "$TMP/t/src/arch1/listed.zig"
printf '%s\n' 'pub fn h() void {}' > "$TMP/t/src/arch1/no_tests.zig"
printf '%s\n' 'pub fn k() void {}' 'test "a folder with no list" { k(); }' > "$TMP/t/src/shared/k.zig"
expect_green "a listed file, a file with no test and a folder with no arch_tests.zig"
printf '%s\n' 'pub fn c() void {}' 'test "named only in a comment" { c(); }' > "$TMP/t/src/arch1/comment.zig"
expect_red "a file the list names only in a comment" "\[arch-test-unlisted\] -: comment.zig"

# rule test-unrooted
tree
mkdir -p "$TMP/t/src/sub" "$TMP/t/src/encoder"
printf '%s\n' 'test {' '    _ = @import("listed.zig");' '    _ = @import("sub/nested.zig");' '}' '// _ = @import("comment.zig");' > "$TMP/t/src/tests.zig"
printf '%s\n' 'test {' '    _ = @import("own.zig");' '    _ = @import("../up.zig");' '}' > "$TMP/t/src/encoder/root.zig"
printf '%s\n' 'pub fn f() void {}' 'test "listed" { f(); }' > "$TMP/t/src/listed.zig"
printf '%s\n' 'pub fn f() void {}' 'test "nested" { f(); }' > "$TMP/t/src/sub/nested.zig"
printf '%s\n' 'pub fn f() void {}' 'test "own" { f(); }' > "$TMP/t/src/encoder/own.zig"
printf '%s\n' 'pub fn f() void {}' 'test "up" { f(); }' > "$TMP/t/src/up.zig"
printf '%s\n' 'pub fn h() void {}' > "$TMP/t/src/sub/no_tests.zig"
expect_green "files a test root names, by a path from the root's folder, and a file with no test"
printf '%s\n' 'pub fn g() void {}' 'test "never run" { g(); }' > "$TMP/t/src/sub/un.zig"
expect_red "a file with a test no test root names" "src/sub/un.zig:2:1 \[test-unrooted\] -: sub/un.zig declares a test and no test root imports it"
rm "$TMP/t/src/sub/un.zig"
printf '%s\n' 'pub fn c() void {}' 'test "named only in a comment" { c(); }' > "$TMP/t/src/comment.zig"
expect_red "a file a root names only in a comment" "\[test-unrooted\] -: comment.zig"
rm "$TMP/t/src/comment.zig"
mkdir -p "$TMP/t/src/arch1"
printf '%s\n' 'pub const tests = .{};' > "$TMP/t/src/arch1/arch_tests.zig"
printf '%s\n' 'pub fn g() void {}' 'test "an arch file" { g(); }' > "$TMP/t/src/arch1/un.zig"
lint; grep -q "test-unrooted" "$TMP/out" && fail "a file beside an arch_tests.zig is arch-test-unlisted's, reported once"

# rule template-text-search
tree
printf '%s\n' 'const std = @import("std");' 'const mem = std.mem;' 'const C = struct { chat_template: []const u8 };' \
  'fn f(cc: *const C, tpl: []const u8) bool {' '    if (std.mem.indexOf(u8, cc.chat_template, "<think>") != null) return true;' \
  '    return mem.count(u8, tpl, "tools") > 0;' '}' > "$TMP/t/src/p.zig"
expect_red "a search of a config's template text" "src/p.zig:5:17 \[template-text-search\] f: mem.indexOf over the template text"
expect_red "a count of a template parameter through an alias" "\[template-text-search\] f: mem.count over the template text"

tree
mkdir -p "$TMP/t/src/template"
printf '%s\n' 'const std = @import("std");' 'fn f(rendered: []const u8, tpl: []const u8) bool {' \
  '    return std.mem.indexOf(u8, rendered, "<think>") != null and std.mem.eql(u8, tpl, "x");' '}' \
  'test "a test reads its template" { _ = std.mem.indexOf(u8, "{{ x }}", "x"); const tpl = "a"; _ = std.mem.count(u8, tpl, "a"); }' > "$TMP/t/src/p.zig"
printf '%s\n' 'const std = @import("std");' 'fn g(template: []const u8) ?usize {' '    @setRuntimeSafety(true);' \
  '    return std.mem.indexOfScalar(u8, template, 0x7b);' '}' > "$TMP/t/src/template/q.zig"
expect_green "a search of rendered text, an equality, a test, and the engine itself"

# rule cwd-make-dir
tree
printf '%s\n' 'const std = @import("std");' 'pub fn save(io: std.Io, dir: []const u8) !void {' '    try std.Io.Dir.cwd().createDirPath(io, dir);' '}' \
  'pub fn calib(io: std.Io, dir: []const u8) !void {' '    const cwd = std.Io.Dir.cwd();' '    try cwd.createDirPath(io, dir);' '}' > "$TMP/t/src/p.zig"
expect_red "a user's folder made on the working directory" "src/p.zig:3:26 \[cwd-make-dir\] save: createDirPath on the working directory"
expect_red "a user's folder made on a local named cwd" "\[cwd-make-dir\] calib: createDirPath on the working directory"

tree
printf '%s\n' 'const std = @import("std");' 'pub fn makeDirPath(io: std.Io, path: []const u8) !void {' '    return std.Io.Dir.cwd().createDirPath(io, path);' '}' > "$TMP/t/src/io_util.zig"
printf '%s\n' 'const std = @import("std");' 'pub fn fixture(io: std.Io, tmp: std.testing.TmpDir) !void {' '    try tmp.dir.createDirPath(io, "a/b");' '}' > "$TMP/t/src/p.zig"
expect_green "the helper's own call, and a folder made under a test's own directory"

# rule device-probe
tree
printf '%s\n' 'const std = @import("std");' 'pub fn withheld() bool {' '    return std.c.getenv("SUSHI_FORCE_GPU_FAMILY_FALLBACK") != null;' '}' > "$TMP/t/src/p.zig"
expect_red "the QA switch read outside the device profile" "src/p.zig:3:25 \[device-probe\] withheld: \"SUSHI_FORCE_GPU_FAMILY_FALLBACK\" is read here"

tree
printf '%s\n' 'extern fn sysctlbyname(name: [*:0]const u8, a: ?*anyopaque, b: ?*usize, c: ?*anyopaque, d: usize) c_int;' \
  'pub fn os(buf: []u8) c_int {' '    var n = buf.len;' '    return sysctlbyname("kern.osproductversion", buf.ptr, &n, null, 0);' '}' \
  'fn info(key: [*:0]const u8) void { _ = key; }' 'pub fn arch() void {' '    info("architecture");' '}' > "$TMP/t/src/p.zig"
expect_red "the OS version read outside the device profile" "\[device-probe\] os: \"kern.osproductversion\" is read here"
expect_red "the GPU's name read outside the device profile" "\[device-probe\] arch: \"architecture\" is read here"

tree
printf '%s\n' 'const std = @import("std");' 'pub fn withheld() bool {' '    return std.c.getenv("SUSHI_FORCE_GPU_FAMILY_FALLBACK") != null;' '}' > "$TMP/t/src/device.zig"
printf '%s\n' 'const names = [_][]const u8{ "SUSHI_FORCE_GPU_FAMILY_FALLBACK", "MLX_METAL_GPU_ARCH" };' \
  'pub fn count() usize {' '    const text = "architecture";' '    return names.len + text.len;' '}' > "$TMP/t/src/p.zig"
expect_green "the device profile's own reads, and the names in a list or a constant"

# rule log-line-end
tree
printf '%s\n' 'const log = @import("log.zig");' 'pub fn skip(name: []const u8) void {' '    log.info("[discovery] skip {s}: no config", .{name});' '}' > "$TMP/t/src/p.zig"
expect_red "a log line with no line end" "src/p.zig:3:14 \[log-line-end\] skip: log.info format has no line end"

tree
printf '%s\n' 'const std = @import("std");' 'const log = @import("log.zig");' 'pub fn f(name: []const u8, line: []const u8) void {' \
  '    log.warn("[load] {s}\n", .{name});' '    log.debug("{s}", .{line});' '    log.err("[load] " ++ "{s}\n", .{name});' \
  '    std.log.info("no end", .{});' '}' > "$TMP/t/src/p.zig"
expect_green "a line end, a whole line passed through, a joined format and another logger"

# rule scheduler-hand-built
tree
printf '%s\n' 'const scheduler_mod = @import("scheduler.zig");' 'test "t" {' '    var sch: scheduler_mod.Scheduler = undefined;' \
  '    sch.queue_cap = 2;' '    _ = try sch.submit(.{});' '}' > "$TMP/t/src/p.zig"
expect_red "a field-by-field Scheduler given a submit" "src/p.zig:3:9 \[scheduler-hand-built\] t: Scheduler 'sch' built field by field reaches submit"

tree
printf '%s\n' 'const scheduler_mod = @import("scheduler.zig");' 'test "t" {' '    var sch = scheduler_mod.submitTestScheduler(a, 2);' \
  '    _ = try sch.submit(.{});' '}' > "$TMP/t/src/p.zig"
expect_green "a Scheduler from submitTestScheduler"

# rule undefined-scheduler-slot
tree
printf '%s\n' 'const scheduler_mod = @import("scheduler.zig");' 'test "t" {' '    var sch: scheduler_mod.Scheduler = undefined;' \
  '    sch.queue_cap = 2;' '}' > "$TMP/t/src/p.zig"
expect_red "an undefined Scheduler" "src/p.zig:3:9 \[undefined-scheduler-slot\] t: Scheduler 'sch' is undefined: start it from Scheduler.initForTest"

tree
printf '%s\n' 'const sched = @import("scheduler.zig");' 'test "t" {' '    var slot: sched.Slot = undefined;' \
  '    slot.request_id = 1;' '}' > "$TMP/t/src/p.zig"
expect_red "an undefined Slot" "src/p.zig:3:9 \[undefined-scheduler-slot\] t: Slot 'slot' is undefined: start it from Slot.initForTest"

tree
printf '%s\n' 'test "t" {' '    var sch: @import("scheduler.zig").Scheduler = undefined;' \
  '    sch.queue_cap = 2;' '}' > "$TMP/t/src/p.zig"
expect_red "an undefined Scheduler through an @import" "src/p.zig:2:9 \[undefined-scheduler-slot\] t: Scheduler 'sch' is undefined: start it from Scheduler.initForTest"

tree
printf '%s\n' 'const sched = @import("scheduler.zig");' 'test "t" {' '    var slot: sched.Slot = @as(sched.Slot, undefined);' \
  '    slot.request_id = 1;' '}' > "$TMP/t/src/p.zig"
expect_red "an undefined Slot behind @as" "src/p.zig:3:9 \[undefined-scheduler-slot\] t: Slot 'slot' is undefined"

tree
printf '%s\n' 'const sched = @import("scheduler.zig");' 'test "t" {' '    var slot: sched.Slot = (undefined);' \
  '    slot.request_id = 1;' '}' > "$TMP/t/src/p.zig"
expect_red "a parenthesized undefined Slot" "src/p.zig:3:9 \[undefined-scheduler-slot\] t: Slot 'slot' is undefined"

tree
printf '%s\n' 'const sched = @import("scheduler.zig");' 'test "t" {' '    var p: *sched.Scheduler = undefined;' \
  '    var slots: [4]sched.Slot = undefined;' '    var o: ?sched.Slot = undefined;' '    _ = .{ p, slots, o };' '}' > "$TMP/t/src/p.zig"
expect_green "a Scheduler pointer, a Slot array and an optional Slot"

# rule yield-wait-unbounded
tree
printf '%s\n' 'const std = @import("std");' 'test "t" {' '    while (waiting.load(.acquire) == 0) std.Thread.yield() catch {};' '}' > "$TMP/t/src/p.zig"
expect_red "a test's yield loop with no bound" "src/p.zig:3:5 \[yield-wait-unbounded\] -: a yield loop with no bound"

tree
printf '%s\n' 'const std = @import("std");' 'fn spin(done: *bool) void {' '    while (!done.*) {' '        std.Thread.yield() catch {};' '    }' '}' > "$TMP/t/src/p.zig"
expect_red "a yield loop in a block" "src/p.zig:3:5 \[yield-wait-unbounded\] -:"

tree
printf '%s\n' 'const std = @import("std");' 'test "t" {' '    var spins: u32 = 0;' '    while (!done() and spins < 1000) : (spins += 1) std.Thread.yield() catch {};' \
  '    var wait: Bounded = .{ .what = "x" };' '    while (!done()) try wait.tick();' '    while (it.next()) |x| use(x);' '}' > "$TMP/t/src/p.zig"
expect_green "a counted yield loop, a wait through Bounded, and a loop that yields nothing"

# rule conn-read-unbounded
tree
printf '%s\n' 'const Conn = struct {' '    fn reader(c: *Conn) *R { return &c.read_state.interface; }' \
  '    fn takeReadable(c: *Conn, buf: []u8) !usize { return c.reader().readVec(buf); }' '};' \
  'fn body(c: *Conn, buf: []u8) !void {' '    try c.reader().readSliceAll(buf);' '}' > "$TMP/t/src/http_conn.zig"
expect_red "a read of the connection's reader outside Conn.read" "src/http_conn.zig:6:11 \[conn-read-unbounded\] body: the connection's reader outside Conn.read"

tree
printf '%s\n' 'fn chunk(c: *Conn, buf: []u8) !usize {' '    return c.takeReadable(buf);' '}' > "$TMP/t/src/http_conn.zig"
expect_red "a take that skips Conn.read's wait" "src/http_conn.zig:2:14 \[conn-read-unbounded\] chunk:"

tree
printf '%s\n' 'fn peek(conn: *Conn) usize {' '    return conn.read_state.interface.bufferedLen();' '}' > "$TMP/t/src/server.zig"
expect_red "read_state.interface outside the connection file" "src/server.zig:2:17 \[conn-read-unbounded\] peek:"

tree
printf '%s\n' 'const Conn = struct {' '    fn reader(c: *Conn) *R { return &c.read_state.interface; }' \
  '    fn awaitReadable(c: *Conn) bool { return c.reader().bufferedLen() > 0; }' \
  '    fn read(c: *Conn, buf: []u8) !usize { return c.takeReadable(buf); }' '};' \
  'fn open(f: F, io: Io, buf: []u8) R { return f.reader(io, buf); }' 'fn err(c: *Conn) ?E { return c.read_state.err; }' \
  'test "t" {' '    _ = conn.reader().bufferedLen();' '}' > "$TMP/t/src/http_conn.zig"
printf '%s\n' 'fn lines(r: *R) void {' '    _ = r.reader().takeDelimiter(10);' '}' > "$TMP/t/src/cli.zig"
expect_green "Conn's own reads, a reader with arguments, read_state.err, a test, and another file's reader()"

# rule result-field-free
tree
printf '%s\n' 'const A = struct { fn free(a: A, x: []u32) void { _ = a; _ = x; } };' 'const R = struct { token_ids: []u32, text: []u32 };' \
  'fn f(a: A, r: R) void {' '    defer a.free(r.token_ids);' '}' > "$TMP/t/src/p.zig"
expect_red "a result's token_ids freed by hand" "src/p.zig:4:13 \[result-field-free\] f: 'token_ids' freed by hand"

tree
printf '%s\n' 'const A = struct { fn free(a: A, x: []u32) void { _ = a; _ = x; } };' 'const R = struct { token_ids: []u32, text: []u32, fn deinit(r: R, a: A) void { a.free(r.text); } };' \
  'fn f(a: A, ids: []u32, r: R) void {' '    defer a.free(ids);' '    defer r.deinit(a);' '}' > "$TMP/t/src/p.zig"
expect_green "a plain slice freed, and a result released through deinit"

# rule pack-state-seam
tree
printf '%s\n' 'const std = @import("std");' 'const hf_pull = @import("hf_pull.zig");' 'pub fn present(dir: std.Io.Dir, io: std.Io) bool {' \
  '    return if (dir.statFile(io, ".pull-incomplete", .{})) |_| false else |_| true;' '}' \
  'pub fn weights(name: []const u8) bool {' '    return std.mem.endsWith(u8, name, ".partial");' '}' \
  'pub fn record() []const u8 {' '    return hf_pull.manifest_name;' '}' > "$TMP/t/src/p.zig"
expect_red "the marker probed by its name" "src/p.zig:4:33 \[pack-state-seam\] present: .pull-incomplete read outside pack_state"
expect_red "a .partial probe in a file that handles packs" "\[pack-state-seam\] weights: .partial read outside pack_state"
expect_red "the record's name read outside pack_state" "\[pack-state-seam\] record: manifest_name read outside pack_state"

tree
printf '%s\n' 'const std = @import("std");' 'pub fn stage(a: std.mem.Allocator, out: []const u8) ![]u8 {' \
  '    return std.fmt.allocPrint(a, "{s}.partial", .{out});' '}' > "$TMP/t/src/p.zig"
printf '%s\n' 'pub const pull_marker = ".pull-incomplete";' 'pub const x = ".partial";' > "$TMP/t/src/pack_state.zig"
printf '%s\n' 'const pack_state = @import("pack_state.zig");' \
  'test "a test names .partial and writes the marker" { _ = pack_state.pull_marker; _ = ".pull-incomplete"; _ = ".partial"; }' > "$TMP/t/src/q.zig"
expect_green "a staging file in a file that handles no pack, the owner itself, and a test"
# rule usage-hand-built
tree
printf '%s\n' 'fn f() []const u8 {' '    return "{\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1,\"total_tokens\":2}}";' '}' > "$TMP/t/src/completions.zig"
expect_red "an OpenAI usage object spelled by hand" "\[usage-hand-built\] f: a usage object spelled by hand"

tree
printf '%s\n' 'fn f() []const u8 {' '    return "{\"usage\":{\"input_tokens\":1}}";' '}' > "$TMP/t/src/responses_api.zig"
expect_green "a Responses usage object (input_tokens), not the OpenAI chat shape"

tree
printf '%s\n' 'test "t" {' '    _ = "{\"usage\":{\"prompt_tokens\":1}}";' '}' > "$TMP/t/src/p.zig"
expect_green "a usage object in a test"

# rule min-narrowed-arith
tree
printf '%s\n' 'const KEYS_MAX: u64 = 4095;' 'fn rebuild(keys: u64, heads: u64) u64 {' '    return 2 * @min(keys, KEYS_MAX) * heads;' '}' 'fn tail(n: u64) u64 {' '    return @min(n, 1024) + 31;' '}' 'fn shift(n: u64) u64 {' '    return @min(n, 63) << 1;' '}' > "$TMP/t/src/p.zig"
expect_red "a literal times a @min of a const bound" "src/p.zig:3:14 \[min-narrowed-arith\] rebuild: '\*' between a literal and a comptime-bounded @min"
expect_red "a @min of a literal bound plus a literal" "src/p.zig:6:26 \[min-narrowed-arith\] tail: '+'"
expect_red "a @min shifted left by a literal" "src/p.zig:9:24 \[min-narrowed-arith\] shift: '<<'"

tree
printf '%s\n' 'const KEYS_MAX: u64 = 4095;' 'fn rebuild(keys: u64, heads: u64, cap: u64, x: f32) u64 {' '    _ = 2.0 * @min(x, 1.0);' '    const mask: u64 = 1 << @min(keys, 63);' '    return mask + 2 * @as(u64, @min(keys, KEYS_MAX)) * heads + heads * @min(keys, KEYS_MAX) + 2 * @min(keys, cap);' '}' > "$TMP/t/src/p.zig"
expect_green "a widened @min, a literal shifted by @min, a runtime factor beside it, a runtime bound, and floats"

# A const is the bound only where it is in scope: another fn's, container's, block's or test's const of the same name is not.
tree
printf '%s\n' 'fn held() u64 {' '    const cap = 4095;' '    return cap;' '}' 'fn rebuild(keys: u64, cap: u64) u64 {' '    return 2 * @min(keys, cap);' '}' \
  'const S = struct {' '    const span = 16;' '    fn whole() u64 {' '        return span;' '    }' '};' \
  'fn tail(n: u64, span: u64, xs: []const u64) u64 {' '    var t: u64 = @min(n, span) + 31;' '    {' '        const k = 4;' '        t += k;' '    }' \
  '    for (xs) |k| t += 2 * @min(n, k);' '    return t;' '}' 'test "t" {' '    const keys = 3;' '    _ = keys;' '}' > "$TMP/t/src/p.zig"
expect_green "a runtime bound named as a const of another fn, container, block or test"

tree
printf '%s\n' 'fn rebuild(keys: u64) u64 {' '    return 2 * @min(keys, KEYS_MAX);' '}' 'const KEYS_MAX = 4095;' \
  'fn tail(n: u64, on: bool) u64 {' '    const span = 1024;' '    if (on) {' '        return @min(n, span) + 31;' '    }' '    return 0;' '}' \
  'const S = struct {' '    fn shift(n: u64) u64 {' '        return @min(n, bits) << 1;' '    }' '    const bits = 63;' '};' > "$TMP/t/src/p.zig"
expect_red "a const of the file declared after its use" "src/p.zig:2:14 \[min-narrowed-arith\] rebuild: '\*'"
expect_red "a const of an enclosing block" "src/p.zig:8:[0-9]* \[min-narrowed-arith\] tail: '+'"
expect_red "a const of the fn's own container" "src/p.zig:14:[0-9]* \[min-narrowed-arith\] shift: '<<'"

# rule slice-after-clear
tree
printf '%s\n' 'const Split = struct { rc: []const u8 };' 'fn splitThink(s: []const u8) Split { return .{ .rc = s }; }' 'fn use(s: []const u8) void { _ = s; }' \
  'fn threeHop(text_buf: anytype, delivered: usize) void {' '    const buf = text_buf.items;' '    const undelivered = buf[delivered..];' \
  '    const split = splitThink(undelivered);' '    text_buf.clearRetainingCapacity();' '    use(split.rc);' '}' \
  'fn clearFree(a: anytype, list: anytype) void {' '    const s = list.items;' '    list.clearAndFree(a);' '    use(s);' '}' \
  'fn shrinkRetain(list: anytype) void {' '    const s = list.items[1..];' '    list.shrinkRetainingCapacity(0);' '    use(s);' '}' \
  'fn shrinkFree(a: anytype, list: anytype) void {' '    const s = list.items;' '    list.shrinkAndFree(a, 0);' '    use(s);' '}' \
  'fn optSplit(s: []const u8) ?[]const u8 { return s; }' \
  'fn ifPayload(list: anytype) void {' '    if (optSplit(list.items)) |sub| {' '        list.clearRetainingCapacity();' '        use(sub);' '    }' '}' > "$TMP/t/src/p.zig"
expect_red "3-hop slice chain read after clearRetainingCapacity" "src/p.zig:9:9 \[slice-after-clear\] threeHop: 'split' (derived from 'text_buf.items') read after 'text_buf' was cleared on line 8"
expect_red "slice read after clearAndFree" "src/p.zig:14:9 \[slice-after-clear\] clearFree: 's' (derived from 'list.items') read after 'list' was cleared on line 13"
expect_red "subslice read after shrinkRetainingCapacity" "src/p.zig:19:9 \[slice-after-clear\] shrinkRetain: 's' (derived from 'list.items') read after 'list' was cleared on line 18"
expect_red "slice read after shrinkAndFree" "src/p.zig:24:9 \[slice-after-clear\] shrinkFree: 's' (derived from 'list.items') read after 'list' was cleared on line 23"
expect_red "if payload derived from items read after clear" "src/p.zig:30:13 \[slice-after-clear\] ifPayload: 'sub' (derived from 'list.items') read after 'list' was cleared on line 29"

tree
printf '%s\n' 'const std = @import("std");' 'const Split = struct { rc: []const u8 };' 'fn splitThink(s: []const u8) Split { return .{ .rc = s }; }' 'fn use(x: anytype) void { _ = x; }' \
  'fn readBeforeClear(text_buf: anytype, delivered: usize) void {' '    const buf = text_buf.items;' '    const undelivered = buf[delivered..];' \
  '    const split = splitThink(undelivered);' '    use(split.rc);' '    text_buf.clearRetainingCapacity();' '}' \
  'fn copiedAndScalars(a: std.mem.Allocator, list: anytype) !void {' '    const d = try a.dupe(u8, list.items);' '    const dz = try a.dupeZ(u8, list.items);' \
  '    const owned = try list.toOwnedSlice(a);' '    const printed = try std.fmt.allocPrint(a, "{s}", .{list.items});' \
  '    const buf = try a.alloc(u8, list.items.len);' '    const n = list.items.len;' '    const cap = list.capacity;' \
  '    list.clearRetainingCapacity();' '    use(d); use(dz); use(owned); use(printed); use(buf); use(n); use(cap);' '}' \
  'fn reassignedAndBranches(list: anytype, cond: bool) void {' '    var s = list.items;' '    list.clearRetainingCapacity();' \
  '    s = list.items;' '    use(s);' '    if (cond) { list.clearRetainingCapacity(); } else { use(s); }' '}' > "$TMP/t/src/p.zig"
expect_green "reads before clear, copying helpers, scalar len/capacity, reassignment, and sibling branch clear"

# rule unchecked-mlx-eval
tree
printf '%s\n' 'fn f(v: anytype) void {' '    _ = mlx.mlx_eval(v);' '}' \
  'fn g(a: anytype) void {' '    _ = mlx.mlx_array_eval(a);' '}' \
  'fn h(v: anytype) void {' '    _ = mlx_eval(v);' '}' > "$TMP/t/src/p.zig"
expect_red "discarded mlx.mlx_eval" "src/p.zig:2:13 \[unchecked-mlx-eval\] f: discarded mlx_eval status"
expect_red "discarded mlx.mlx_array_eval" "src/p.zig:5:13 \[unchecked-mlx-eval\] g: discarded mlx_array_eval status"
expect_red "discarded bare mlx_eval" "src/p.zig:8:9 \[unchecked-mlx-eval\] h: discarded mlx_eval status"

tree
printf '%s\n' 'fn f(v: anytype, a: anytype) !void {' '    try mlx.check(mlx.mlx_eval(v));' '    try mlx.check(mlx.mlx_array_eval(a));' \
  '    _ = mlx.mlx_async_eval(v);' '}' \
  'fn testHelper(a: anytype) void {' '    _ = mlx.mlx_array_eval(a);' '}' \
  'test "t" {' '    _ = mlx.mlx_eval(undefined);' '    testHelper(undefined);' '}' > "$TMP/t/src/p.zig"
printf '%s\n' 'fn f(a: anytype) void {' '    _ = mlx.mlx_array_eval(a);' '}' > "$TMP/t/src/p_test.zig"
expect_green "checked eval, mlx_async_eval, test blocks, test-only helpers, and *_test.zig"

# rule scheduler-leaf-import
tree
mkdir -p "$TMP/t/src/scheduler/sub"
printf '%s\n' 'const sched = @import("../scheduler.zig");' 'pub fn f() void { _ = sched; }' > "$TMP/t/src/scheduler/leaf.zig"
expect_red "scheduler leaf file-scope import of ../scheduler.zig" 'src/scheduler/leaf.zig:1:15 \[scheduler-leaf-import\] -: forbidden leaf @import("../scheduler.zig")'

tree
mkdir -p "$TMP/t/src/scheduler"
printf '%s\n' 'pub fn f() void {' '    const srv = @import("./../server.zig");' '    _ = srv;' '}' > "$TMP/t/src/scheduler/fn_leaf.zig"
expect_red "scheduler leaf function import of server.zig" 'src/scheduler/fn_leaf.zig:2:17 \[scheduler-leaf-import\] f: forbidden leaf @import("./../server.zig")'

tree
mkdir -p "$TMP/t/src/scheduler/sub"
printf '%s\n' 'const sched = @import("../../scheduler.zig");' 'pub fn f() void { _ = sched; }' > "$TMP/t/src/scheduler/sub/nested.zig"
expect_red "nested scheduler leaf import of ../../scheduler.zig" 'src/scheduler/sub/nested.zig:1:15 \[scheduler-leaf-import\] -: forbidden leaf @import("../../scheduler.zig")'

tree
mkdir -p "$TMP/t/src/scheduler"
printf '%s\n' 'test "root" {' '    _ = @import("scheduler/test_leaf.zig");' '}' > "$TMP/t/src/tests.zig"
printf '%s\n' 'test "bad" {' '    _ = @import("../server.zig");' '}' > "$TMP/t/src/scheduler/test_leaf.zig"
expect_red "scheduler leaf test import of ../server.zig" 'src/scheduler/test_leaf.zig:2:9 \[scheduler-leaf-import\] bad: forbidden leaf @import("../server.zig")'

tree
mkdir -p "$TMP/t/src/scheduler"
printf '%s\n' 'const sched = @import("../arch/sched.zig");' 'pub fn f() void { _ = sched; }' > "$TMP/t/src/scheduler/arch_seam.zig"
expect_red "scheduler leaf import of ../arch/sched.zig" 'src/scheduler/arch_seam.zig:1:15 \[scheduler-leaf-import\] -: forbidden leaf @import("../arch/sched.zig")'

tree
mkdir -p "$TMP/t/src/scheduler"
printf '%s\n' 'const m = @import("../myarch/myarch_sched.zig");' 'pub fn f() void { _ = m; }' > "$TMP/t/src/scheduler/arch_folder.zig"
expect_red "scheduler leaf import of concrete arch folder" 'src/scheduler/arch_folder.zig:1:11 \[scheduler-leaf-import\] -: forbidden leaf @import("../myarch/myarch_sched.zig")'

tree
mkdir -p "$TMP/t/src/scheduler"
printf '%s\n' 'const so = @import("../slot_outcome.zig");' 'pub fn f() void { _ = so; }' > "$TMP/t/src/scheduler/cycle_caller.zig"
expect_red "scheduler leaf import of ../slot_outcome.zig" 'src/scheduler/cycle_caller.zig:1:12 \[scheduler-leaf-import\] -: forbidden leaf @import("../slot_outcome.zig")'

tree
mkdir -p "$TMP/t/src/scheduler" "$TMP/t/src/other"
printf '%s\n' 'const services = @import("services.zig");' 'const arch_handle = @import("../arch/handle.zig");' 'pub fn ok() void { _ = services; _ = arch_handle; }' > "$TMP/t/src/scheduler/leaf.zig"
printf '%s\n' 'const sched = @import("../scheduler.zig");' 'pub fn ok() void { _ = sched; }' > "$TMP/t/src/other/caller.zig"
expect_green "scheduler leaf sibling/handle import and non-leaf scheduler import"

# rule chat-parse-layer
tree
printf '%s\n' 'const chat = @import("chat.zig");' 'pub fn f() void { _ = chat; }' > "$TMP/t/src/think_tags.zig"
expect_red "think_tags cannot import chat (upward rank 6 -> 8)" 'src/think_tags.zig:1:14 \[chat-parse-layer\] -: layer violation @import("chat.zig")'

tree
printf '%s\n' 'const tc = @import("tool_calls.zig");' 'pub fn f() void { _ = tc; }' > "$TMP/t/src/think_tags.zig"
expect_red "think_tags cannot import peer tool_calls (rank 6 -> 6)" 'src/think_tags.zig:1:12 \[chat-parse-layer\] -: layer violation @import("tool_calls.zig")'

tree
printf '%s\n' 'const jr = @import("tool_calls/json_repair.zig");' 'pub fn f() void { _ = jr; }' > "$TMP/t/src/think_tags.zig"
expect_red "think_tags cannot import peer subtree tool_calls/json_repair" 'src/think_tags.zig:1:12 \[chat-parse-layer\] -: peer-subtree violation @import("tool_calls/json_repair.zig")'

tree
printf '%s\n' 'const xh = @import("tool_calls/xml_hermes.zig");' 'pub fn f() void { _ = xh; }' > "$TMP/t/src/think_tags.zig"
expect_red "think_tags cannot import peer subtree tool_calls/xml_hermes" 'src/think_tags.zig:1:12 \[chat-parse-layer\] -: peer-subtree violation @import("tool_calls/xml_hermes.zig")'

tree
printf '%s\n' 'const td = @import("tool_calls/tag_dispatch.zig");' 'pub fn f() void { _ = td; }' > "$TMP/t/src/think_tags.zig"
expect_red "think_tags cannot import peer subtree tool_calls/tag_dispatch" 'src/think_tags.zig:1:12 \[chat-parse-layer\] -: peer-subtree violation @import("tool_calls/tag_dispatch.zig")'

tree
printf '%s\n' 'const tt = @import("./think_tags.zig");' 'pub fn f() void { _ = tt; }' > "$TMP/t/src/tool_calls.zig"
expect_red "tool_calls cannot import peer think_tags (rank 6 -> 6)" 'src/tool_calls.zig:1:12 \[chat-parse-layer\] -: layer violation @import("./think_tags.zig")'

tree
mkdir -p "$TMP/t/src/tool_calls"
printf '%s\n' 'const xh = @import("xml_hermes.zig");' 'pub fn f() void { _ = xh; }' > "$TMP/t/src/tool_calls/json_repair.zig"
expect_red "json_repair cannot import xml_hermes (upward rank 3 -> 4)" 'src/tool_calls/json_repair.zig:1:12 \[chat-parse-layer\] -: layer violation @import("xml_hermes.zig")'

tree
mkdir -p "$TMP/t/src/tool_calls"
printf '%s\n' 'const td = @import("tag_dispatch.zig");' 'pub fn f() void { _ = td; }' > "$TMP/t/src/tool_calls/xml_hermes.zig"
expect_red "xml_hermes cannot import tag_dispatch (upward rank 4 -> 5)" 'src/tool_calls/xml_hermes.zig:1:12 \[chat-parse-layer\] -: layer violation @import("tag_dispatch.zig")'

tree
mkdir -p "$TMP/t/src/tool_calls"
printf '%s\n' 'const tc = @import("../tool_calls.zig");' 'pub fn f() void { _ = tc; }' > "$TMP/t/src/tool_calls/tag_dispatch.zig"
expect_red "tag_dispatch cannot import tool_calls facade (upward rank 5 -> 6)" 'src/tool_calls/tag_dispatch.zig:1:12 \[chat-parse-layer\] -: layer violation @import("../tool_calls.zig")'

tree
printf '%s\n' 'const ts = @import("tool_schema.zig");' 'pub fn f() void { _ = ts; }' > "$TMP/t/src/tool_calls.zig"
expect_red "tool_calls cannot import tool_schema (upward rank 6 -> 7)" 'src/tool_calls.zig:1:12 \[chat-parse-layer\] -: layer violation @import("tool_schema.zig")'

tree
printf '%s\n' 'test "root" { _ = @import("tool_reading.zig"); }' > "$TMP/t/src/tests.zig"
printf '%s\n' 'test "bad" { _ = @import("think_tags.zig"); }' > "$TMP/t/src/tool_reading.zig"
expect_red "tool_reading test cannot import think_tags (rank 2 -> 6)" 'src/tool_reading.zig:1:18 \[chat-parse-layer\] bad: layer violation @import("think_tags.zig")'

tree
printf '%s\n' 'const chat = @import("chat.zig");' 'pub fn f() void { _ = chat; }' > "$TMP/t/src/chat_json_test.zig"
expect_red "chat_json_test cannot import chat (rank 2 -> 8)" 'src/chat_json_test.zig:1:14 \[chat-parse-layer\] -: layer violation @import("chat.zig")'

tree
printf '%s\n' 'const tr = @import("tool_reading.zig");' 'pub fn f() void { _ = tr; }' > "$TMP/t/src/reply_tags.zig"
expect_red "reply_tags cannot import tool_reading (rank 0 -> 2)" 'src/reply_tags.zig:1:12 \[chat-parse-layer\] -: layer violation @import("tool_reading.zig")'

tree
printf '%s\n' 'const rp = @import("request_parse.zig");' 'pub fn f() void { _ = rp; }' > "$TMP/t/src/request_model.zig"
expect_red "request_model must remain a zero-dependency leaf" 'src/request_model.zig:1:12 \[chat-parse-layer\] -: forbidden leaf @import("request_parse.zig")'

tree
printf '%s\n' 'const srv = @import("server.zig");' 'pub fn f() void { _ = srv; }' > "$TMP/t/src/chat.zig"
expect_red "chat cannot import server surface" 'src/chat.zig:1:13 \[chat-parse-layer\] -: forbidden surface @import("server.zig")'

tree
printf '%s\n' 'const ac = @import("arch/chat.zig");' 'pub fn f() void { _ = ac; }' > "$TMP/t/src/think_tags.zig"
expect_red "think_tags (rank < 8) cannot import arch/" 'src/think_tags.zig:1:12 \[chat-parse-layer\] -: forbidden arch @import("arch/chat.zig")'

tree
printf '%s\n' 'const ac = @import("arch/chat.zig");' 'pub fn f() void { _ = ac; }' > "$TMP/t/src/tool_schema.zig"
expect_red "tool_schema (rank 7 < 8) cannot import arch/" 'src/tool_schema.zig:1:12 \[chat-parse-layer\] -: forbidden arch @import("arch/chat.zig")'

tree
printf '%s\n' 'const a = @import("myarch/myarch_chat.zig");' 'pub fn f() void { _ = a; }' > "$TMP/t/src/chat.zig"
expect_red "chat cannot import concrete arch folder" 'src/chat.zig:1:11 \[chat-parse-layer\] -: forbidden arch @import("myarch/myarch_chat.zig")'

tree
mkdir -p "$TMP/t/src/tool_calls"
printf '%s\n' 'const std = @import("std");' 'pub fn ok() void { _ = std; }' > "$TMP/t/src/request_model.zig"
printf '%s\n' 'const rt = @import("reply_tags.zig");' 'pub fn ok() void { _ = rt; }' > "$TMP/t/src/tool_syntax.zig"
printf '%s\n' 'const rt = @import("reply_tags.zig");' 'const ts = @import("tool_syntax.zig");' 'pub fn ok() void { _ = rt; _ = ts; }' > "$TMP/t/src/tool_reading.zig"
printf '%s\n' 'const ts = @import("../tool_syntax.zig");' 'pub fn ok() void { _ = ts; }' > "$TMP/t/src/tool_calls/json_repair.zig"
printf '%s\n' 'const tr = @import("../tool_reading.zig");' 'const jt = @import("../text/json_text.zig");' 'pub fn ok() void { _ = tr; _ = jt; }' > "$TMP/t/src/tool_calls/xml_hermes.zig"
printf '%s\n' 'const jr = @import("json_repair.zig");' 'const xh = @import("xml_hermes.zig");' 'pub fn ok() void { _ = jr; _ = xh; }' > "$TMP/t/src/tool_calls/tag_dispatch.zig"
printf '%s\n' 'const tr = @import("tool_reading.zig");' 'pub fn ok() void { _ = tr; }' > "$TMP/t/src/think_tags.zig"
printf '%s\n' 'const jr = @import("tool_calls/json_repair.zig");' 'const td = @import("tool_calls/tag_dispatch.zig");' 'pub fn ok() void { _ = jr; _ = td; }' > "$TMP/t/src/tool_calls.zig"
printf '%s\n' 'const tc = @import("tool_calls.zig");' 'const tt = @import("think_tags.zig");' 'pub fn ok() void { _ = tc; _ = tt; }' > "$TMP/t/src/tool_schema.zig"
printf '%s\n' 'const ts = @import("tool_schema.zig");' 'const ac = @import("arch/chat.zig");' 'pub fn ok() void { _ = ts; _ = ac; }' > "$TMP/t/src/chat.zig"
expect_green "strictly downward chat-parse-layer DAG imports (L0..L8) and rank-8 arch/chat.zig"

# rule generate-layer-import
tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'const mlx = @import("../mlx.zig");' 'pub fn f() void { _ = mlx; }' > "$TMP/t/src/text/decode_constraints.zig"
expect_red "decode_constraints importing mlx.zig" 'src/text/decode_constraints.zig:1:13 \[generate-layer-import\] -: forbidden runtime @import("../mlx.zig")'

tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'const sampler = @import("../sampler.zig");' 'pub fn f() void { _ = sampler; }' > "$TMP/t/src/text/decode_constraints.zig"
expect_red "decode_constraints importing sampler.zig" 'src/text/decode_constraints.zig:1:17 \[generate-layer-import\] -: forbidden upward/peer @import("../sampler.zig")'

tree
printf '%s\n' 'const gen = @import("generate.zig");' 'pub fn f() void { _ = gen; }' > "$TMP/t/src/sampler.zig"
expect_red "sampler importing generate.zig" 'src/sampler.zig:1:13 \[generate-layer-import\] -: forbidden upward/peer @import("generate.zig")'

tree
printf '%s\n' 'test "bad" {' '    _ = @import("mtp_policy.zig");' '}' > "$TMP/t/src/sampler.zig"
printf '%s\n' 'test "root" { _ = @import("sampler.zig"); }' > "$TMP/t/src/tests.zig"
expect_red "sampler test importing mtp_policy.zig" 'src/sampler.zig:2:9 \[generate-layer-import\] bad: forbidden upward/peer @import("mtp_policy.zig")'

tree
printf '%s\n' 'const gen = @import("generate.zig");' 'pub fn f() void { _ = gen; }' > "$TMP/t/src/mtp_plan.zig"
expect_red "mtp_plan importing generate.zig" 'src/mtp_plan.zig:1:13 \[generate-layer-import\] -: forbidden upward/peer @import("generate.zig")'

tree
printf '%s\n' 'const mp = @import("mtp_policy.zig");' 'pub fn f() void { _ = mp; }' > "$TMP/t/src/generate.zig"
expect_red "generate importing mtp_policy.zig" 'src/generate.zig:1:12 \[generate-layer-import\] -: forbidden upward/peer @import("mtp_policy.zig")'

tree
printf '%s\n' 'const pj = @import("prefill_job.zig");' 'pub fn f() void { _ = pj; }' > "$TMP/t/src/generate.zig"
expect_red "generate importing prefill_job.zig" 'src/generate.zig:1:12 \[generate-layer-import\] -: forbidden upward/peer @import("prefill_job.zig")'

tree
printf '%s\n' 'pub fn f() void {' '    const mr = @import("./mtp_round.zig");' '    _ = mr;' '}' > "$TMP/t/src/mtp_policy.zig"
expect_red "mtp_policy importing mtp_round.zig" 'src/mtp_policy.zig:2:16 \[generate-layer-import\] f: forbidden upward/peer @import("./mtp_round.zig")'

tree
printf '%s\n' 'const mr = @import("mtp_round.zig");' 'pub fn f() void { _ = mr; }' > "$TMP/t/src/prefill_job.zig"
expect_red "prefill_job importing peer mtp_round.zig" 'src/prefill_job.zig:1:12 \[generate-layer-import\] -: forbidden upward/peer @import("mtp_round.zig")'

tree
mkdir -p "$TMP/t/src/arch"
printf '%s\n' 'const mp = @import("../mtp_policy.zig");' 'pub fn f() void { _ = mp; }' > "$TMP/t/src/arch/drafter.zig"
expect_red "arch/drafter importing mtp_policy.zig" 'src/arch/drafter.zig:1:12 \[generate-layer-import\] -: forbidden drafter-seam @import("../mtp_policy.zig")'

tree
mkdir -p "$TMP/t/src/arch" "$TMP/t/src/text"
printf '%s\n' 'pub fn ok() void {}' > "$TMP/t/src/text/decode_constraints.zig"
printf '%s\n' 'pub fn ok() void {}' > "$TMP/t/src/spec_types.zig"
printf '%s\n' 'const dc = @import("text/decode_constraints.zig");' 'const st = @import("spec_types.zig");' 'pub fn ok() void { _ = dc; _ = st; }' > "$TMP/t/src/sampler.zig"
printf '%s\n' 'const dc = @import("text/decode_constraints.zig");' 'const s = @import("sampler.zig");' 'pub fn ok() void { _ = dc; _ = s; }' > "$TMP/t/src/mtp_plan.zig"
printf '%s\n' 'const dc = @import("text/decode_constraints.zig");' 'const st = @import("spec_types.zig");' 'const s = @import("sampler.zig");' 'const p = @import("mtp_plan.zig");' 'pub fn ok() void { _ = dc; _ = st; _ = s; _ = p; }' > "$TMP/t/src/generate.zig"
printf '%s\n' 'const st = @import("spec_types.zig");' 'const s = @import("sampler.zig");' 'const g = @import("generate.zig");' 'pub fn ok() void { _ = st; _ = s; _ = g; }' > "$TMP/t/src/mtp_policy.zig"
printf '%s\n' 'const g = @import("generate.zig");' 'const mp = @import("mtp_policy.zig");' 'pub fn ok() void { _ = g; _ = mp; }' > "$TMP/t/src/mtp_round.zig"
printf '%s\n' 'const g = @import("generate.zig");' 'const mp = @import("mtp_policy.zig");' 'pub fn ok() void { _ = g; _ = mp; }' > "$TMP/t/src/prefill_job.zig"
printf '%s\n' 'const st = @import("../spec_types.zig");' 'pub fn ok() void { _ = st; }' > "$TMP/t/src/arch/drafter.zig"
expect_green "valid downward generate/sampler/mtp/prefill_job DAG imports"

# rule tensor-leaf-import
tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const core = @import("core.zig");' 'pub fn f() void { _ = core; }' > "$TMP/t/src/tensor/storage.zig"
expect_red "tensor storage leaf import of core.zig" 'src/tensor/storage.zig:1:14 \[tensor-leaf-import\] -: forbidden leaf @import("core.zig")'

tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const route = @import("route.zig");' 'pub fn f() void { _ = route; }' > "$TMP/t/src/tensor/pass.zig"
expect_red "tensor pass leaf import of route.zig" 'src/tensor/pass.zig:1:15 \[tensor-leaf-import\] -: forbidden leaf @import("route.zig")'

tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const pass_mod = @import("pass.zig");' 'pub fn f() void { _ = pass_mod; }' > "$TMP/t/src/tensor/storage.zig"
expect_red "tensor storage reverse-tier import of pass.zig" 'src/tensor/storage.zig:1:18 \[tensor-leaf-import\] -: forbidden leaf @import("pass.zig")'

tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const storage = @import("storage.zig");' 'pub fn f() void { _ = storage; }' > "$TMP/t/src/tensor/pool_class.zig"
expect_red "tensor pool_class import of storage.zig" 'src/tensor/pool_class.zig:1:17 \[tensor-leaf-import\] -: forbidden leaf @import("storage.zig")'

tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const arena = @import("arena.zig");' 'pub fn f() void { _ = arena; }' > "$TMP/t/src/tensor/pool.zig"
expect_red "tensor pool lateral import of arena.zig" 'src/tensor/pool.zig:1:15 \[tensor-leaf-import\] -: forbidden leaf @import("arena.zig")'

tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const pool = @import("pool.zig");' 'pub fn f() void { _ = pool; }' > "$TMP/t/src/tensor/arena.zig"
expect_red "tensor arena lateral import of pool.zig" 'src/tensor/arena.zig:1:14 \[tensor-leaf-import\] -: forbidden leaf @import("pool.zig")'

tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const plan_api = @import("plan/plan_api.zig");' 'pub fn f() void { _ = plan_api; }' > "$TMP/t/src/tensor/arena.zig"
expect_red "tensor arena upward import of plan/plan_api.zig" 'src/tensor/arena.zig:1:18 \[tensor-leaf-import\] -: forbidden leaf @import("plan/plan_api.zig")'

tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const m = @import("../dsv41/dsv41_plan.zig");' 'pub fn f() void { _ = m; }' > "$TMP/t/src/tensor/pool.zig"
expect_red "tensor pool import of concrete arch folder" 'src/tensor/pool.zig:1:11 \[tensor-leaf-import\] -: forbidden leaf @import("../dsv41/dsv41_plan.zig")'

tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'test "root" {' '    _ = @import("tensor/pass.zig");' '}' > "$TMP/t/src/tests.zig"
printf '%s\n' 'test "bad" {' '    _ = @import("../mlx.zig");' '}' > "$TMP/t/src/tensor/pass.zig"
expect_red "tensor pass test import of ../mlx.zig" 'src/tensor/pass.zig:2:9 \[tensor-leaf-import\] bad: forbidden leaf @import("../mlx.zig")'

tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const mm = @import("../metal_mlx.zig");' 'pub fn f() void { _ = mm; }' > "$TMP/t/src/tensor/pass.zig"
expect_red "tensor pass transitive MLX import of ../metal_mlx.zig" 'src/tensor/pass.zig:1:12 \[tensor-leaf-import\] -: forbidden leaf @import("../metal_mlx.zig")'

tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const mm = @import("../metal_mlx.zig");' 'pub fn f() void { _ = mm; }' > "$TMP/t/src/tensor/arena.zig"
expect_red "tensor arena transitive MLX import of ../metal_mlx.zig" 'src/tensor/arena.zig:1:12 \[tensor-leaf-import\] -: forbidden leaf @import("../metal_mlx.zig")'

tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const std = @import("std");' 'pub fn ok() usize { return @sizeOf(std.mem.Allocator); }' > "$TMP/t/src/tensor/pool_class.zig"
printf '%s\n' 'const pc = @import("pool_class.zig");' 'const pt = @import("plan/plan_trace.zig");' 'const mm = @import("../metal_mlx.zig");' 'const mlx = @import("../mlx.zig");' 'pub fn ok() void { _ = pc; _ = pt; _ = mm; _ = mlx; }' > "$TMP/t/src/tensor/storage.zig"
printf '%s\n' 'const storage = @import("storage.zig");' 'const metal = @import("../metal.zig");' 'pub fn ok() void { _ = storage; _ = metal; }' > "$TMP/t/src/tensor/pass.zig"
printf '%s\n' 'const pass_mod = @import("pass.zig");' 'const mlx = @import("../mlx.zig");' 'pub fn ok() void { _ = pass_mod; _ = mlx; }' > "$TMP/t/src/tensor/pool.zig"
printf '%s\n' 'const pass_mod = @import("pass.zig");' 'const pr = @import("plan/plan_region.zig");' 'pub fn ok() void { _ = pass_mod; _ = pr; }' > "$TMP/t/src/tensor/arena.zig"
printf '%s\n' 'const core = @import("core.zig");' 'pub fn ok() void { _ = core; }' > "$TMP/t/src/tensor/ops.zig"
expect_green "valid acyclic tensor core leaf imports and non-leaf tensor import of core.zig"

# rule expert-stream-leaf-import
tree
mkdir -p "$TMP/t/src/expert_stream"
printf '%s\n' 'const es = @import("../expert_stream.zig");' 'pub fn f() void { _ = es; }' > "$TMP/t/src/expert_stream/leaf.zig"
expect_red "expert_stream leaf file-scope import of ../expert_stream.zig" 'src/expert_stream/leaf.zig:1:12 \[expert-stream-leaf-import\] -: forbidden leaf @import("../expert_stream.zig")'

tree
mkdir -p "$TMP/t/src/expert_stream"
printf '%s\n' 'pub fn f() void {' '    const srv = @import("./../server.zig");' '    _ = srv;' '}' > "$TMP/t/src/expert_stream/fn_leaf.zig"
expect_red "expert_stream leaf function import of server.zig" 'src/expert_stream/fn_leaf.zig:2:17 \[expert-stream-leaf-import\] f: forbidden leaf @import("./../server.zig")'

tree
mkdir -p "$TMP/t/src/expert_stream"
printf '%s\n' 'const m = @import("../myarch/myarch_stream.zig");' 'pub fn f() void { _ = m; }' > "$TMP/t/src/expert_stream/arch_folder.zig"
expect_red "expert_stream leaf import of concrete arch folder" 'src/expert_stream/arch_folder.zig:1:11 \[expert-stream-leaf-import\] -: forbidden leaf @import("../myarch/myarch_stream.zig")'

tree
mkdir -p "$TMP/t/src/expert_stream"
printf '%s\n' 'const h = @import("../arch/handle.zig");' 'pub fn f() void { _ = h; }' > "$TMP/t/src/expert_stream/arch_handle.zig"
expect_red "expert_stream leaf import of ../arch/handle.zig" 'src/expert_stream/arch_handle.zig:1:11 \[expert-stream-leaf-import\] -: forbidden leaf @import("../arch/handle.zig")'

tree
mkdir -p "$TMP/t/src/expert_stream"
printf '%s\n' 'const c = @import("../arch/config.zig");' 'pub fn f() void { _ = c; }' > "$TMP/t/src/expert_stream/arch_config.zig"
expect_red "expert_stream leaf import of ../arch/config.zig" 'src/expert_stream/arch_config.zig:1:11 \[expert-stream-leaf-import\] -: forbidden leaf @import("../arch/config.zig")'

tree
mkdir -p "$TMP/t/src/expert_stream"
printf '%s\n' 'const mlx = @import("../mlx.zig");' 'pub fn f() void { _ = mlx; }' > "$TMP/t/src/expert_stream/cache.zig"
expect_red "host-tier expert_stream/cache.zig import of ../mlx.zig" 'src/expert_stream/cache.zig:1:13 \[expert-stream-leaf-import\] -: forbidden leaf @import("../mlx.zig")'

tree
mkdir -p "$TMP/t/src/expert_stream"
printf '%s\n' 'const cache = @import("cache.zig");' 'pub fn f() void { _ = cache; }' > "$TMP/t/src/expert_stream/metrics.zig"
expect_red "host-tier expert_stream/metrics.zig cross-import of cache.zig" 'src/expert_stream/metrics.zig:1:15 \[expert-stream-leaf-import\] -: forbidden leaf @import("cache.zig")'

tree
mkdir -p "$TMP/t/src/expert_stream"
printf '%s\n' 'const slabs = @import("slabs.zig");' 'pub fn f() void { _ = slabs; }' > "$TMP/t/src/expert_stream/store.zig"
expect_red "expert_stream/store.zig upward import of slabs.zig" 'src/expert_stream/store.zig:1:15 \[expert-stream-leaf-import\] -: forbidden leaf @import("slabs.zig")'

tree
mkdir -p "$TMP/t/src/expert_stream"
printf '%s\n' 'const pf = @import("prefetch.zig");' 'pub fn f() void { _ = pf; }' > "$TMP/t/src/expert_stream/txn.zig"
expect_red "expert_stream/txn.zig upward import of prefetch.zig" 'src/expert_stream/txn.zig:1:12 \[expert-stream-leaf-import\] -: forbidden leaf @import("prefetch.zig")'

tree
mkdir -p "$TMP/t/src/expert_stream"
printf '%s\n' 'const prep = @import("prepare.zig");' 'pub fn f() void { _ = prep; }' > "$TMP/t/src/expert_stream/prefetch.zig"
expect_red "expert_stream/prefetch.zig upward import of prepare.zig" 'src/expert_stream/prefetch.zig:1:14 \[expert-stream-leaf-import\] -: forbidden leaf @import("prepare.zig")'

tree
mkdir -p "$TMP/t/src/expert_stream"
printf '%s\n' 'const br = @import("borrow.zig");' 'pub fn f() void { _ = br; }' > "$TMP/t/src/expert_stream/prepare.zig"
expect_red "expert_stream/prepare.zig lateral cross-import of borrow.zig" 'src/expert_stream/prepare.zig:1:12 \[expert-stream-leaf-import\] -: forbidden leaf @import("borrow.zig")'

tree
printf '%s\n' 'const c = @import("expert_stream/cache.zig");' 'pub fn f() void { _ = c; }' > "$TMP/t/src/expert_plan.zig"
expect_red "sibling streaming leaf import of expert_stream/cache.zig" 'src/expert_plan.zig:1:11 \[expert-stream-leaf-import\] -: forbidden leaf @import("expert_stream/cache.zig")'

tree
mkdir -p "$TMP/t/src/expert_stream" "$TMP/t/src/other"
printf '%s\n' 'const std = @import("std");' 'pub fn ok() void { _ = std; }' > "$TMP/t/src/expert_stream/cache.zig"
printf '%s\n' 'const cache = @import("cache.zig");' 'const store = @import("store.zig");' 'pub fn ok() void { _ = cache; _ = store; }' > "$TMP/t/src/expert_stream/slabs.zig"
printf '%s\n' 'const es = @import("../expert_stream.zig");' 'pub fn ok() void { _ = es; }' > "$TMP/t/src/other/caller.zig"
expect_green "expert_stream DAG downward imports and non-leaf expert_stream import"

# rule kv-offload-leaf-import
tree
mkdir -p "$TMP/t/src/kv_offload"
printf '%s\n' 'const mlx = @import("../mlx.zig");' 'pub fn f() void { _ = mlx; }' > "$TMP/t/src/kv_offload/pool.zig"
expect_red "kv_offload leaf import of ../mlx.zig" 'src/kv_offload/pool.zig:1:13 \[kv-offload-leaf-import\] -: forbidden leaf @import("../mlx.zig")'

tree
mkdir -p "$TMP/t/src/kv_offload"
printf '%s\n' 'const mlx = @import("mlx");' 'pub fn f() void { _ = mlx; }' > "$TMP/t/src/kv_offload/pool.zig"
expect_red "kv_offload leaf import of the mlx module" 'src/kv_offload/pool.zig:1:13 \[kv-offload-leaf-import\] -: forbidden leaf @import("mlx")'

tree
mkdir -p "$TMP/t/src/kv_offload" "$TMP/t/src/arch"
printf '%s\n' 'const traits = @import("../arch/traits.zig");' 'pub fn f() void { _ = traits; }' > "$TMP/t/src/kv_offload/store.zig"
expect_red "kv_offload leaf import of arch/traits.zig" 'src/kv_offload/store.zig:1:16 \[kv-offload-leaf-import\] -: forbidden leaf @import("../arch/traits.zig")'

tree
mkdir -p "$TMP/t/src/kv_offload"
printf '%s\n' 'const m = @import("../myarch/myarch_kv.zig");' 'pub fn f() void { _ = m; }' > "$TMP/t/src/kv_offload/window.zig"
expect_red "kv_offload leaf import of a concrete arch folder" 'src/kv_offload/window.zig:1:11 \[kv-offload-leaf-import\] -: forbidden leaf @import("../myarch/myarch_kv.zig")'

tree
mkdir -p "$TMP/t/src/kv_offload"
printf '%s\n' 'const pool = @import("pool.zig");' 'pub fn f() void { _ = pool; }' > "$TMP/t/src/kv_offload/types.zig"
expect_red "kv_offload/types.zig import of a sibling" 'src/kv_offload/types.zig:1:14 \[kv-offload-leaf-import\] -: forbidden leaf @import("pool.zig")'

tree
mkdir -p "$TMP/t/src/kv_offload"
printf '%s\n' 'const mod = @import("mod.zig");' 'pub fn f() void { _ = mod; }' > "$TMP/t/src/kv_offload/window.zig"
expect_red "kv_offload leaf import of its own facade mod.zig" 'src/kv_offload/window.zig:1:13 \[kv-offload-leaf-import\] -: forbidden leaf @import("mod.zig")'

tree
mkdir -p "$TMP/t/src/kv_offload"
printf '%s\n' 'const pool = @import("kv_offload/pool.zig");' 'pub fn f() void { _ = pool; }' > "$TMP/t/src/ssd_io_governor.zig"
expect_red "ssd_io_governor.zig import of kv_offload/pool.zig" 'src/ssd_io_governor.zig:1:14 \[kv-offload-leaf-import\] -: forbidden leaf @import("kv_offload/pool.zig")'

tree
mkdir -p "$TMP/t/src/kv_offload"
printf '%s\n' 'const kv = @import("kv_offload/mod.zig");' 'pub fn f() void { _ = kv; }' > "$TMP/t/src/expert_io.zig"
expect_red "expert_io.zig import of kv_offload/mod.zig" 'src/expert_io.zig:1:12 \[kv-offload-leaf-import\] -: forbidden leaf @import("kv_offload/mod.zig")'

tree
mkdir -p "$TMP/t/src/kv_offload"
printf '%s\n' 'const std = @import("std");' 'pub fn ok() void { _ = std; }' > "$TMP/t/src/kv_offload/types.zig"
printf '%s\n' 'const std = @import("std");' 'const types = @import("types.zig");' 'const gov = @import("../ssd_io_governor.zig");' 'const io_util = @import("../io_util.zig");' 'pub fn ok() void { _ = std; _ = types; _ = gov; _ = io_util; }' > "$TMP/t/src/kv_offload/store.zig"
printf '%s\n' 'const std = @import("std");' 'pub fn ok() void { _ = std; }' > "$TMP/t/src/ssd_io_governor.zig"
printf '%s\n' 'const gov = @import("ssd_io_governor.zig");' 'pub fn ok() void { _ = gov; }' > "$TMP/t/src/expert_io.zig"
printf '%s\n' 'const kv = @import("kv_offload/mod.zig");' 'pub fn ok() void { _ = kv; }' > "$TMP/t/src/server_use.zig"
expect_green "kv_offload DAG imports, the governor shared by expert_io, and a non-leaf import of the facade"

# rule qwen4-forward-leaf-import
tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'const qf = @import("qwen4_forward.zig");' 'pub fn f() void { _ = qf; }' > "$TMP/t/src/qwen4/qwen4_common.zig"
expect_red "qwen4_common Tier-0 leaf importing qwen4_forward.zig" 'src/qwen4/qwen4_common.zig:1:12 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("qwen4_forward.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'const qc = @import("qwen4_common.zig");' 'pub fn f() void { _ = qc; }' > "$TMP/t/src/qwen4/qwen4_attn_kernels.zig"
expect_red "qwen4_attn_kernels Tier-0 leaf importing peer qwen4_common.zig" 'src/qwen4/qwen4_attn_kernels.zig:1:12 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("qwen4_common.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'const qm = @import("qwen4_moe.zig");' 'pub fn f() void { _ = qm; }' > "$TMP/t/src/qwen4/qwen4_attn.zig"
expect_red "qwen4_attn Tier-1 leaf lateral import of qwen4_moe.zig" 'src/qwen4/qwen4_attn.zig:1:12 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("qwen4_moe.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'const qa = @import("qwen4_attn.zig");' 'pub fn f() void { _ = qa; }' > "$TMP/t/src/qwen4/qwen4_moe.zig"
expect_red "qwen4_moe Tier-1 leaf lateral import of qwen4_attn.zig" 'src/qwen4/qwen4_moe.zig:1:12 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("qwen4_attn.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'const qf = @import("qwen4_forward.zig");' 'pub fn f() void { _ = qf; }' > "$TMP/t/src/qwen4/qwen4_mtp.zig"
expect_red "qwen4_mtp Tier-2 leaf upward import of qwen4_forward.zig" 'src/qwen4/qwen4_mtp.zig:1:12 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("qwen4_forward.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'pub fn f() void {' '    const qf = @import("./qwen4_forward.zig");' '    _ = qf;' '}' > "$TMP/t/src/qwen4/qwen4_hc.zig"
expect_red "decoupled qwen4_hc leaf upward import of ./qwen4_forward.zig" 'src/qwen4/qwen4_hc.zig:2:16 \[qwen4-forward-leaf-import\] f: forbidden leaf @import("./qwen4_forward.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'const d = @import("../dsv41/dsv41_forward.zig");' 'pub fn f() void { _ = d; }' > "$TMP/t/src/qwen4/qwen4_attn.zig"
expect_red "qwen4_attn cross-arch import of ../dsv41/dsv41_forward.zig" 'src/qwen4/qwen4_attn.zig:1:11 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("../dsv41/dsv41_forward.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'const qf = @import("qwen4_forward.zig");' 'pub fn f() void { _ = qf; }' > "$TMP/t/src/qwen4/metallib.zig"
expect_red "metallib upward import of qwen4_forward.zig" 'src/qwen4/metallib.zig:1:12 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("qwen4_forward.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'const qs = @import("qwen4_state.zig");' 'pub fn f() void { _ = qs; }' > "$TMP/t/src/qwen4/qwen4_gdn.zig"
expect_red "decoupled qwen4_gdn leaf upward import of qwen4_state.zig" 'src/qwen4/qwen4_gdn.zig:1:12 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("qwen4_state.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'const qp = @import("qwen4_plan.zig");' 'pub fn f() void { _ = qp; }' > "$TMP/t/src/qwen4/qwen4_forward.zig"
expect_red "qwen4_forward importing qwen4_plan.zig (top-level)" 'src/qwen4/qwen4_forward.zig:1:12 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("qwen4_plan.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'pub fn f() void {' '    const qp = @import("qwen4_plan.zig");' '    _ = qp;' '}' > "$TMP/t/src/qwen4/qwen4_forward.zig"
expect_red "qwen4_forward importing qwen4_plan.zig (fn-body)" 'src/qwen4/qwen4_forward.zig:2:16 \[qwen4-forward-leaf-import\] f: forbidden leaf @import("qwen4_plan.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'const qp = @import("qwen4_plan.zig");' 'pub fn f() void { _ = qp; }' > "$TMP/t/src/qwen4/qwen4_mtp.zig"
expect_red "qwen4_mtp importing qwen4_plan.zig" 'src/qwen4/qwen4_mtp.zig:1:12 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("qwen4_plan.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'const qp = @import("qwen4_plan.zig");' 'pub fn f() void { _ = qp; }' > "$TMP/t/src/qwen4/qwen4_plan_exec.zig"
expect_red "qwen4_plan_exec upward import of qwen4_plan.zig" 'src/qwen4/qwen4_plan_exec.zig:1:12 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("qwen4_plan.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'const qs = @import("qwen4_qsa.zig");' 'pub fn f() void { _ = qs; }' > "$TMP/t/src/qwen4/qwen4_qsa_state.zig"
expect_red "qwen4_qsa_state Tier-0 leaf importing qwen4_qsa.zig" 'src/qwen4/qwen4_qsa_state.zig:1:12 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("qwen4_qsa.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'const qg = @import("qwen4_qsa_gather.zig");' 'pub fn f() void { _ = qg; }' > "$TMP/t/src/qwen4/qwen4_qsa_select.zig"
expect_red "qwen4_qsa_select Tier-1a lateral import of qwen4_qsa_gather.zig" 'src/qwen4/qwen4_qsa_select.zig:1:12 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("qwen4_qsa_gather.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'const qa = @import("qwen4_qsa_attn.zig");' 'pub fn f() void { _ = qa; }' > "$TMP/t/src/qwen4/qwen4_qsa_gather.zig"
expect_red "qwen4_qsa_gather Tier-1b upward import of qwen4_qsa_attn.zig" 'src/qwen4/qwen4_qsa_gather.zig:1:12 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("qwen4_qsa_attn.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'const q = @import("qwen4_qsa.zig");' 'pub fn f() void { _ = q; }' > "$TMP/t/src/qwen4/qwen4_qsa_attn.zig"
expect_red "qwen4_qsa_attn Tier-2 upward import of qwen4_qsa.zig" 'src/qwen4/qwen4_qsa_attn.zig:1:11 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("qwen4_qsa.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'const qf = @import("qwen4_store.zig");' 'pub fn f() void { _ = qf; }' > "$TMP/t/src/qwen4/qwen4_qsa.zig"
expect_red "qwen4_qsa Tier-3 upward import of qwen4_store.zig" 'src/qwen4/qwen4_qsa.zig:1:12 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("qwen4_store.zig")'

tree
printf '%s\n' 'const ap = @import("arch/prefix.zig");' 'pub fn f() void { _ = ap; }' > "$TMP/t/src/ssm_cache.zig"
expect_red "ssm_cache leaf importing arch/prefix.zig" 'src/ssm_cache.zig:1:12 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("arch/prefix.zig")'

tree
printf '%s\n' 'const q = @import("qwen4/qwen4_qsa_state.zig");' 'pub fn f() void { _ = q; }' > "$TMP/t/src/ssm_cache.zig"
expect_red "ssm_cache leaf importing qwen4/qwen4_qsa_state.zig" 'src/ssm_cache.zig:1:11 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("qwen4/qwen4_qsa_state.zig")'

tree
printf '%s\n' 'const ts = @import("test_support.zig");' 'pub fn f() void { _ = ts; }' > "$TMP/t/src/ssm_cache.zig"
expect_red "ssm_cache leaf importing test_support.zig" 'src/ssm_cache.zig:1:12 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("test_support.zig")'

tree
mkdir -p "$TMP/t/src/qwen4"
printf '%s\n' 'const std = @import("std");' 'const mlx = @import("mlx.zig");' 'const fr = @import("tensor/plan/fixed_ring.zig");' 'pub fn ok() void { _ = std; _ = mlx; _ = fr; }' > "$TMP/t/src/ssm_cache.zig"
printf '%s\n' 'const std = @import("std");' 'const mlx = @import("../mlx.zig");' 'pub fn ok() void { _ = std; _ = mlx; }' > "$TMP/t/src/qwen4/qwen4_common.zig"
printf '%s\n' 'const mlx = @import("../mlx.zig");' 'pub fn ok() void { _ = mlx; }' > "$TMP/t/src/qwen4/qwen4_attn_kernels.zig"
printf '%s\n' 'const sc = @import("../ssm_cache.zig");' 'pub fn ok() void { _ = sc; }' > "$TMP/t/src/qwen4/qwen4_qsa_state.zig"
printf '%s\n' 'const qs = @import("qwen4_qsa_state.zig");' 'pub fn ok() void { _ = qs; }' > "$TMP/t/src/qwen4/qwen4_qsa_select.zig"
printf '%s\n' 'const qs = @import("qwen4_qsa_state.zig");' 'pub fn ok() void { _ = qs; }' > "$TMP/t/src/qwen4/qwen4_qsa_gather.zig"
printf '%s\n' 'const qs = @import("qwen4_qsa_state.zig");' 'const qsl = @import("qwen4_qsa_select.zig");' 'const qg = @import("qwen4_qsa_gather.zig");' 'const qc = @import("qwen4_common.zig");' 'const qk = @import("qwen4_attn_kernels.zig");' 'pub fn ok() void { _ = qs; _ = qsl; _ = qg; _ = qc; _ = qk; }' > "$TMP/t/src/qwen4/qwen4_qsa_attn.zig"
printf '%s\n' 'const qs = @import("qwen4_qsa_state.zig");' 'const qsl = @import("qwen4_qsa_select.zig");' 'const qg = @import("qwen4_qsa_gather.zig");' 'const qa = @import("qwen4_qsa_attn.zig");' 'const qc = @import("qwen4_common.zig");' 'pub fn ok() void { _ = qs; _ = qsl; _ = qg; _ = qa; _ = qc; }' > "$TMP/t/src/qwen4/qwen4_qsa.zig"
printf '%s\n' 'const qc = @import("qwen4_common.zig");' 'pub fn ok() void { _ = qc; }' > "$TMP/t/src/qwen4/qwen4_plan_exec.zig"
printf '%s\n' 'const qc = @import("qwen4_common.zig");' 'const qk = @import("qwen4_attn_kernels.zig");' 'const qg = @import("qwen4_gdn.zig");' 'pub fn ok() void { _ = qc; _ = qk; _ = qg; }' > "$TMP/t/src/qwen4/qwen4_attn.zig"
printf '%s\n' 'const qc = @import("qwen4_common.zig");' 'const qh = @import("qwen4_hc.zig");' 'pub fn ok() void { _ = qc; _ = qh; }' > "$TMP/t/src/qwen4/qwen4_moe.zig"
printf '%s\n' 'const qc = @import("qwen4_common.zig");' 'const qa = @import("qwen4_attn.zig");' 'const qm = @import("qwen4_moe.zig");' 'const qp = @import("qwen4_plan_exec.zig");' 'pub fn ok() void { _ = qc; _ = qa; _ = qm; _ = qp; }' > "$TMP/t/src/qwen4/qwen4_mtp.zig"
printf '%s\n' 'const qp = @import("qwen4_plan_exec.zig");' 'pub fn ok() void { _ = qp; }' > "$TMP/t/src/qwen4/qwen4_forward.zig"
printf '%s\n' 'const qc = @import("qwen4_common.zig");' 'pub fn ok() void { _ = qc; }' > "$TMP/t/src/qwen4/qwen4_hc.zig"
printf '%s\n' 'const qk = @import("qwen4_attn_kernels.zig");' 'pub fn ok() void { _ = qk; }' > "$TMP/t/src/qwen4/metallib.zig"
printf '%s\n' 'const qf = @import("qwen4_forward.zig");' 'pub fn ok() void { _ = qf; }' > "$TMP/t/src/qwen4/qwen4_sched.zig"
expect_green "valid acyclic ssm_cache, 4-tier QSA DAG, plan_exec, and qwen4 forward leaf DAG"

# rule exl3-layer-import
tree
mkdir -p "$TMP/t/src/exl3"
printf '%s\n' 'const exl3 = @import("expert_exl3.zig");' 'pub fn f() void { _ = exl3; }' > "$TMP/t/src/exl3/kernels_source_f16.zig"
expect_red "exl3 Tier-0 source_f16 import of expert_exl3.zig" 'src/exl3/kernels_source_f16.zig:1:14 \[exl3-layer-import\] -: forbidden @import("expert_exl3.zig")'

tree
mkdir -p "$TMP/t/src/exl3"
printf '%s\n' 'const mlx = @import("mlx_host");' 'pub fn f() void { _ = mlx; }' > "$TMP/t/src/exl3/kernels_source_i8.zig"
expect_red "exl3 Tier-1 source_i8 import of mlx_host" 'src/exl3/kernels_source_i8.zig:1:13 \[exl3-layer-import\] -: forbidden @import("mlx_host")'

tree
mkdir -p "$TMP/t/src/exl3"
printf '%s\n' 'const i8s = @import("kernels_source_i8.zig");' 'pub fn f() void { _ = i8s; }' > "$TMP/t/src/exl3/kernels_source_fused.zig"
expect_red "exl3 Tier-1 source_fused lateral import of source_i8" 'src/exl3/kernels_source_fused.zig:1:13 \[exl3-layer-import\] -: forbidden @import("kernels_source_i8.zig")'

tree
mkdir -p "$TMP/t/src/exl3"
printf '%s\n' 'const rg = @import("rate_groups.zig");' 'pub fn f() void { _ = rg; }' > "$TMP/t/src/exl3/rate_groups_kernels.zig"
expect_red "exl3 rate_groups_kernels upward import of rate_groups.zig" 'src/exl3/rate_groups_kernels.zig:1:12 \[exl3-layer-import\] -: forbidden @import("rate_groups.zig")'

tree
mkdir -p "$TMP/t/src/exl3"
printf '%s\n' 'const exl3 = @import("expert_exl3.zig");' 'pub fn f() void { _ = exl3; }' > "$TMP/t/src/exl3/policy.zig"
expect_red "exl3 policy leaf import of expert_exl3.zig" 'src/exl3/policy.zig:1:14 \[exl3-layer-import\] -: forbidden @import("expert_exl3.zig")'

tree
mkdir -p "$TMP/t/src/exl3"
printf '%s\n' 'const pr = @import("project_rows.zig");' 'pub fn f() void { _ = pr; }' > "$TMP/t/src/exl3/expert_exl3_kernels.zig"
expect_red "exl3 expert_exl3_kernels cycle import of project_rows.zig" 'src/exl3/expert_exl3_kernels.zig:1:12 \[exl3-layer-import\] -: forbidden @import("project_rows.zig")'

tree
mkdir -p "$TMP/t/src/exl3"
printf '%s\n' 'const prd = @import("project_rows_dispatch.zig");' 'pub fn f() void { _ = prd; }' > "$TMP/t/src/exl3/expert_exl3_kernels.zig"
expect_red "exl3 expert_exl3_kernels cycle import of project_rows_dispatch.zig" 'src/exl3/expert_exl3_kernels.zig:1:13 \[exl3-layer-import\] -: forbidden @import("project_rows_dispatch.zig")'

tree
mkdir -p "$TMP/t/src/exl3"
printf '%s\n' 'const mlx = @import("mlx_host");' 'pub fn f() void { _ = mlx; }' > "$TMP/t/src/exl3/project_rows_source.zig"
expect_red "exl3 project_rows_source leaf import of mlx_host" 'src/exl3/project_rows_source.zig:1:13 \[exl3-layer-import\] -: forbidden @import("mlx_host")'

tree
mkdir -p "$TMP/t/src/exl3"
printf '%s\n' 'const prt = @import("project_rows_test.zig");' 'pub fn f() void { _ = prt; }' > "$TMP/t/src/exl3/rate_groups.zig"
expect_red "exl3 rate_groups import of project_rows_test.zig" 'src/exl3/rate_groups.zig:1:13 \[exl3-layer-import\] -: forbidden @import("project_rows_test.zig")'

tree
mkdir -p "$TMP/t/src/exl3"
printf '%s\n' 'const m = @import("../qwen4/qwen4_model.zig");' 'pub fn f() void { _ = m; }' > "$TMP/t/src/exl3/rate_groups.zig"
expect_red "exl3 rate_groups import of arch folder" 'src/exl3/rate_groups.zig:1:11 \[exl3-layer-import\] -: forbidden @import("../qwen4/qwen4_model.zig")'

tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const rg = @import("metallib_exl3_rg.zig");' 'pub fn f() void { _ = rg; }' > "$TMP/t/src/tensor/metallib_exl3_dense.zig"
expect_red "metallib_exl3_dense lateral import of metallib_exl3_rg.zig" 'src/tensor/metallib_exl3_dense.zig:1:12 \[exl3-layer-import\] -: forbidden @import("metallib_exl3_rg.zig")'

tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const top = @import("metallib_exl3.zig");' 'pub fn f() void { _ = top; }' > "$TMP/t/src/tensor/metallib_exl3_common.zig"
expect_red "metallib_exl3_common upward import of metallib_exl3.zig" 'src/tensor/metallib_exl3_common.zig:1:13 \[exl3-layer-import\] -: forbidden @import("metallib_exl3.zig")'

tree
mkdir -p "$TMP/t/src/tensor"
printf '%s\n' 'const arch = @import("../dsv41/metallib.zig");' 'pub fn f() void { _ = arch; }' > "$TMP/t/src/tensor/metallib_exl3.zig"
expect_red "metallib_exl3 import of arch metallib" 'src/tensor/metallib_exl3.zig:1:14 \[exl3-layer-import\] -: forbidden @import("../dsv41/metallib.zig")'

tree
mkdir -p "$TMP/t/src/exl3" "$TMP/t/src/tensor"
printf '%s\n' 'const std = @import("std");' 'pub fn ok() usize { return @sizeOf(std.mem.Allocator); }' > "$TMP/t/src/exl3/kernels_source_f16.zig"
printf '%s\n' 'const f16 = @import("kernels_source_f16.zig");' 'pub fn ok() void { _ = f16; }' > "$TMP/t/src/exl3/kernels_source_i8.zig"
printf '%s\n' 'const f16 = @import("kernels_source_f16.zig");' 'pub fn ok() void { _ = f16; }' > "$TMP/t/src/exl3/kernels_source_fused.zig"
printf '%s\n' 'const f16 = @import("kernels_source_f16.zig");' 'const i8s = @import("kernels_source_i8.zig");' 'const fsd = @import("kernels_source_fused.zig");' 'pub fn ok() void { _ = f16; _ = i8s; _ = fsd; }' > "$TMP/t/src/exl3/rate_groups_kernels.zig"
printf '%s\n' 'const dev = @import("sushi_device");' 'pub fn ok() void { _ = dev; }' > "$TMP/t/src/exl3/policy.zig"
printf '%s\n' 'const f16 = @import("kernels_source_f16.zig");' 'const pol = @import("policy.zig");' 'pub fn ok() void { _ = f16; _ = pol; }' > "$TMP/t/src/exl3/expert_exl3_kernels.zig"
printf '%s\n' 'const rgk = @import("rate_groups_kernels.zig");' 'const k = @import("expert_exl3_kernels.zig");' 'pub fn ok() void { _ = rgk; _ = k; }' > "$TMP/t/src/exl3/rate_groups.zig"
printf '%s\n' 'const c = @import("metallib_custom.zig");' 'const e = @import("sushi_exl3");' 'pub fn ok() void { _ = c; _ = e; }' > "$TMP/t/src/tensor/metallib_exl3_common.zig"
printf '%s\n' 'const cm = @import("metallib_exl3_common.zig");' 'pub fn ok() void { _ = cm; }' > "$TMP/t/src/tensor/metallib_exl3_dense.zig"
printf '%s\n' 'const cm = @import("metallib_exl3_common.zig");' 'const d = @import("metallib_exl3_dense.zig");' 'pub fn ok() void { _ = cm; _ = d; }' > "$TMP/t/src/tensor/metallib_exl3.zig"
expect_green "valid acyclic EXL3 source/policy/dispatch/rate_groups and metallib_exl3 DAG imports"

# rule bills-leaf-import
tree
mkdir -p "$TMP/t/src/billing"
printf '%s\n' 'const br = @import("refusal.zig");' 'pub fn f() void { _ = br; }' > "$TMP/t/src/billing/machine.zig"
expect_red "billing/machine upward import of refusal.zig" 'src/billing/machine.zig:1:12 \[bills-leaf-import\] -: forbidden leaf @import("refusal.zig")'

tree
mkdir -p "$TMP/t/src/billing"
printf '%s\n' 'const bl = @import("ledger_plan.zig");' 'pub fn f() void { _ = bl; }' > "$TMP/t/src/billing/policy.zig"
expect_red "billing/policy upward import of ledger_plan.zig" 'src/billing/policy.zig:1:12 \[bills-leaf-import\] -: forbidden leaf @import("ledger_plan.zig")'

tree
mkdir -p "$TMP/t/src/billing"
printf '%s\n' 'const bm = @import("legacy_mlx.zig");' 'pub fn f() void { _ = bm; }' > "$TMP/t/src/billing/ledger_plan.zig"
expect_red "billing/ledger_plan upward import of legacy_mlx.zig" 'src/billing/ledger_plan.zig:1:12 \[bills-leaf-import\] -: forbidden leaf @import("legacy_mlx.zig")'

tree
mkdir -p "$TMP/t/src/billing"
printf '%s\n' 'const b = @import("root.zig");' 'pub fn f() void { _ = b; }' > "$TMP/t/src/billing/budget.zig"
expect_red "billing/budget upward import of root.zig" 'src/billing/budget.zig:1:11 \[bills-leaf-import\] -: forbidden leaf @import("root.zig")'

tree
mkdir -p "$TMP/t/src/billing"
printf '%s\n' 'const sb = @import("budget.zig");' 'pub fn f() void { _ = sb; }' > "$TMP/t/src/billing/legacy_mlx.zig"
expect_red "billing/legacy_mlx upward import of budget.zig" 'src/billing/legacy_mlx.zig:1:12 \[bills-leaf-import\] -: forbidden leaf @import("budget.zig")'

tree
mkdir -p "$TMP/t/src/billing"
printf '%s\n' 'const ml = @import("../model_load.zig");' 'const sch = @import("../scheduler.zig");' 'const srv = @import("../server.zig");' 'pub fn f() void { _ = ml; _ = sch; _ = srv; }' > "$TMP/t/src/billing/policy.zig"
expect_red "billing/policy import of model_load.zig" 'src/billing/policy.zig:1:12 \[bills-leaf-import\] -: forbidden leaf @import("../model_load.zig")'
expect_red "billing/policy import of scheduler.zig" 'src/billing/policy.zig:2:13 \[bills-leaf-import\] -: forbidden leaf @import("../scheduler.zig")'
expect_red "billing/policy import of server.zig" 'src/billing/policy.zig:3:13 \[bills-leaf-import\] -: forbidden leaf @import("../server.zig")'

tree
mkdir -p "$TMP/t/src/billing"
printf '%s\n' 'const ml = @import("../model_load/plan.zig");' 'pub fn f() void { _ = ml; }' > "$TMP/t/src/billing/ledger_plan.zig"
expect_red "billing/ledger_plan import of model_load/* leaf" 'src/billing/ledger_plan.zig:1:12 \[bills-leaf-import\] -: forbidden leaf @import("../model_load/plan.zig")'

tree
mkdir -p "$TMP/t/src/billing"
printf '%s\n' 'const d = @import("../myarch/myarch_bill.zig");' 'pub fn f() void { _ = d; }' > "$TMP/t/src/billing/refusal.zig"
expect_red "billing/refusal import of concrete arch folder" 'src/billing/refusal.zig:1:11 \[bills-leaf-import\] -: forbidden leaf @import("../myarch/myarch_bill.zig")'

tree
mkdir -p "$TMP/t/src/billing"
printf '%s\n' 'test "root" { _ = @import("billing/policy.zig"); }' > "$TMP/t/src/tests.zig"
printf '%s\n' 'test "bad" {' '    _ = @import("../billing/root.zig");' '}' > "$TMP/t/src/billing/policy.zig"
expect_red "billing/policy test relative upward import of billing/root.zig" 'src/billing/policy.zig:2:9 \[bills-leaf-import\] bad: forbidden leaf @import("../billing/root.zig")'

tree
mkdir -p "$TMP/t/src/billing"
printf '%s\n' 'const std = @import("std");' 'pub fn ok() void { _ = std; }' > "$TMP/t/src/billing/ledger.zig"
printf '%s\n' 'const std = @import("std");' 'pub fn ok() void { _ = std; }' > "$TMP/t/src/billing/residency.zig"
printf '%s\n' 'const l = @import("ledger.zig");' 'pub fn ok() void { _ = l; }' > "$TMP/t/src/billing/machine.zig"
printf '%s\n' 'const m = @import("machine.zig");' 'pub fn ok() void { _ = m; }' > "$TMP/t/src/billing/refusal.zig"
printf '%s\n' 'const m = @import("machine.zig");' 'const r = @import("refusal.zig");' 'pub fn ok() void { _ = m; _ = r; }' > "$TMP/t/src/billing/policy.zig"
printf '%s\n' 'const m = @import("machine.zig");' 'const p = @import("policy.zig");' 'pub fn ok() void { _ = m; _ = p; }' > "$TMP/t/src/billing/ledger_plan.zig"
printf '%s\n' 'const m = @import("machine.zig");' 'const p = @import("policy.zig");' 'const l = @import("ledger_plan.zig");' 'pub fn ok() void { _ = m; _ = p; _ = l; }' > "$TMP/t/src/billing/legacy_mlx.zig"
printf '%s\n' 'const p = @import("policy.zig");' 'const x = @import("legacy_mlx.zig");' 'pub fn ok() void { _ = p; _ = x; }' > "$TMP/t/src/billing/fixtures_test.zig"
printf '%s\n' 'const m = @import("machine.zig");' 'const r = @import("refusal.zig");' 'const p = @import("policy.zig");' 'const l = @import("ledger_plan.zig");' 'const x = @import("legacy_mlx.zig");' 'const f = @import("fixtures_test.zig");' 'pub fn ok() void { _ = m; _ = r; _ = p; _ = l; _ = x; _ = f; }' > "$TMP/t/src/billing/budget.zig"
printf '%s\n' 'const m = @import("machine.zig");' 'const r = @import("refusal.zig");' 'const p = @import("policy.zig");' 'const l = @import("ledger_plan.zig");' 'const x = @import("legacy_mlx.zig");' 'pub fn ok() void { _ = m; _ = r; _ = p; _ = l; _ = x; }' > "$TMP/t/src/billing/root.zig"
expect_green "valid strict acyclic src/billing/ DAG across all leaf ranks and billing/root.zig"

tree
mkdir -p "$TMP/t/src/billing" "$TMP/t/src/hy4flash" "$TMP/t/src/qwen4" "$TMP/t/src/dsv41" "$TMP/t/src/step5"
printf '%s\n' 'const bm = @import("billing/legacy_mlx.zig");' 'pub fn f() void { _ = bm; }' > "$TMP/t/src/cooler_warm.zig"
printf '%s\n' 'const bm = @import("../billing/legacy_mlx.zig");' 'pub fn f() void { _ = bm; }' > "$TMP/t/src/qwen4/qwen4_bill.zig"
printf '%s\n' 'const bm = @import("../billing/legacy_mlx.zig");' 'pub fn f() void { _ = bm; }' > "$TMP/t/src/dsv41/dsv41_config.zig"
printf '%s\n' 'const bm = @import("../billing/legacy_mlx.zig");' 'pub fn f() void { _ = bm; }' > "$TMP/t/src/hy4flash/hy4_ledger.zig"
printf '%s\n' 'const bm = @import("../billing/legacy_mlx.zig");' 'pub fn f() void { _ = bm; }' > "$TMP/t/src/hy4flash/hy4_media.zig"
printf '%s\n' 'const bm = @import("../billing/legacy_mlx.zig");' 'pub fn f() void { _ = bm; }' > "$TMP/t/src/step5/step5_bill.zig"
printf '%s\n' 'const bm = @import("../billing/legacy_mlx.zig");' 'pub fn f() void { _ = bm; }' > "$TMP/t/src/step5/step5_media.zig"
printf '%s\n' 'test "bad" { _ = @import("legacy_mlx.zig"); }' > "$TMP/t/src/billing/static_bill.zig"
printf '%s\n' 'const bm = @import("../billing/legacy_mlx.zig");' 'pub fn f() void { _ = bm; }' > "$TMP/t/src/dsv41/dsv41_stream.zig"
expect_red "cooler_warm import of billing/legacy_mlx.zig" 'src/cooler_warm.zig:1:12 \[bills-leaf-import\] -: forbidden Cooler @import("billing/legacy_mlx.zig")'
expect_red "qwen4_bill import of billing/legacy_mlx.zig" 'src/qwen4/qwen4_bill.zig:1:12 \[bills-leaf-import\] -: forbidden Cooler @import("../billing/legacy_mlx.zig")'
expect_red "dsv41_config import of billing/legacy_mlx.zig" 'src/dsv41/dsv41_config.zig:1:12 \[bills-leaf-import\] -: forbidden Cooler @import("../billing/legacy_mlx.zig")'
expect_red "hy4_ledger import of billing/legacy_mlx.zig" 'src/hy4flash/hy4_ledger.zig:1:12 \[bills-leaf-import\] -: forbidden Cooler @import("../billing/legacy_mlx.zig")'
expect_red "hy4_media import of billing/legacy_mlx.zig" 'src/hy4flash/hy4_media.zig:1:12 \[bills-leaf-import\] -: forbidden Cooler @import("../billing/legacy_mlx.zig")'
expect_red "step5_bill import of billing/legacy_mlx.zig" 'src/step5/step5_bill.zig:1:12 \[bills-leaf-import\] -: forbidden Cooler @import("../billing/legacy_mlx.zig")'
expect_red "step5_media import of billing/legacy_mlx.zig" 'src/step5/step5_media.zig:1:12 \[bills-leaf-import\] -: forbidden Cooler @import("../billing/legacy_mlx.zig")'
expect_red "billing/static_bill test import of legacy_mlx.zig" 'src/billing/static_bill.zig:1:18 \[bills-leaf-import\] bad: forbidden Cooler @import("legacy_mlx.zig")'
expect_red "dsv41_stream prod import of billing/legacy_mlx.zig" 'src/dsv41/dsv41_stream.zig:1:12 \[bills-leaf-import\] -: forbidden Cooler @import("../billing/legacy_mlx.zig")'

tree
mkdir -p "$TMP/t/src/hy4flash" "$TMP/t/src/qwen4" "$TMP/t/src/dsv41" "$TMP/t/src/step5"
printf '%s\n' 'const bp = @import("billing/policy.zig");' 'const bl = @import("billing/ledger_plan.zig");' 'pub fn ok() void { _ = bp; _ = bl; }' > "$TMP/t/src/cooler_warm.zig"
printf '%s\n' 'const bp = @import("../billing/policy.zig");' 'pub fn ok() void { _ = bp; }' > "$TMP/t/src/qwen4/qwen4_bill.zig"
printf '%s\n' 'const bp = @import("../billing/policy.zig");' 'pub fn ok() void { _ = bp; }' > "$TMP/t/src/dsv41/dsv41_config.zig"
printf '%s\n' 'const bp = @import("../billing/policy.zig");' 'pub fn ok() void { _ = bp; }' > "$TMP/t/src/hy4flash/hy4_ledger.zig"
printf '%s\n' 'const bm = @import("../billing/legacy_mlx.zig");' 'pub fn ok() void { _ = bm; }' > "$TMP/t/src/hy4flash/hy4_ledger_test.zig"
printf '%s\n' 'const bp = @import("../billing/policy.zig");' 'pub fn ok() void { _ = bp; }' > "$TMP/t/src/step5/step5_bill.zig"
printf '%s\n' 'const bm = @import("../billing/legacy_mlx.zig");' 'pub fn ok() void { _ = bm; }' > "$TMP/t/src/step5/step5_plan_test.zig"
printf '%s\n' 'test "root" { _ = @import("dsv41/dsv41_stream.zig"); _ = @import("hy4flash/hy4_ledger_test.zig"); _ = @import("step5/step5_plan_test.zig"); }' > "$TMP/t/src/tests.zig"
printf '%s\n' 'test "ok" { const bm = @import("../billing/legacy_mlx.zig"); _ = bm; }' > "$TMP/t/src/dsv41/dsv41_stream.zig"
expect_green "live Cooler modules using billing/policy & billing/ledger_plan, *_test.zig and dsv41_stream inline test stay green"

tree
mkdir -p "$TMP/t/src/billing"
printf '%s\n' \
  'const bp = @import("policy.zig");' \
  'const bl = @import("ledger_plan.zig");' \
  'const bm = @import("legacy_mlx.zig");' \
  'pub const launch_state = @import("../server_state.zig");' \
  'pub const WarmPrefix = bp.WarmPrefix;' \
  'pub const FLOOR: u64 = @import("legacy_mlx.zig").FLOOR;' \
  'pub fn fwdVal(x: u32) u32 { return bp.fwdVal(x); }' \
  'pub fn fwdVoid() void { bp.fwdVoid(); }' \
  'pub fn fwdTry(x: u32) !u32 { return try bl.fwdTry(x); }' \
  'pub fn fwdInline(x: u32) u32 { return @import("legacy_mlx.zig").fwdInline(x); }' \
  'pub fn useBm() void { _ = bm; }' > "$TMP/t/src/billing/root.zig"
expect_red "billing/root.zig pub const server_state re-export" 'src/billing/root.zig:4:11 \[bills-leaf-import\] launch_state: forbidden re-export shim'
expect_red "billing/root.zig pub const leaf symbol re-export" 'src/billing/root.zig:5:11 \[bills-leaf-import\] WarmPrefix: forbidden re-export shim'
expect_red "billing/root.zig pub const inline @import symbol re-export" 'src/billing/root.zig:6:11 \[bills-leaf-import\] FLOOR: forbidden re-export shim'
expect_red "billing/root.zig pub fn value forwarder shim" 'src/billing/root.zig:7:8 \[bills-leaf-import\] fwdVal: forbidden forwarder shim'
expect_red "billing/root.zig pub fn void forwarder shim" 'src/billing/root.zig:8:8 \[bills-leaf-import\] fwdVoid: forbidden forwarder shim'
expect_red "billing/root.zig pub fn try forwarder shim" 'src/billing/root.zig:9:8 \[bills-leaf-import\] fwdTry: forbidden forwarder shim'
expect_red "billing/root.zig pub fn inline @import forwarder shim" 'src/billing/root.zig:10:8 \[bills-leaf-import\] fwdInline: forbidden forwarder shim'

tree
mkdir -p "$TMP/t/src/billing"
printf '%s\n' \
  'const bp = @import("policy.zig");' \
  'const bl = @import("ledger_plan.zig");' \
  'const bm = @import("legacy_mlx.zig");' \
  'pub const Pick = struct { x: u32 };' \
  'fn helper(x: u32) u32 { return bp.a(x); }' \
  'pub fn combine(x: u32) u32 { return bl.a(x) orelse bm.b(x); }' \
  'pub fn bound(x: u32) u32 { return bp.headroom(x).bound(); }' \
  'pub fn multi(x: u32) u32 { const y = bp.a(x); return bm.b(y); }' \
  'pub fn local(x: u32) u32 { return helper(x); }' > "$TMP/t/src/billing/root.zig"
expect_green "genuine coordinator declarations in billing/root.zig stay green"

tree
mkdir -p "$TMP/t/src/billing"
printf '%s\n' 'const gm = @import("../gpu_mem.zig");' 'pub fn f() void { _ = gm; }' > "$TMP/t/src/billing/ledger.zig"
printf '%s\n' 'const gm = @import("../gpu_mem.zig");' 'pub fn f() void { _ = gm; }' > "$TMP/t/src/billing/residency.zig"
expect_red "billing/ledger rank-0 must stay std-only" 'src/billing/ledger.zig:1:12 \[bills-leaf-import\] -: forbidden leaf @import("../gpu_mem.zig")'
expect_red "billing/residency rank-0 must stay std-only" 'src/billing/residency.zig:1:12 \[bills-leaf-import\] -: forbidden leaf @import("../gpu_mem.zig")'

tree
mkdir -p "$TMP/t/src/billing"
printf '%s\n' 'const bm = @import("../bills_mlx.zig");' 'pub fn f() void { _ = bm; }' > "$TMP/t/src/billing/ledger_plan.zig"
printf '%s\n' 'const bp = @import("../bills_policy.zig");' 'pub fn f() void { _ = bp; }' > "$TMP/t/src/billing/machine.zig"
printf '%s\n' 'const bp = @import("../bills_policy.zig");' 'pub const WarmPrefix = bp.WarmPrefix;' > "$TMP/t/src/billing/root.zig"
expect_red "billing/ledger_plan cannot bypass MLX isolation via ../bills_mlx.zig" 'src/billing/ledger_plan.zig:1:12 \[bills-leaf-import\] -: forbidden leaf @import("../bills_mlx.zig")'
expect_red "billing/machine cannot bypass DAG via ../bills_policy.zig" 'src/billing/machine.zig:1:12 \[bills-leaf-import\] -: forbidden leaf @import("../bills_policy.zig")'
expect_red "billing/root cannot re-export via legacy ../bills_policy.zig bridge" 'src/billing/root.zig:2:11 \[bills-leaf-import\] WarmPrefix: forbidden re-export shim'

tree
mkdir -p "$TMP/t/src/billing"
printf '%s\n' 'const legacy_state = @import("../bills_machine.zig");' 'pub fn ok() void { _ = legacy_state; }' > "$TMP/t/src/billing/machine.zig"
printf '%s\n' 'const legacy_policy = @import("../bills_policy.zig");' 'pub fn ok() void { _ = legacy_policy; }' > "$TMP/t/src/billing/policy.zig"
expect_red "billing/machine cannot import removed ../bills_machine.zig bridge" 'src/billing/machine.zig:1:22 \[bills-leaf-import\] -: forbidden leaf @import("../bills_machine.zig")'
expect_red "billing/policy cannot import removed ../bills_policy.zig bridge" 'src/billing/policy.zig:1:23 \[bills-leaf-import\] -: forbidden leaf @import("../bills_policy.zig")'

# rule model-load-leaf-import
tree
mkdir -p "$TMP/t/src/model_load"
printf '%s\n' 'const ml = @import("../model_load.zig");' 'pub fn f() void { _ = ml; }' > "$TMP/t/src/model_load/weights.zig"
expect_red "model_load leaf upward import of ../model_load.zig" 'src/model_load/weights.zig:1:12 \[model-load-leaf-import\] -: forbidden leaf @import("../model_load.zig")'

tree
mkdir -p "$TMP/t/src/model_load"
printf '%s\n' 'const srv = @import("../server.zig");' 'pub fn f() void { _ = srv; }' > "$TMP/t/src/model_load/warmup.zig"
expect_red "model_load leaf import of ../server.zig" 'src/model_load/warmup.zig:1:13 \[model-load-leaf-import\] -: forbidden leaf @import("../server.zig")'

tree
mkdir -p "$TMP/t/src/model_load"
printf '%s\n' 'const sch = @import("../scheduler.zig");' 'pub fn f() void { _ = sch; }' > "$TMP/t/src/model_load/prefix_attach.zig"
expect_red "model_load leaf import of ../scheduler.zig" 'src/model_load/prefix_attach.zig:1:13 \[model-load-leaf-import\] -: forbidden leaf @import("../scheduler.zig")'

tree
mkdir -p "$TMP/t/src/model_load"
printf '%s\n' 'const m = @import("../myarch/myarch_load.zig");' 'pub fn f() void { _ = m; }' > "$TMP/t/src/model_load/streaming.zig"
expect_red "model_load leaf import of concrete arch folder" 'src/model_load/streaming.zig:1:11 \[model-load-leaf-import\] -: forbidden leaf @import("../myarch/myarch_load.zig")'

tree
mkdir -p "$TMP/t/src/model_load"
printf '%s\n' 'const mlx = @import("../mlx.zig");' 'pub fn f() void { _ = mlx; }' > "$TMP/t/src/model_load/settings.zig"
expect_red "host-tier model_load/settings.zig import of ../mlx.zig" 'src/model_load/settings.zig:1:13 \[model-load-leaf-import\] -: forbidden leaf @import("../mlx.zig")'

tree
mkdir -p "$TMP/t/src/model_load"
printf '%s\n' 'const w = @import("weights.zig");' 'pub fn f() void { _ = w; }' > "$TMP/t/src/model_load/settings.zig"
expect_red "host-tier model_load/settings.zig import of sibling weights.zig" 'src/model_load/settings.zig:1:11 \[model-load-leaf-import\] -: forbidden leaf @import("weights.zig")'

tree
mkdir -p "$TMP/t/src/model_load"
printf '%s\n' 'const c = @import("cooler_lifecycle.zig");' 'pub fn f() void { _ = c; }' > "$TMP/t/src/model_load/weights.zig"
expect_red "Tier-1 model_load/weights.zig upward import of cooler_lifecycle.zig" 'src/model_load/weights.zig:1:11 \[model-load-leaf-import\] -: forbidden leaf @import("cooler_lifecycle.zig")'

tree
mkdir -p "$TMP/t/src/model_load"
printf '%s\n' 'const w = @import("weights.zig");' 'pub fn f() void { _ = w; }' > "$TMP/t/src/model_load/streaming.zig"
expect_red "Tier-1 model_load/streaming.zig horizontal import of weights.zig" 'src/model_load/streaming.zig:1:11 \[model-load-leaf-import\] -: forbidden leaf @import("weights.zig")'

tree
mkdir -p "$TMP/t/src/model_load"
printf '%s\n' 'const warm = @import("warmup.zig");' 'pub fn f() void { _ = warm; }' > "$TMP/t/src/model_load/cooler_lifecycle.zig"
expect_red "Tier-2 model_load/cooler_lifecycle.zig upward import of warmup.zig" 'src/model_load/cooler_lifecycle.zig:1:14 \[model-load-leaf-import\] -: forbidden leaf @import("warmup.zig")'

tree
mkdir -p "$TMP/t/src/model_load"
printf '%s\n' 'const s = @import("streaming.zig");' 'pub fn f() void { _ = s; }' > "$TMP/t/src/model_load/warmup.zig"
expect_red "Tier-3 model_load/warmup.zig import of streaming.zig" 'src/model_load/warmup.zig:1:11 \[model-load-leaf-import\] -: forbidden leaf @import("streaming.zig")'

tree
mkdir -p "$TMP/t/src/model_load" "$TMP/t/src/other"
printf '%s\n' 'const std = @import("std");' 'const bills = @import("../bills.zig");' 'pub fn ok() void { _ = std; _ = bills; }' > "$TMP/t/src/model_load/settings.zig"
printf '%s\n' 'const s = @import("settings.zig");' 'pub fn ok() void { _ = s; }' > "$TMP/t/src/model_load/weights.zig"
printf '%s\n' 'const s = @import("settings.zig");' 'const w = @import("weights.zig");' 'pub fn ok() void { _ = s; _ = w; }' > "$TMP/t/src/model_load/cooler_lifecycle.zig"
printf '%s\n' 'const s = @import("settings.zig");' 'const w = @import("weights.zig");' 'const c = @import("cooler_lifecycle.zig");' 'pub fn ok() void { _ = s; _ = w; _ = c; }' > "$TMP/t/src/model_load/warmup.zig"
printf '%s\n' 'const ml = @import("../model_load.zig");' 'pub fn ok() void { _ = ml; }' > "$TMP/t/src/other/caller.zig"
expect_green "model_load DAG downward imports and non-leaf model_load import"

# rule server-ingress-layer
tree
printf '%s\n' 'const s = @import("server.zig");' 'pub fn f() void { _ = s; }' > "$TMP/t/src/http_conn.zig"
expect_red "http_conn upward import of server.zig" 'src/http_conn.zig:1:11 \[server-ingress-layer\] -: layer violation @import("server.zig"): rank 2 cannot import rank 9'

tree
printf '%s\n' 'const a = @import("anthropic.zig");' 'pub fn f() void { _ = a; }' > "$TMP/t/src/generation_stream.zig"
expect_red "generation_stream upward import of anthropic.zig" 'src/generation_stream.zig:1:11 \[server-ingress-layer\] -: layer violation @import("anthropic.zig"): rank 6 cannot import rank 8'

tree
printf '%s\n' 'const s = @import("server.zig");' 'pub fn f() void { _ = s; }' > "$TMP/t/src/responses_api.zig"
expect_red "responses_api upward import of server.zig" 'src/responses_api.zig:1:11 \[server-ingress-layer\] -: layer violation @import("server.zig"): rank 8 cannot import rank 9'

tree
printf '%s\n' 'const r = @import("responses_api.zig");' 'pub fn f() void { _ = r; }' > "$TMP/t/src/anthropic.zig"
expect_red "anthropic peer import of responses_api.zig" 'src/anthropic.zig:1:11 \[server-ingress-layer\] -: layer violation @import("responses_api.zig"): rank 8 cannot import rank 8'

tree
printf '%s\n' 'const m = @import("request_media.zig");' 'pub fn f() void { _ = m; }' > "$TMP/t/src/request_policy.zig"
expect_red "request_policy peer import of request_media.zig" 'src/request_policy.zig:1:11 \[server-ingress-layer\] -: layer violation @import("request_media.zig"): rank 5 cannot import rank 5'

tree
printf '%s\n' 'test "root" {' '    _ = @import("http.zig");' '}' > "$TMP/t/src/tests.zig"
printf '%s\n' 'test "bad" {' '    _ = @import("http_conn.zig");' '}' > "$TMP/t/src/http.zig"
expect_red "http test upward import of http_conn.zig" 'src/http.zig:2:9 \[server-ingress-layer\] bad: layer violation @import("http_conn.zig"): rank 1 cannot import rank 2'

tree
printf '%s\n' 'const mlx = @import("mlx.zig");' 'pub fn f() void { _ = mlx; }' > "$TMP/t/src/request_arm.zig"
expect_red "request_arm host-leaf MLX import" 'src/request_arm.zig:1:13 \[server-ingress-layer\] -: forbidden runtime @import("mlx.zig"): host-tier leaf src/request_arm.zig must stay MLX/engine-free'

tree
printf '%s\n' 'const sched = @import("scheduler.zig");' 'pub fn f() void { _ = sched; }' > "$TMP/t/src/web_tools.zig"
expect_red "web_tools host-leaf scheduler import" 'src/web_tools.zig:1:15 \[server-ingress-layer\] -: forbidden runtime @import("scheduler.zig"): host-tier leaf src/web_tools.zig must stay MLX/engine-free'

tree
printf '%s\n' 'const gm = @import("gpu_mem.zig");' 'pub fn f() void { _ = gm; }' > "$TMP/t/src/http.zig"
expect_red "http host-leaf gpu_mem import" 'src/http.zig:1:12 \[server-ingress-layer\] -: forbidden runtime @import("gpu_mem.zig"): host-tier leaf src/http.zig must stay MLX/engine-free'

tree
printf '%s\n' 'const hc = @import("http_conn.zig");' 'pub fn f() void { _ = hc; }' > "$TMP/t/src/http_routes.zig"
expect_red "http_routes upward import of http_conn.zig" 'src/http_routes.zig:1:12 \[server-ingress-layer\] -: layer violation @import("http_conn.zig"): rank 0 cannot import rank 2'

tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'const mlx = @import("../mlx.zig");' 'pub fn f() void { _ = mlx; }' > "$TMP/t/src/text/json_text.zig"
expect_red "json_text host-leaf MLX import" 'src/text/json_text.zig:1:13 \[server-ingress-layer\] -: forbidden runtime @import("../mlx.zig"): host-tier leaf src/text/json_text.zig must stay MLX/engine-free'

tree
printf '%s\n' 'const cc = @import("chat_completions.zig");' 'pub fn f() void { _ = cc; }' > "$TMP/t/src/request_ingress.zig"
expect_red "request_ingress upward import of chat_completions.zig" 'src/request_ingress.zig:1:12 \[server-ingress-layer\] -: layer violation @import("chat_completions.zig"): rank 7 cannot import rank 8'

tree
printf '%s\n' 'pub fn jsonEscape() void {}' > "$TMP/t/src/http.zig"
expect_red "duplicate JSON escaper fn in http.zig" 'src/http.zig:1:8 \[server-ingress-layer\] jsonEscape: duplicate JSON escaper fn jsonEscape: consolidate into src/text/json_text.zig'

tree
printf '%s\n' 'pub const ROUTE_PATHS = [_][]const u8{"/health"};' 'pub fn f() []const []const u8 { return &ROUTE_PATHS; }' > "$TMP/t/src/http_conn.zig"
expect_red "duplicate HTTP route table in http_conn.zig" 'src/http_conn.zig:1:11 \[server-ingress-layer\] -: duplicate HTTP route table ROUTE_PATHS: single-source routes in src/http_routes.zig'

tree
printf '%s\n' 'const ra = @import("request_admission.zig");' 'pub fn handle() void { ra.checkAttentionMemory(); }' > "$TMP/t/src/chat_completions.zig"
expect_red "direct admit-and-arm bypass in L8 chat_completions.zig" 'src/chat_completions.zig:2:27 \[server-ingress-layer\] handle: direct call checkAttentionMemory(\.\.\.) in L8 surface: route through src/request_ingress.zig'

tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'pub fn ok() void {}' > "$TMP/t/src/server_state.zig"
printf '%s\n' 'pub fn jsonEscape() void {}' > "$TMP/t/src/text/json_text.zig"
printf '%s\n' 'pub const ROUTE_PATHS = [_][]const u8{"/health"};' 'pub fn ok() []const []const u8 { return &ROUTE_PATHS; }' > "$TMP/t/src/http_routes.zig"
printf '%s\n' 'const ss = @import("server_state.zig");' 'const jt = @import("text/json_text.zig");' 'pub const jsonEscape = jt.jsonEscape;' 'pub fn ok() void { _ = ss; _ = jt; }' > "$TMP/t/src/http.zig"
printf '%s\n' 'const h = @import("http.zig");' 'const hr = @import("http_routes.zig");' 'pub fn ok() void { _ = h; _ = hr; }' > "$TMP/t/src/http_conn.zig"
printf '%s\n' 'const h = @import("http.zig");' 'pub fn ok() void { _ = h; }' > "$TMP/t/src/request_arm.zig"
printf '%s\n' 'const hc = @import("http_conn.zig");' 'const ss = @import("server_state.zig");' 'pub fn ok() void { _ = hc; _ = ss; }' > "$TMP/t/src/web_tools.zig"
printf '%s\n' 'const ra = @import("request_arm.zig");' 'const hc = @import("http_conn.zig");' 'pub fn ok() void { _ = ra; _ = hc; }' > "$TMP/t/src/request_admission.zig"
printf '%s\n' 'const ra = @import("request_admission.zig");' 'pub fn ok() void { _ = ra; }' > "$TMP/t/src/generation_stream.zig"
printf '%s\n' 'const gs = @import("generation_stream.zig");' 'const ra = @import("request_admission.zig");' 'pub fn admitAndArm() void { _ = gs; _ = ra; }' > "$TMP/t/src/request_ingress.zig"
printf '%s\n' 'const gs = @import("generation_stream.zig");' 'const ri = @import("request_ingress.zig");' 'pub fn ok() void { _ = gs; ri.admitAndArm(); }' > "$TMP/t/src/chat_completions.zig"
printf '%s\n' 'const cc = @import("chat_completions.zig");' 'const wt = @import("web_tools.zig");' 'const hr = @import("http_routes.zig");' 'pub fn ok() void { _ = cc; _ = wt; _ = hr; }' > "$TMP/t/src/server.zig"
expect_green "valid acyclic server-ingress-layer DAG imports"

# rule arch-model-leaf-import
tree
mkdir -p "$TMP/t/src/dsv41"
printf '%s\n' 'const m = @import("dsv41_model.zig");' 'pub fn f() void { _ = m; }' > "$TMP/t/src/dsv41/dsv41_weights.zig"
expect_red "dsv41_weights Tier-0 upward import of dsv41_model.zig" 'src/dsv41/dsv41_weights.zig:1:11 \[arch-model-leaf-import\] -: forbidden leaf @import("dsv41_model.zig")'

tree
mkdir -p "$TMP/t/src/dsv41"
printf '%s\n' 'const moe = @import("dsv41_moe.zig");' 'pub fn f() void { _ = moe; }' > "$TMP/t/src/dsv41/dsv41_mla.zig"
expect_red "dsv41_mla Tier-1 peer import of dsv41_moe.zig" 'src/dsv41/dsv41_mla.zig:1:13 \[arch-model-leaf-import\] -: forbidden leaf @import("dsv41_moe.zig")'

tree
mkdir -p "$TMP/t/src/dsv41"
printf '%s\n' 'const mla = @import("dsv41_mla.zig");' 'pub fn f() void { _ = mla; }' > "$TMP/t/src/dsv41/dsv41_moe.zig"
expect_red "dsv41_moe Tier-1 peer import of dsv41_mla.zig" 'src/dsv41/dsv41_moe.zig:1:13 \[arch-model-leaf-import\] -: forbidden leaf @import("dsv41_mla.zig")'

tree
mkdir -p "$TMP/t/src/dsv41"
printf '%s\n' 'const f = @import("dsv41_forward.zig");' 'const b = @import("dsv41_borrow.zig");' 'pub fn ok() void { _ = f; _ = b; }' > "$TMP/t/src/dsv41/dsv41_model.zig"
expect_red "dsv41_model Tier-2 upward import of dsv41_forward.zig" 'src/dsv41/dsv41_model.zig:1:11 \[arch-model-leaf-import\] -: forbidden leaf @import("dsv41_forward.zig")'
expect_red "dsv41_model Tier-2 cycle import of dsv41_borrow.zig" 'src/dsv41/dsv41_model.zig:2:11 \[arch-model-leaf-import\] -: forbidden leaf @import("dsv41_borrow.zig")'

tree
mkdir -p "$TMP/t/src/dsv41"
printf '%s\n' 'const s = @import("dsv41_snapshot.zig");' 'const w = @import("dsv41_warm.zig");' 'pub fn ok() void { _ = s; _ = w; }' > "$TMP/t/src/dsv41/dsv41_forward.zig"
expect_red "dsv41_forward Tier-3a peer import of dsv41_snapshot.zig" 'src/dsv41/dsv41_forward.zig:1:11 \[arch-model-leaf-import\] -: forbidden leaf @import("dsv41_snapshot.zig")'
expect_red "dsv41_forward Tier-3a upward import of dsv41_warm.zig" 'src/dsv41/dsv41_forward.zig:2:11 \[arch-model-leaf-import\] -: forbidden leaf @import("dsv41_warm.zig")'

tree
mkdir -p "$TMP/t/src/dsv41"
printf '%s\n' 'const f = @import("dsv41_forward.zig");' 'pub fn ok() void { _ = f; }' > "$TMP/t/src/dsv41/dsv41_snapshot.zig"
expect_red "dsv41_snapshot Tier-3a peer import of dsv41_forward.zig" 'src/dsv41/dsv41_snapshot.zig:1:11 \[arch-model-leaf-import\] -: forbidden leaf @import("dsv41_forward.zig")'

tree
mkdir -p "$TMP/t/src/dsv41"
printf '%s\n' 'pub fn ok() void {' '    const w = @import("./dsv41_warm.zig");' '    _ = w;' '}' > "$TMP/t/src/dsv41/dsv41_plan.zig"
expect_red "dsv41_plan upward import of dsv41_warm.zig" 'src/dsv41/dsv41_plan.zig:2:15 \[arch-model-leaf-import\] ok: forbidden leaf @import("./dsv41_warm.zig")'

tree
mkdir -p "$TMP/t/src/hy4flash"
printf '%s\n' 'const kv = @import("hy4_kv.zig");' 'pub fn ok() void { _ = kv; }' > "$TMP/t/src/hy4flash/hy4_weights.zig"
expect_red "hy4_weights Tier-0 upward import of hy4_kv.zig" 'src/hy4flash/hy4_weights.zig:1:12 \[arch-model-leaf-import\] -: forbidden leaf @import("hy4_kv.zig")'

tree
mkdir -p "$TMP/t/src/hy4flash"
printf '%s\n' 'const moe = @import("hy4_moe.zig");' 'pub fn ok() void { _ = moe; }' > "$TMP/t/src/hy4flash/hy4_kv.zig"
expect_red "hy4_kv Tier-1 peer import of hy4_moe.zig" 'src/hy4flash/hy4_kv.zig:1:13 \[arch-model-leaf-import\] -: forbidden leaf @import("hy4_moe.zig")'

tree
mkdir -p "$TMP/t/src/hy4flash"
printf '%s\n' 'const kv = @import("hy4_kv.zig");' 'pub fn ok() void { _ = kv; }' > "$TMP/t/src/hy4flash/hy4_moe.zig"
expect_red "hy4_moe Tier-1 peer import of hy4_kv.zig" 'src/hy4flash/hy4_moe.zig:1:12 \[arch-model-leaf-import\] -: forbidden leaf @import("hy4_kv.zig")'

tree
mkdir -p "$TMP/t/src/hy4flash"
printf '%s\n' 'const j = @import("hy4_joined.zig");' 'const d = @import("hy4_dfly.zig");' 'const p = @import("hy4_prefix.zig");' 'pub fn ok() void { _ = j; _ = d; _ = p; }' > "$TMP/t/src/hy4flash/hy4_model.zig"
expect_red "hy4_model Tier-2 upward import of hy4_joined.zig" 'src/hy4flash/hy4_model.zig:1:11 \[arch-model-leaf-import\] -: forbidden leaf @import("hy4_joined.zig")'
expect_red "hy4_model Tier-2 cycle import of hy4_dfly.zig" 'src/hy4flash/hy4_model.zig:2:11 \[arch-model-leaf-import\] -: forbidden leaf @import("hy4_dfly.zig")'
expect_red "hy4_model Tier-2 cycle import of hy4_prefix.zig" 'src/hy4flash/hy4_model.zig:3:11 \[arch-model-leaf-import\] -: forbidden leaf @import("hy4_prefix.zig")'

tree
mkdir -p "$TMP/t/src/hy4flash"
printf '%s\n' 'const w = @import("hy4_warm.zig");' 'const p = @import("hy4_plan.zig");' 'pub fn ok() void { _ = w; _ = p; }' > "$TMP/t/src/hy4flash/hy4_joined.zig"
expect_red "hy4_joined Tier-3a upward import of hy4_warm.zig" 'src/hy4flash/hy4_joined.zig:1:11 \[arch-model-leaf-import\] -: forbidden leaf @import("hy4_warm.zig")'
expect_red "hy4_joined Tier-3a upward import of hy4_plan.zig" 'src/hy4flash/hy4_joined.zig:2:11 \[arch-model-leaf-import\] -: forbidden leaf @import("hy4_plan.zig")'

tree
mkdir -p "$TMP/t/src/hy4flash"
printf '%s\n' 'const w = @import("hy4_warm.zig");' 'pub fn ok() void { _ = w; }' > "$TMP/t/src/hy4flash/hy4_plan.zig"
expect_red "hy4_plan upward import of hy4_warm.zig" 'src/hy4flash/hy4_plan.zig:1:11 \[arch-model-leaf-import\] -: forbidden leaf @import("hy4_warm.zig")'

tree
mkdir -p "$TMP/t/src/dsv41" "$TMP/t/src/hy4flash" "$TMP/t/src/step5"
printf '%s\n' 'const h = @import("../hy4flash/hy4_model.zig");' 'pub fn ok() void { _ = h; }' > "$TMP/t/src/dsv41/dsv41_sched.zig"
printf '%s\n' 'const d = @import("../dsv41/dsv41_model.zig");' 'const s = @import("../step5/step5_model.zig");' 'pub fn ok() void { _ = d; _ = s; }' > "$TMP/t/src/hy4flash/hy4_sched.zig"
printf '%s\n' 'const h = @import("../hy4flash/hy4_model.zig");' 'const d = @import("../dsv41/dsv41_model.zig");' 'pub fn ok() void { _ = h; _ = d; }' > "$TMP/t/src/step5/step5_sched.zig"
expect_red "cross-arch dsv41 importing hy4flash" 'src/dsv41/dsv41_sched.zig:1:11 \[arch-model-leaf-import\] -: forbidden leaf @import("../hy4flash/hy4_model.zig")'
expect_red "cross-arch hy4flash importing dsv41" 'src/hy4flash/hy4_sched.zig:1:11 \[arch-model-leaf-import\] -: forbidden leaf @import("../dsv41/dsv41_model.zig")'
expect_red "cross-arch hy4flash importing step5" 'src/hy4flash/hy4_sched.zig:2:11 \[arch-model-leaf-import\] -: forbidden leaf @import("../step5/step5_model.zig")'
expect_red "cross-arch step5 importing hy4flash" 'src/step5/step5_sched.zig:1:11 \[arch-model-leaf-import\] -: forbidden leaf @import("../hy4flash/hy4_model.zig")'
expect_red "cross-arch step5 importing dsv41" 'src/step5/step5_sched.zig:2:11 \[arch-model-leaf-import\] -: forbidden leaf @import("../dsv41/dsv41_model.zig")'

tree
mkdir -p "$TMP/t/src/dsv41" "$TMP/t/src/hy4flash"
printf '%s\n' 'const srv = @import("../server.zig");' 'pub fn ok() void { _ = srv; }' > "$TMP/t/src/dsv41/dsv41_weights.zig"
printf '%s\n' 'const sch = @import("../scheduler.zig");' 'pub fn ok() void { _ = sch; }' > "$TMP/t/src/hy4flash/hy4_model.zig"
expect_red "dsv41_weights importing server.zig" 'src/dsv41/dsv41_weights.zig:1:13 \[arch-model-leaf-import\] -: forbidden leaf @import("../server.zig")'
expect_red "hy4_model importing scheduler.zig" 'src/hy4flash/hy4_model.zig:1:13 \[arch-model-leaf-import\] -: forbidden leaf @import("../scheduler.zig")'

tree
mkdir -p "$TMP/t/src/dsv41" "$TMP/t/src/hy4flash" "$TMP/t/src/step5"
printf '%s\n' 'const cfg = @import("dsv41_config.zig");' 'pub fn ok() void { _ = cfg; }' > "$TMP/t/src/dsv41/dsv41_weights.zig"
printf '%s\n' 'const w = @import("dsv41_weights.zig");' 'pub fn ok() void { _ = w; }' > "$TMP/t/src/dsv41/dsv41_mla.zig"
printf '%s\n' 'const w = @import("dsv41_weights.zig");' 'pub fn ok() void { _ = w; }' > "$TMP/t/src/dsv41/dsv41_moe.zig"
printf '%s\n' 'const w = @import("dsv41_weights.zig");' 'const a = @import("dsv41_mla.zig");' 'const m = @import("dsv41_moe.zig");' 'const p = @import("dsv41_plan.zig");' 'pub fn ok() void { _ = w; _ = a; _ = m; _ = p; }' > "$TMP/t/src/dsv41/dsv41_model.zig"
printf '%s\n' 'const m = @import("dsv41_model.zig");' 'const a = @import("dsv41_mla.zig");' 'const e = @import("dsv41_moe.zig");' 'pub fn ok() void { _ = m; _ = a; _ = e; }' > "$TMP/t/src/dsv41/dsv41_forward.zig"
printf '%s\n' 'const m = @import("dsv41_model.zig");' 'const e = @import("dsv41_moe.zig");' 'pub fn ok() void { _ = m; _ = e; }' > "$TMP/t/src/dsv41/dsv41_snapshot.zig"
printf '%s\n' 'const m = @import("dsv41_model.zig");' 'const f = @import("dsv41_forward.zig");' 'const s = @import("dsv41_snapshot.zig");' 'const b = @import("dsv41_borrow.zig");' 'const p = @import("dsv41_plan.zig");' 'pub fn ok() void { _ = m; _ = f; _ = s; _ = b; _ = p; }' > "$TMP/t/src/dsv41/dsv41_warm.zig"
printf '%s\n' 'const cfg = @import("hy4_config.zig");' 'pub fn ok() void { _ = cfg; }' > "$TMP/t/src/hy4flash/hy4_weights.zig"
printf '%s\n' 'const w = @import("hy4_weights.zig");' 'pub fn ok() void { _ = w; }' > "$TMP/t/src/hy4flash/hy4_kv.zig"
printf '%s\n' 'const w = @import("hy4_weights.zig");' 'pub fn ok() void { _ = w; }' > "$TMP/t/src/hy4flash/hy4_moe.zig"
printf '%s\n' 'const w = @import("hy4_weights.zig");' 'const k = @import("hy4_kv.zig");' 'const e = @import("hy4_moe.zig");' 'const p = @import("hy4_plan.zig");' 'pub fn ok() void { _ = w; _ = k; _ = e; _ = p; }' > "$TMP/t/src/hy4flash/hy4_model.zig"
printf '%s\n' 'const m = @import("hy4_model.zig");' 'const k = @import("hy4_kv.zig");' 'const e = @import("hy4_moe.zig");' 'pub fn ok() void { _ = m; _ = k; _ = e; }' > "$TMP/t/src/hy4flash/hy4_joined.zig"
printf '%s\n' 'const m = @import("hy4_model.zig");' 'const j = @import("hy4_joined.zig");' 'const p = @import("hy4_plan.zig");' 'const d = @import("hy4_dfly.zig");' 'pub fn ok() void { _ = m; _ = j; _ = p; _ = d; }' > "$TMP/t/src/hy4flash/hy4_warm.zig"
printf '%s\n' 'const f = @import("step5_forward.zig");' 'const m = @import("../tensor/api.zig");' 'pub fn ok() void { _ = f; _ = m; }' > "$TMP/t/src/step5/step5_model.zig"
expect_green "valid strict acyclic dsv41, hy4flash, and step5 model imports"

# AST-level @import coverage across all 11 layering rules: function bodies, comptime blocks,
# grouped expressions, escaped string literals, `++` concatenation, multiline strings, and fail-closed non-literals.
# rule cache-cycle-layer
tree
printf '%s\n' 'const x = @import("log.zig"); pub fn f() void { _ = x; }' > "$TMP/t/src/setting_source.zig"
expect_red "setting_source importing any .zig file" 'src/setting_source.zig:1:11 \[cache-cycle-layer\] -: forbidden @import("log.zig")'

tree
printf '%s\n' 'const m = @import("mlx.zig"); pub fn f() void { _ = m; }' > "$TMP/t/src/kv_quant_config.zig"
expect_red "kv_quant_config importing mlx.zig" 'src/kv_quant_config.zig:1:11 \[cache-cycle-layer\] -: forbidden @import("mlx.zig")'

tree
printf '%s\n' 'pub fn f() void { _ = @import("settings_resolve.zig"); }' > "$TMP/t/src/kv_quant.zig"
expect_red "kv_quant fn-body importing settings_resolve.zig" 'src/kv_quant.zig:1:23 \[cache-cycle-layer\] f: forbidden global-cycle @import("settings_resolve.zig")'

tree
printf '%s\n' 'pub fn f() void { _ = @import("trunk.zig"); }' > "$TMP/t/src/nax_gate.zig"
expect_red "nax_gate fn-body importing trunk.zig" 'src/nax_gate.zig:1:23 \[cache-cycle-layer\] f: forbidden global-cycle @import("trunk.zig")'

tree
printf '%s\n' 'pub fn f() void { _ = @import("arch/kernels.zig"); }' > "$TMP/t/src/round_cost.zig"
expect_red "round_cost fn-body importing arch/kernels.zig" 'src/round_cost.zig:1:23 \[cache-cycle-layer\] f: forbidden global-cycle @import("arch/kernels.zig")'

tree
printf '%s\n' 'const v = @import("version.zig"); pub fn f() void { _ = v; }' > "$TMP/t/src/update.zig"
expect_red "update importing version.zig" 'src/update.zig:1:11 \[cache-cycle-layer\] -: forbidden global-cycle @import("version.zig")'

tree
printf '%s\n' 'const d = @import("kv_disk_cache.zig"); pub fn f() void { _ = d; }' > "$TMP/t/src/disk_placement.zig"
expect_red "disk_placement importing kv_disk_cache.zig" 'src/disk_placement.zig:1:11 \[cache-cycle-layer\] -: forbidden kv-disk upward/peer @import("kv_disk_cache.zig")'

tree
printf '%s\n' 'const d = @import("kv_disk_cache.zig"); pub fn f() void { _ = d; }' > "$TMP/t/src/kv_disk_index.zig"
expect_red "kv_disk_index importing kv_disk_cache.zig" 'src/kv_disk_index.zig:1:11 \[cache-cycle-layer\] -: forbidden kv-disk upward/peer @import("kv_disk_cache.zig")'

tree
printf '%s\n' 'const p = @import("kv_disk_persist.zig"); pub fn f() void { _ = p; }' > "$TMP/t/src/kv_disk_restore.zig"
expect_red "kv_disk_restore importing peer kv_disk_persist.zig" 'src/kv_disk_restore.zig:1:11 \[cache-cycle-layer\] -: forbidden kv-disk upward/peer @import("kv_disk_persist.zig")'

tree
printf '%s\n' 'const a = @import("arch/prefix.zig"); pub fn f() void { _ = a; }' > "$TMP/t/src/kv_disk_persist.zig"
expect_red "kv_disk_persist importing arch/prefix.zig" 'src/kv_disk_persist.zig:1:11 \[cache-cycle-layer\] -: forbidden leaf @import("arch/prefix.zig")'

tree
printf '%s\n' 'const pc = @import("prefix_cache.zig"); pub fn f() void { _ = pc; }' > "$TMP/t/src/prefix_cache_evict.zig"
expect_red "prefix_cache_evict importing parent prefix_cache.zig" 'src/prefix_cache_evict.zig:1:12 \[cache-cycle-layer\] -: forbidden prefix-cache upward/peer @import("prefix_cache.zig")'

tree
printf '%s\n' 'const c = @import("prefix_cache_commit.zig"); pub fn f() void { _ = c; }' > "$TMP/t/src/prefix_cache_index.zig"
expect_red "prefix_cache_index importing peer prefix_cache_commit.zig" 'src/prefix_cache_index.zig:1:11 \[cache-cycle-layer\] -: forbidden prefix-cache upward/peer @import("prefix_cache_commit.zig")'

tree
printf '%s\n' 'const pc = @import("prefix_cache.zig"); pub fn f() void { _ = pc; }' > "$TMP/t/src/restore_dump.zig"
expect_red "restore_dump importing prefix_cache.zig" 'src/restore_dump.zig:1:12 \[cache-cycle-layer\] -: forbidden prefix-cache upward/peer @import("prefix_cache.zig")'

tree
printf '%s\n' 'const e = @import("restore_tape_emit.zig"); pub fn f() void { _ = e; }' > "$TMP/t/src/prefix_cache.zig"
expect_red "prefix_cache importing upper restore_tape_emit.zig" 'src/prefix_cache.zig:1:11 \[cache-cycle-layer\] -: forbidden prefix-cache upward/peer @import("restore_tape_emit.zig")'

tree
printf '%s\n' \
  'const ss = @import("setting_source.zig");' \
  'pub fn ok() void { _ = ss; }' > "$TMP/t/src/kv_quant_config.zig"
printf '%s\n' \
  'const t = @import("kv_disk_types.zig");' \
  'const p = @import("disk_placement.zig");' \
  'const f = @import("kv_disk_fs.zig");' \
  'pub fn ok() void { _ = .{ t, p, f }; }' > "$TMP/t/src/kv_disk_index.zig"
printf '%s\n' \
  'const t = @import("prefix_cache_types.zig");' \
  'const e = @import("prefix_cache_evict.zig");' \
  'const r = @import("restore_dump.zig");' \
  'pub fn ok() void { _ = .{ t, e, r }; }' > "$TMP/t/src/prefix_cache_index.zig"
expect_green "allowed downward DAG imports in cache-cycle-layer stay green"

# full-AST import evasion probes across all layering rules (fn body, comptime, grouped, escaped, concat, non-literal)
tree
mkdir -p "$TMP/t/src/scheduler" "$TMP/t/src/tensor" "$TMP/t/src/expert_stream" "$TMP/t/src/qwen4" "$TMP/t/src/exl3" "$TMP/t/src/model_load" "$TMP/t/src/dsv41" "$TMP/t/src/text"
printf '%s\n' \
  'pub fn f() void {' \
  '    const a = @import(("../server.zig"));' \
  '    const b = @import("../server\x2ezig");' \
  '    const c = @import("../" ++ "server.zig");' \
  '    const p = "../server.zig";' \
  '    const d = @import(p);' \
  '    _ = .{ a, b, c, d };' \
  '}' \
  'comptime { _ = @import(comptime "../scheduler.zig"); }' > "$TMP/t/src/scheduler/evade.zig"
printf '%s\n' \
  'pub fn f() void { const S = struct { const c = @import(("chat.zig")); }; _ = S; }' > "$TMP/t/src/think_tags.zig"
printf '%s\n' \
  'comptime { _ = @import("../mlx" ++ ".zig"); }' > "$TMP/t/src/text/decode_constraints.zig"
printf '%s\n' \
  'pub fn f() void { _ = @import(("core\x2ezig")); }' > "$TMP/t/src/tensor/storage.zig"
printf '%s\n' \
  'pub fn f() void { _ = @import("../" ++ "server.zig"); }' > "$TMP/t/src/expert_stream/store.zig"
printf '%s\n' \
  'comptime { _ = @import(("qwen4_forward.zig")); }' > "$TMP/t/src/qwen4/qwen4_common.zig"
printf '%s\n' \
  'pub fn f() void { _ = @import("expert_" ++ "exl3.zig"); }' > "$TMP/t/src/exl3/policy.zig"
mkdir -p "$TMP/t/src/billing"
printf '%s\n' \
  'pub fn f() void { const p = "root.zig"; _ = @import(p); }' > "$TMP/t/src/billing/policy.zig"
printf '%s\n' \
  'comptime { _ = @import("../model_load\x2ezig"); }' > "$TMP/t/src/model_load/weights.zig"
printf '%s\n' \
  'pub fn f() void { _ = @import(("ser" ++ "ver.zig")); }' > "$TMP/t/src/http_conn.zig"
printf '%s\n' \
  'comptime { _ = @import(("../hy4flash/" ++ "hy4_model.zig")); }' > "$TMP/t/src/dsv41/dsv41_weights.zig"
printf '%s\n' \
  'pub fn f() void { _ = @import(("prefix_" ++ "cache\x2ezig")); const p = "prefix_cache.zig"; _ = @import(p); }' > "$TMP/t/src/prefix_cache_commit.zig"
printf '%s\n' \
  'comptime { _ = @import(comptime "kv_disk_" ++ "cache.zig"); }' > "$TMP/t/src/kv_disk_persist.zig"
printf '%s\n' \
  'comptime { _ = @import(("model_" ++ "parse.zig")); }' > "$TMP/t/src/model.zig"
expect_red "grouped @import in fn body" 'src/scheduler/evade.zig:2:15 \[scheduler-leaf-import\] f: forbidden leaf @import("../server.zig")'
expect_red "escaped string @import in fn body" 'src/scheduler/evade.zig:3:15 \[scheduler-leaf-import\] f: forbidden leaf @import("../server.zig")'
expect_red "concatenated string @import in fn body" 'src/scheduler/evade.zig:4:15 \[scheduler-leaf-import\] f: forbidden leaf @import("../server.zig")'
expect_red "non-literal @import fails closed" 'src/scheduler/evade.zig:6:15 \[scheduler-leaf-import\] f: forbidden non-literal @import(...)'
expect_red "comptime block @import" 'src/scheduler/evade.zig:9:16 \[scheduler-leaf-import\] -: forbidden leaf @import("../scheduler.zig")'
expect_red "chat-parse-layer nested struct grouped @import in fn body" 'src/think_tags.zig:1:48 \[chat-parse-layer\] f: layer violation @import("chat.zig")'
expect_red "generate-layer-import comptime concat @import" 'src/text/decode_constraints.zig:1:16 \[generate-layer-import\] -: forbidden runtime @import("../mlx.zig")'
expect_red "tensor-leaf-import grouped escaped @import in fn body" 'src/tensor/storage.zig:1:23 \[tensor-leaf-import\] f: forbidden leaf @import("core.zig")'
expect_red "expert-stream-leaf-import concat @import in fn body" 'src/expert_stream/store.zig:1:23 \[expert-stream-leaf-import\] f: forbidden leaf @import("../server.zig")'
expect_red "qwen4-forward-leaf-import comptime grouped @import" 'src/qwen4/qwen4_common.zig:1:16 \[qwen4-forward-leaf-import\] -: forbidden leaf @import("qwen4_forward.zig")'
expect_red "exl3-layer-import concat @import in fn body" 'src/exl3/policy.zig:1:23 \[exl3-layer-import\] f: forbidden @import("expert_exl3.zig")'
expect_red "bills-leaf-import non-literal @import in fn body" 'src/billing/policy.zig:1:45 \[bills-leaf-import\] f: forbidden non-literal @import(...)'
expect_red "model-load-leaf-import comptime escaped @import" 'src/model_load/weights.zig:1:16 \[model-load-leaf-import\] -: forbidden leaf @import("../model_load.zig")'
expect_red "server-ingress-layer grouped concat @import in fn body" 'src/http_conn.zig:1:23 \[server-ingress-layer\] f: layer violation @import("server.zig")'
expect_red "arch-model-leaf-import comptime grouped concat @import" 'src/dsv41/dsv41_weights.zig:1:16 \[arch-model-leaf-import\] -: forbidden leaf @import("../hy4flash/hy4_model.zig")'
expect_red "cache-cycle-layer grouped concat escaped @import in fn body" 'src/prefix_cache_commit.zig:1:23 \[cache-cycle-layer\] f: forbidden prefix-cache upward/peer @import("prefix_cache.zig")'
expect_red "cache-cycle-layer non-literal @import in fn body" 'src/prefix_cache_commit.zig:1:97 \[cache-cycle-layer\] f: forbidden non-literal @import(...)'
expect_red "cache-cycle-layer comptime concat @import" 'src/kv_disk_persist.zig:1:16 \[cache-cycle-layer\] -: forbidden kv-disk upward/peer @import("kv_disk_cache.zig")'
expect_red "model-layer-import comptime grouped concat @import" 'src/model.zig:1:16 \[model-layer-import\] -: forbidden layer @import("model_parse.zig")'

# rule model-layer-import
tree
printf '%s\n' \
  'const mp = @import("model_parse.zig");' \
  'const mw = @import("model_weights.zig");' \
  'const ww = @import("weights_where.zig");' \
  'const log = @import("log.zig");' \
  'pub const Log = @import("log.zig");' \
  'pub const info = log.info;' \
  'pub fn fwd(x: u32) u32 { return log.f(x); }' \
  'pub fn useAll() void { _ = .{ mp, mw, ww, log }; }' > "$TMP/t/src/model.zig"
expect_red "model.zig upward import of model_parse.zig" 'src/model.zig:1:12 \[model-layer-import\] -: forbidden layer @import("model_parse.zig")'
expect_red "model.zig upward import of model_weights.zig" 'src/model.zig:2:12 \[model-layer-import\] -: forbidden layer @import("model_weights.zig")'
expect_red "model.zig upward import of weights_where.zig" 'src/model.zig:3:12 \[model-layer-import\] -: forbidden layer @import("weights_where.zig")'
expect_red "model.zig pub const module re-export shim" 'src/model.zig:5:11 \[model-layer-import\] Log: forbidden re-export shim'
expect_red "model.zig pub const symbol re-export shim" 'src/model.zig:6:11 \[model-layer-import\] info: forbidden re-export shim'
expect_red "model.zig pub fn forwarder shim" 'src/model.zig:7:8 \[model-layer-import\] fwd: forbidden forwarder shim'

tree
mkdir -p "$TMP/t/src/dsv41"
printf '%s\n' 'const m = @import("mlx.zig");' 'const mw = @import("model_weights.zig");' 'pub fn f() void { _ = m; _ = mw; }' > "$TMP/t/src/model_parse.zig"
printf '%s\n' 'const mp = @import("model_parse.zig");' 'const ww = @import("weights_where.zig");' 'pub fn f() void { _ = mp; _ = ww; }' > "$TMP/t/src/model_weights.zig"
printf '%s\n' 'const mp = @import("model_parse.zig");' 'const d = @import("dsv41/dsv41_model.zig");' 'pub fn f() void { _ = mp; _ = d; }' > "$TMP/t/src/weights_where.zig"
expect_red "model_parse.zig MLX import" 'src/model_parse.zig:1:11 \[model-layer-import\] -: forbidden layer @import("mlx.zig")'
expect_red "model_parse.zig model_weights import" 'src/model_parse.zig:2:12 \[model-layer-import\] -: forbidden layer @import("model_weights.zig")'
expect_red "model_weights.zig model_parse import" 'src/model_weights.zig:1:12 \[model-layer-import\] -: forbidden layer @import("model_parse.zig")'
expect_red "model_weights.zig weights_where import" 'src/model_weights.zig:2:12 \[model-layer-import\] -: forbidden layer @import("weights_where.zig")'
expect_red "weights_where.zig model_parse import" 'src/weights_where.zig:1:12 \[model-layer-import\] -: forbidden layer @import("model_parse.zig")'
expect_red "weights_where.zig concrete arch import" 'src/weights_where.zig:2:11 \[model-layer-import\] -: forbidden layer @import("dsv41/dsv41_model.zig")'

tree
printf '%s\n' 'const reg = @import("arch/registry.zig");' 'pub const served = reg.registered_model_types;' 'pub const ModelConfig = struct { x: u32 = 0 };' > "$TMP/t/src/model.zig"
printf '%s\n' 'const m = @import("model.zig");' 'pub fn p() m.ModelConfig { return .{}; }' > "$TMP/t/src/model_parse.zig"
printf '%s\n' 'const m = @import("model.zig");' 'pub fn w() m.ModelConfig { return .{}; }' > "$TMP/t/src/model_weights.zig"
printf '%s\n' 'const m = @import("model.zig");' 'const mw = @import("model_weights.zig");' 'pub fn ww() void { _ = m; _ = mw; }' > "$TMP/t/src/weights_where.zig"
expect_green "valid acyclic model/model_parse/model_weights/weights_where DAG stays green"

tree
mkdir -p "$TMP/t/src/scheduler"
printf '%s\n' \
  'pub fn ok() void {' \
  '    const std_a = @import(("std"));' \
  '    const std_b = @import("st" ++ "d");' \
  '    const h = @import(comptime "../arch/" ++ "handle.zig");' \
  '    _ = .{ std_a, std_b, h };' \
  '}' > "$TMP/t/src/scheduler/leaf.zig"
expect_green "allowed grouped, concatenated, and comptime @import expressions stay green"

# rule memory-bill-arch-seam
tree
printf '%s\n' 'pub fn f() void { _ = @import("hy4flash/hy4_census.zig"); }' > "$TMP/t/src/memory_bill.zig"
expect_red "memory_bill importing concrete arch folder" 'src/memory_bill.zig:1:23 \[memory-bill-arch-seam\] f: forbidden @import("hy4flash/hy4_census.zig")'

tree
printf '%s\n' 'pub fn f() void { _ = @import("dsv41/" ++ "dsv41_source.zig"); }' > "$TMP/t/src/memory_bill.zig"
expect_red "memory_bill concatenated arch import" 'src/memory_bill.zig:1:23 \[memory-bill-arch-seam\] f: forbidden @import("dsv41/dsv41_source.zig")'

tree
printf '%s\n' 'pub fn f() void { _ = @import("mlx.zig"); }' > "$TMP/t/src/memory_bill.zig"
expect_red "memory_bill importing mlx.zig" 'src/memory_bill.zig:1:23 \[memory-bill-arch-seam\] f: forbidden @import("mlx.zig")'

tree
printf '%s\n' 'const reg = @import("arch/registry.zig"); pub fn f() void { _ = reg; }' > "$TMP/t/src/memory_bill.zig"
expect_red "memory_bill importing arch/registry.zig directly" 'src/memory_bill.zig:1:13 \[memory-bill-arch-seam\] -: forbidden @import("arch/registry.zig")'

tree
printf '%s\n' 'pub fn f() void { const p = "arch/memory_bill.zig"; _ = @import(p); }' > "$TMP/t/src/memory_bill.zig"
expect_red "memory_bill non-literal @import fails closed" 'src/memory_bill.zig:1:57 \[memory-bill-arch-seam\] f: forbidden non-literal @import(...)'

tree
printf '%s\n' 'fn hy4CatalogSplit() void {}' 'pub fn f() void { hy4CatalogSplit(); }' > "$TMP/t/src/memory_bill.zig"
expect_red "memory_bill identifier naming an architecture" "src/memory_bill.zig:1:4 \[memory-bill-arch-seam\] hy4CatalogSplit: forbidden architecture name 'hy4' in identifier 'hy4CatalogSplit'"

tree
printf '%s\n' 'pub fn f(t: []const u8) bool { return t.len == "deepseek_v41".len; }' > "$TMP/t/src/memory_bill.zig"
expect_red "memory_bill string literal naming an architecture" "src/memory_bill.zig:1:48 \[memory-bill-arch-seam\] f: forbidden architecture name 'deepseek' in string literal"

tree
printf '%s\n' 'pub fn f() []const u8 { return "de" ++ "ep" ++ "seek_v41"; }' > "$TMP/t/src/memory_bill.zig"
expect_red "memory_bill concatenated string literal naming an architecture" "src/memory_bill.zig:1:32 \[memory-bill-arch-seam\] f: forbidden architecture name 'deepseek' in string literal"

tree
printf '%s\n' 'pub fn f() []const u8 { return "qwen\x34_exp"; }' > "$TMP/t/src/memory_bill.zig"
expect_red "memory_bill escaped string literal naming an architecture" "src/memory_bill.zig:1:32 \[memory-bill-arch-seam\] f: forbidden architecture name 'qwen' in string literal"

tree
printf '%s\n' 'pub fn f() []const u8 { return "GLM-5"; }' > "$TMP/t/src/memory_bill.zig"
expect_red "memory_bill word-bounded arch term in string literal" "src/memory_bill.zig:1:32 \[memory-bill-arch-seam\] f: forbidden architecture name 'glm' in string literal"

tree
mkdir -p "$TMP/t/src/arch"
printf '%s\n' 'pub fn f() []const u8 { return "mimo_v2"; }' > "$TMP/t/src/arch/memory_bill.zig"
expect_red "arch/memory_bill naming an architecture" "src/arch/memory_bill.zig:1:32 \[memory-bill-arch-seam\] f: forbidden architecture name 'mimo' in string literal"

tree
printf '%s\n' 'pub fn f() void { _ = @import("step5/step5_bill.zig"); }' > "$TMP/t/src/memory_bill.zig"
expect_red "memory_bill importing step5 concrete arch folder" 'src/memory_bill.zig:1:23 \[memory-bill-arch-seam\] f: forbidden @import("step5/step5_bill.zig")'

tree
printf '%s\n' 'fn step5CatalogSplit() void {}' 'pub fn f() void { step5CatalogSplit(); }' > "$TMP/t/src/memory_bill.zig"
expect_red "memory_bill identifier naming step5" "src/memory_bill.zig:1:4 \[memory-bill-arch-seam\] step5CatalogSplit: forbidden architecture name 'step5' in identifier 'step5CatalogSplit'"

tree
printf '%s\n' 'pub fn f() []const u8 { return "step5_vl"; }' > "$TMP/t/src/memory_bill.zig"
expect_red "memory_bill string literal naming step5" "src/memory_bill.zig:1:32 \[memory-bill-arch-seam\] f: forbidden architecture name 'step5' in string literal"

tree
printf '%s\n' 'pub fn f() []const u8 { return "Step_5"; }' > "$TMP/t/src/memory_bill.zig"
expect_red "memory_bill string literal naming step_5" "src/memory_bill.zig:1:32 \[memory-bill-arch-seam\] f: forbidden architecture name 'step_5' in string literal"

tree
printf '%s\n' 'pub fn f() []const u8 { return "StepFun"; }' > "$TMP/t/src/memory_bill.zig"
expect_red "memory_bill string literal naming stepfun" "src/memory_bill.zig:1:32 \[memory-bill-arch-seam\] f: forbidden architecture name 'stepfun' in string literal"

tree
mkdir -p "$TMP/t/src/arch"
printf '%s\n' \
  'const amb = @import("arch/memory_bill.zig");' \
  'pub fn computeMultipleComplete(cache_step: usize) []const u8 {' \
  '    _ = amb;' \
  '    _ = cache_step;' \
  '    return "applegpu_g17d multiple complete step";' \
  '}' > "$TMP/t/src/memory_bill.zig"
printf '%s\n' \
  'const reg = @import("registry.zig");' \
  'pub fn ok() usize { return @sizeOf(reg.Tag); }' > "$TMP/t/src/arch/memory_bill.zig"
expect_green "arch-free memory_bill.zig and arch/memory_bill.zig stay green (no false positives on multiple/complete/applegpu/step)"

# rule cli-layer-import
tree
printf '%s\n' 'pub fn f() void { _ = @import("main.zig"); }' > "$TMP/t/src/cli_flags.zig"
expect_red "cli_flags importing main.zig" 'src/cli_flags.zig:1:23 \[cli-layer-import\] f: forbidden CLI upward/peer @import("main.zig")'

tree
printf '%s\n' 'pub fn f() void { _ = @import("cli_serve.zig"); }' > "$TMP/t/src/cli_dispatch.zig"
expect_red "cli_dispatch importing peer cli_serve.zig" 'src/cli_dispatch.zig:1:23 \[cli-layer-import\] f: forbidden CLI upward/peer @import("cli_serve.zig")'

tree
printf '%s\n' 'pub fn f() void { _ = @import("cli_" ++ "offline.zig"); }' > "$TMP/t/src/cli_serve.zig"
expect_red "cli_serve concatenated peer import of cli_offline.zig" 'src/cli_serve.zig:1:23 \[cli-layer-import\] f: forbidden CLI upward/peer @import("cli_offline.zig")'

tree
printf '%s\n' 'pub fn f() void { const p = "main.zig"; _ = @import(p); }' > "$TMP/t/src/cli_offline.zig"
expect_red "cli_offline non-literal @import fails closed" 'src/cli_offline.zig:1:45 \[cli-layer-import\] f: forbidden non-literal @import(...)'

tree
printf '%s\n' 'pub const x: u32 = 1;' > "$TMP/t/src/cli_flags.zig"
printf '%s\n' 'const cf = @import("cli_flags.zig"); pub fn f() u32 { return cf.x; }' > "$TMP/t/src/cli_serve.zig"
printf '%s\n' 'const cf = @import("cli_flags.zig"); const cs = @import("cli_serve.zig"); pub fn f() u32 { return cf.x + cs.f(); }' > "$TMP/t/src/main.zig"
expect_green "allowed downward CLI DAG imports stay green"

# rule text-layer-import
tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'const pj = @import("pretok_json.zig");' 'pub fn f() void { _ = pj; }' > "$TMP/t/src/text/utf8_seq.zig"
expect_red "text/utf8_seq must remain std-only leaf" 'src/text/utf8_seq.zig:1:12 \[text-layer-import\] -: forbidden leaf @import("pretok_json.zig"): src/text/utf8_seq.zig must remain a std-only leaf'

tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'const t = @import("tokenizer.zig");' 'pub fn f() void { _ = t; }' > "$TMP/t/src/text/segment_cache.zig"
expect_red "text/segment_cache may only import cache_stats.zig" 'src/text/segment_cache.zig:1:11 \[text-layer-import\] -: forbidden leaf @import("tokenizer.zig"): src/text/segment_cache.zig may only import src/cache_stats.zig'

tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'const tok = @import("tokenizer.zig");' 'pub fn f() void { _ = tok; }' > "$TMP/t/src/text/tokenizer_deepseek.zig"
expect_red "text/tokenizer_deepseek cannot import tokenizer.zig (cycle prevention)" 'src/text/tokenizer_deepseek.zig:1:13 \[text-layer-import\] -: forbidden text-layer upward/peer @import("tokenizer.zig"): rank 1 cannot import rank 2'

tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'const log = @import("../log.zig");' 'pub fn f() void { _ = log; }' > "$TMP/t/src/text/json_schema.zig"
expect_red "pure text leaf json_schema cannot import external .zig" 'src/text/json_schema.zig:1:13 \[text-layer-import\] -: forbidden external @import("../log.zig"): pure text leaf src/text/json_schema.zig may only import lower-ranked src/text/ leaves'

tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'const rg = @import("row_grammar.zig");' 'pub fn f() void { _ = rg; }' > "$TMP/t/src/text/decode_constraints.zig"
expect_red "text/decode_constraints cannot import peer row_grammar.zig" 'src/text/decode_constraints.zig:1:12 \[text-layer-import\] -: forbidden text-layer upward/peer @import("row_grammar.zig"): rank 4 cannot import rank 4'

tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'pub fn f() void { _ = @import("../mlx" ++ ".zig"); }' > "$TMP/t/src/text/tokenizer.zig"
expect_red "text/tokenizer cannot import mlx.zig (comptime concat)" 'src/text/tokenizer.zig:1:23 \[text-layer-import\] f: forbidden runtime/upper @import("../mlx.zig")'

tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'const sched = @import("../scheduler.zig");' 'pub fn f() void { _ = sched; }' > "$TMP/t/src/text/tokenize_cache.zig"
expect_red "text/tokenize_cache cannot import scheduler.zig" 'src/text/tokenize_cache.zig:1:15 \[text-layer-import\] -: forbidden runtime/upper @import("../scheduler.zig")'

tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'const ac = @import("../arch/chat.zig");' 'pub fn f() void { _ = ac; }' > "$TMP/t/src/text/row_grammar.zig"
expect_red "text/row_grammar cannot import arch/chat.zig" 'src/text/row_grammar.zig:1:12 \[text-layer-import\] -: forbidden runtime/upper @import("../arch/chat.zig")'

tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'const ac = @import("../arch/cooler.zig");' 'pub fn f() void { _ = ac; }' > "$TMP/t/src/text/tokenizer.zig"
expect_red "text/tokenizer cannot import arch/cooler.zig" 'src/text/tokenizer.zig:1:12 \[text-layer-import\] -: forbidden runtime/upper @import("../arch/cooler.zig")'

tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'const d = @import("../dsv41/dsv41_model.zig");' 'pub fn f() void { _ = d; }' > "$TMP/t/src/text/tokenizer.zig"
expect_red "text/tokenizer cannot import concrete arch folder" 'src/text/tokenizer.zig:1:11 \[text-layer-import\] -: forbidden runtime/upper @import("../dsv41/dsv41_model.zig")'

tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'pub fn f() void { const p = "regex.zig"; _ = @import(p); }' > "$TMP/t/src/text/json_schema.zig"
expect_red "text-layer-import non-literal @import fails closed" 'src/text/json_schema.zig:1:46 \[text-layer-import\] f: forbidden non-literal @import(...)'

tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'pub fn f() void {}' > "$TMP/t/src/text/rogue.zig"
expect_red "unranked file under src/text/ fails" 'src/text/rogue.zig:1:1 \[text-layer-import\] -: unranked file under src/text/: register src/text/rogue.zig'

tree
mkdir -p "$TMP/t/src/text"
printf '%s\n' 'const std = @import("std"); pub fn ok() void { _ = std; }' > "$TMP/t/src/text/utf8_seq.zig"
printf '%s\n' 'const std = @import("std"); pub fn ok() void { _ = std; }' > "$TMP/t/src/text/regex.zig"
printf '%s\n' 'const std = @import("std"); pub fn ok() void { _ = std; }' > "$TMP/t/src/text/pretok_json.zig"
printf '%s\n' 'pub const x: u8 = 0;' > "$TMP/t/src/text/tokenizer_unicode.zig"
printf '%s\n' 'pub const x: u8 = 0;' > "$TMP/t/src/text/tokenizer_nfc_tables.zig"
printf '%s\n' 'const cs = @import("../cache_stats.zig"); pub fn ok() void { _ = cs; }' > "$TMP/t/src/text/segment_cache.zig"
printf '%s\n' 'const t = @import("tokenizer_nfc_tables.zig"); pub fn ok() void { _ = t; }' > "$TMP/t/src/text/tokenizer_nfc.zig"
printf '%s\n' 'const u = @import("utf8_seq.zig"); const uni = @import("tokenizer_unicode.zig"); const pj = @import("pretok_json.zig"); pub fn ok() void { _ = u; _ = uni; _ = pj; }' > "$TMP/t/src/text/tokenizer_deepseek.zig"
printf '%s\n' 'const r = @import("regex.zig"); pub fn ok() void { _ = r; }' > "$TMP/t/src/text/json_schema.zig"
printf '%s\n' 'const u = @import("utf8_seq.zig"); const js = @import("json_schema.zig"); pub fn ok() void { _ = u; _ = js; }' > "$TMP/t/src/text/json_grammar.zig"
printf '%s\n' 'const u = @import("utf8_seq.zig"); const pj = @import("pretok_json.zig"); const sc = @import("segment_cache.zig"); const nfc = @import("tokenizer_nfc.zig"); const ac = @import("../arch/chat.zig"); const pp = @import("../prefix_policy.zig"); pub fn ok() void { _ = u; _ = pj; _ = sc; _ = nfc; _ = ac; _ = pp; }' > "$TMP/t/src/text/tokenizer.zig"
printf '%s\n' 'const js = @import("json_schema.zig"); const jg = @import("json_grammar.zig"); const tok = @import("tokenizer.zig"); pub fn ok() void { _ = js; _ = jg; _ = tok; }' > "$TMP/t/src/text/token_mask.zig"
printf '%s\n' 'const u = @import("utf8_seq.zig"); const rt = @import("../reply_tags.zig"); pub fn ok() void { _ = u; _ = rt; }' > "$TMP/t/src/text/json_text.zig"
printf '%s\n' 'const ch = @import("../chat.zig"); pub fn ok() void { _ = ch; }' > "$TMP/t/src/text/tokenize_cache.zig"
printf '%s\n' 'const js = @import("json_schema.zig"); const jg = @import("json_grammar.zig"); const tm = @import("token_mask.zig"); const rp = @import("../reasoning_protocol.zig"); pub fn ok() void { _ = js; _ = jg; _ = tm; _ = rp; }' > "$TMP/t/src/text/decode_constraints.zig"
printf '%s\n' 'const js = @import("json_schema.zig"); const jg = @import("json_grammar.zig"); const tm = @import("token_mask.zig"); const rp = @import("../reasoning_protocol.zig"); const log = @import("../log.zig"); pub fn ok() void { _ = js; _ = jg; _ = tm; _ = rp; _ = log; }' > "$TMP/t/src/text/row_grammar.zig"
expect_green "allowed strictly downward src/text/ DAG and host-tier imports stay green"

# rule spec-layer-import + scheduler-leaf-import (arch/spec_dispatch) + generate-layer-import (spec_commit / cycle lock)
tree
mkdir -p "$TMP/t/src/scheduler" "$TMP/t/src/arch" "$TMP/t/src/dsv41" "$TMP/t/src/qwen4" "$TMP/t/src/glm5"
printf '%s\n' 'const sd = @import("../arch/spec_dispatch.zig");' 'pub fn f() void { _ = sd; }' > "$TMP/t/src/scheduler/token_sink.zig"
expect_red "scheduler leaf import of ../arch/spec_dispatch.zig" 'src/scheduler/token_sink.zig:1:12 \[scheduler-leaf-import\] -: forbidden leaf @import("../arch/spec_dispatch.zig")'

tree
mkdir -p "$TMP/t/src/arch"
printf '%s\n' 'const sd = @import("arch/spec_dispatch.zig");' 'pub fn f() void { _ = sd; }' > "$TMP/t/src/generate.zig"
expect_red "generate.zig cycle import of arch/spec_dispatch.zig (generate-layer-import)" 'src/generate.zig:1:12 \[generate-layer-import\] -: forbidden cycle @import("arch/spec_dispatch.zig")'
expect_red "generate.zig cycle import of arch/spec_dispatch.zig (spec-layer-import)" 'src/generate.zig:1:12 \[spec-layer-import\] -: forbidden cycle @import("arch/spec_dispatch.zig")'

tree
mkdir -p "$TMP/t/src/arch"
printf '%s\n' 'const reg = @import("arch/registry.zig");' 'pub fn f() void { _ = reg; }' > "$TMP/t/src/generate.zig"
expect_red "generate.zig cycle import of arch/registry.zig" 'src/generate.zig:1:13 \[spec-layer-import\] -: forbidden cycle @import("arch/registry.zig")'

tree
mkdir -p "$TMP/t/src/glm5"
printf '%s\n' 'const mr = @import("mtp_round.zig");' 'pub fn f() void { _ = mr; }' > "$TMP/t/src/drafter_round.zig"
printf '%s\n' 'const mp = @import("mtp_policy.zig");' 'pub fn f() void { _ = mp; }' > "$TMP/t/src/dflash_round.zig"
printf '%s\n' 'const mr = @import("../mtp_round.zig");' 'pub fn f() void { _ = mr; }' > "$TMP/t/src/glm5/glm5_generate.zig"
printf '%s\n' 'const dr = @import("drafter_round.zig");' 'pub fn f() void { _ = dr; }' > "$TMP/t/src/mtp_round.zig"
printf '%s\n' 'const mp = @import("mtp_policy.zig");' 'pub fn f() void { _ = mp; }' > "$TMP/t/src/scheduler.zig"
printf '%s\n' 'const mr = @import("mtp_round.zig");' 'pub fn f() void { _ = mr; }' > "$TMP/t/src/slot_outcome.zig"
expect_red "drafter_round cross-paradigm import of mtp_round.zig" 'src/drafter_round.zig:1:12 \[spec-layer-import\] -: forbidden cross-paradigm @import("mtp_round.zig")'
expect_red "dflash_round cross-paradigm import of mtp_policy.zig" 'src/dflash_round.zig:1:12 \[spec-layer-import\] -: forbidden cross-paradigm @import("mtp_policy.zig")'
expect_red "glm5_generate cross-paradigm import of ../mtp_round.zig" 'src/glm5/glm5_generate.zig:1:12 \[spec-layer-import\] -: forbidden cross-paradigm @import("../mtp_round.zig")'
expect_red "mtp_round cross-paradigm import of drafter_round.zig" 'src/mtp_round.zig:1:12 \[spec-layer-import\] -: forbidden cross-paradigm @import("drafter_round.zig")'
expect_red "scheduler direct spec-round import of mtp_policy.zig" 'src/scheduler.zig:1:12 \[spec-layer-import\] -: forbidden direct spec-round @import("mtp_policy.zig")'
expect_red "slot_outcome direct spec-round import of mtp_round.zig" 'src/slot_outcome.zig:1:12 \[spec-layer-import\] -: forbidden direct spec-round @import("mtp_round.zig")'

tree
mkdir -p "$TMP/t/src/arch" "$TMP/t/src/dsv41" "$TMP/t/src/qwen4"
printf '%s\n' 'pub fn f(x: anytype) void { _ = x; }' > "$TMP/t/src/arch/drafter.zig"
printf '%s\n' 'pub fn g(x: anytype) void { _ = x; }' > "$TMP/t/src/arch/spec_dispatch.zig"
printf '%s\n' 'const g = @import("../generate.zig");' 'pub fn f() void { _ = g; }' > "$TMP/t/src/dsv41/dsv41_drafter.zig"
printf '%s\n' 'const mr = @import("../mtp_round.zig");' 'pub fn f() void { _ = mr; }' > "$TMP/t/src/qwen4/qwen4_mtp_batch.zig"
expect_red "anytype forbidden in arch/drafter.zig" 'src/arch/drafter.zig:1:13 \[spec-layer-import\] f: forbidden anytype in speculation seam src/arch/drafter.zig'
expect_red "anytype forbidden in arch/spec_dispatch.zig" 'src/arch/spec_dispatch.zig:1:13 \[spec-layer-import\] g: forbidden anytype in speculation seam src/arch/spec_dispatch.zig'
expect_red "trunk drafter dsv41_drafter importing generate.zig" 'src/dsv41/dsv41_drafter.zig:1:11 \[spec-layer-import\] -: forbidden upward/cycle @import("../generate.zig")'
expect_red "trunk drafter qwen4_mtp_batch importing mtp_round.zig" 'src/qwen4/qwen4_mtp_batch.zig:1:12 \[spec-layer-import\] -: forbidden upward/cycle @import("../mtp_round.zig")'

tree
mkdir -p "$TMP/t/src/spec"
printf '%s\n' 'const mlx = @import("mlx.zig");' 'pub fn f() void { _ = mlx; }' > "$TMP/t/src/spec_kind.zig"
printf '%s\n' 'pub fn qwen4Helper() void {}' > "$TMP/t/src/spec_commit.zig"
printf '%s\n' 'pub const tag = "dsv41";' > "$TMP/t/src/spec_stats.zig"
printf '%s\n' 'const d = @import("../dsv41/dsv41_forward.zig");' 'pub fn f() void { _ = d; }' > "$TMP/t/src/spec/decode_state.zig"
expect_red "Rank 0 spec_kind importing mlx.zig" 'src/spec_kind.zig:1:13 \[spec-layer-import\] -: forbidden runtime/arch @import("mlx.zig")'
expect_red "Rank 2 spec_commit mentioning arch name in identifier" 'src/spec_commit.zig:1:8 \[spec-layer-import\] qwen4Helper: forbidden arch name'
expect_red "Rank 0 spec_stats mentioning arch name in string literal" 'src/spec_stats.zig:1:17 \[spec-layer-import\] -: forbidden arch name'
expect_red "spec/decode_state.zig importing concrete arch folder" 'src/spec/decode_state.zig:1:11 \[spec-layer-import\] -: forbidden arch @import("../dsv41/dsv41_forward.zig")'

tree
mkdir -p "$TMP/t/src/arch" "$TMP/t/src/dsv41" "$TMP/t/src/qwen4" "$TMP/t/src/scheduler"
printf '%s\n' 'const std = @import("std");' 'pub const SpecParadigm = enum { none, autoregressive_mtp, parallel_block, legacy_dflash };' 'pub fn ok() usize { return @sizeOf(std.mem.Allocator); }' > "$TMP/t/src/spec_kind.zig"
printf '%s\n' 'const sk = @import("spec_kind.zig");' 'pub fn ok() sk.SpecParadigm { return .none; }' > "$TMP/t/src/spec_commit.zig"
printf '%s\n' 'const sc = @import("spec_commit.zig");' 'pub fn ok() void { _ = sc; }' > "$TMP/t/src/drafter_round.zig"
printf '%s\n' 'const sc = @import("spec_commit.zig");' 'pub fn ok() void { _ = sc; }' > "$TMP/t/src/dflash_round.zig"
printf '%s\n' 'const sc = @import("spec_commit.zig");' 'pub fn ok() void { _ = sc; }' > "$TMP/t/src/mtp_round.zig"
printf '%s\n' 'pub fn ok(x: u32) u32 { return x; }' > "$TMP/t/src/arch/drafter.zig"
printf '%s\n' 'pub fn ok(x: u32) u32 { return x; }' > "$TMP/t/src/arch/spec_dispatch.zig"
printf '%s\n' 'const sd = @import("arch/spec_dispatch.zig");' 'pub fn ok() void { _ = sd; }' > "$TMP/t/src/scheduler.zig"
printf '%s\n' 'const sk = @import("../spec_kind.zig");' 'pub fn ok() void { _ = sk; }' > "$TMP/t/src/scheduler/token_sink.zig"
printf '%s\n' 'const sk = @import("../spec_kind.zig");' 'pub fn ok() void { _ = sk; }' > "$TMP/t/src/dsv41/dsv41_drafter.zig"
expect_green "valid paradigm-separated, arch-neutral, concrete-typed speculation DAG stays green"

# rule shared-arch-seam
tree
printf '%s\n' 'pub fn f() void { _ = @import("dsv41/dsv41_serving.zig"); }' > "$TMP/t/src/scheduler.zig"
expect_red "shared file importing concrete arch folder" 'src/scheduler.zig:1:23 \[shared-arch-seam\] f: forbidden concrete architecture @import("dsv41/dsv41_serving.zig")'

tree
printf '%s\n' 'pub fn f() void { _ = @import("hy4flash/" ++ "hy4_model.zig"); }' > "$TMP/t/src/cooler_warm.zig"
expect_red "shared file concatenated concrete arch import" 'src/cooler_warm.zig:1:23 \[shared-arch-seam\] f: forbidden concrete architecture @import("hy4flash/hy4_model.zig")'

tree
printf '%s\n' 'pub fn f() void { const p = "arch/serve.zig"; _ = @import(p); }' > "$TMP/t/src/scheduler.zig"
expect_red "shared file non-literal @import fails closed" 'src/scheduler.zig:1:51 \[shared-arch-seam\] f: forbidden non-literal @import(...)'

tree
printf '%s\n' 'const T = enum { dsv41, other };' 'pub fn f(h: T) bool { return h == .dsv41; }' > "$TMP/t/src/scheduler.zig"
expect_red "shared file architecture enum literal" "src/scheduler.zig:2:36 \[shared-arch-seam\] f: forbidden architecture enum literal '.dsv41'"

tree
printf '%s\n' 'const H = struct { dsv41: u32 = 0 };' 'pub fn f(h: H) u32 { return h.dsv41; }' > "$TMP/t/src/scheduler.zig"
expect_red "shared file architecture field access" "src/scheduler.zig:2:31 \[shared-arch-seam\] f: forbidden architecture field access '.dsv41'"

tree
printf '%s\n' \
  'pub fn a(s: []const u8) bool { return s.len == "hy4flash".len; }' \
  'pub fn b() []const u8 { return "ds" ++ "v41"; }' \
  'pub fn c() []const u8 { return "qwen\x34_exp"; }' \
  'pub fn d() []const u8 { return "step5"; }' \
  'pub fn e() []const u8 { return' \
  '    \\inline void dsv41_helper() {}' \
  '; }' > "$TMP/t/src/cooler_warm.zig"
expect_red "shared file string literal naming hy4flash" "src/cooler_warm.zig:1:48 \[shared-arch-seam\] a: forbidden architecture name 'hy4flash' in string literal"
expect_red "shared file concatenated string literal naming dsv41" "src/cooler_warm.zig:2:32 \[shared-arch-seam\] b: forbidden architecture name 'dsv41' in string literal"
expect_red "shared file escaped string literal naming qwen4" "src/cooler_warm.zig:3:32 \[shared-arch-seam\] c: forbidden architecture name 'qwen4' in string literal"
expect_red "shared file word-bounded string literal naming step5" "src/cooler_warm.zig:4:32 \[shared-arch-seam\] d: forbidden architecture name 'step5' in string literal"
expect_red "shared file multiline string literal naming dsv41" "src/cooler_warm.zig:6:5 \[shared-arch-seam\] e: forbidden architecture name 'dsv41' in string literal"

tree
printf '%s\n' 'pub fn f() void { _ = @import("dsv41"); }' 'pub fn g() void { _ = @import("qwen4_core"); }' > "$TMP/t/src/scheduler.zig"
expect_red "shared file non-.zig named arch module import dsv41" 'src/scheduler.zig:1:23 \[shared-arch-seam\] f: forbidden concrete architecture module @import("dsv41")'
expect_red "shared file non-.zig named arch module import qwen4_core" 'src/scheduler.zig:2:23 \[shared-arch-seam\] g: forbidden concrete architecture module @import("qwen4_core")'

tree
printf '%s\n' \
  'const T = enum { dsv41, other };' \
  'const H = struct { dsv41: u32 = 0, is_dsv41: bool = false, glm5_vision: bool = false };' \
  'pub fn a(h: T) bool { return h == .@"ds\x7641"; }' \
  'pub fn b(h: H) u32 { return h.@"ds\x7641"; }' \
  'pub fn c() H { return .{ .dsv41 = 1 }; }' \
  'pub fn d() H { return H{ .@"ds\x7641" = 1 }; }' \
  'pub fn e(h: H) bool { return h.is_dsv41 or h.glm5_vision; }' \
  'pub fn f() !void { return error.InvalidQwen4ConfigField; }' > "$TMP/t/src/scheduler.zig"
expect_red "escaped enum literal bypass blocked" "src/scheduler.zig:3:36 \[shared-arch-seam\] a: forbidden architecture enum literal '.dsv41'"
expect_red "escaped field access bypass blocked" "src/scheduler.zig:4:31 \[shared-arch-seam\] b: forbidden architecture field access '.dsv41'"
expect_red "struct init field name bypass blocked" "src/scheduler.zig:5:27 \[shared-arch-seam\] c: forbidden architecture field initializer '.dsv41'"
expect_red "escaped typed struct init field name bypass blocked" "src/scheduler.zig:6:27 \[shared-arch-seam\] d: forbidden architecture field initializer '.dsv41'"
expect_red "arch-prefixed/suffixed field accesses blocked" "src/scheduler.zig:7:32 \[shared-arch-seam\] e: forbidden architecture field access '.is_dsv41'"
expect_red "arch-prefixed glm5_vision field access blocked" "src/scheduler.zig:7:46 \[shared-arch-seam\] e: forbidden architecture field access '.glm5_vision'"
expect_red "arch-named error value blocked" "src/scheduler.zig:8:33 \[shared-arch-seam\] f: forbidden architecture error value 'error.InvalidQwen4ConfigField'"
expect_red "arch-named container field declaration blocked" "src/scheduler.zig:2:36 \[shared-arch-seam\] is_dsv41: forbidden architecture field declaration 'is_dsv41'"

tree
printf '%s\n' \
  'const T = struct { d: u32 = 0 };' \
  'pub fn a() bool { const p = "ds"; return @hasField(T, p ++ "v41"); }' \
  'pub fn b(h: T) u32 { return @field(h, @as([]const u8, "ds") ++ "v41"); }' \
  'pub fn c(h: T) u32 { return @field(h, comptime blk: { const p = "ds"; break :blk p ++ "v41"; }); }' \
  'pub fn d() bool { const k = [_]u8{ '\''d'\'', '\''s'\'', '\''v'\'', '\''4'\'', '\''1'\'' }; return @hasField(T, &k); }' \
  'pub fn e() []const u8 { const p = "ds"; return p ++ "v41"; }' \
  'pub fn f() []const u8 { return (if (true) "ds" else "") ++ "v41"; }' \
  'pub fn g(h: T, x: []const u8) u32 { return @field(h, x ++ "v41"); }' > "$TMP/t/src/scheduler.zig"
expect_red "const-indirected @hasField concat blocked" "src/scheduler.zig:2:55 \[shared-arch-seam\] a: forbidden architecture name 'dsv41' in @hasField field argument"
expect_red "@as-wrapped @field concat blocked" "src/scheduler.zig:3:39 \[shared-arch-seam\] b: forbidden architecture name 'dsv41' in @field field argument"
expect_red "comptime block @field concat blocked" "src/scheduler.zig:4:39 \[shared-arch-seam\] c: forbidden architecture name 'dsv41' in @field field argument"
expect_red "char-array @hasField blocked" "src/scheduler.zig:5:83 \[shared-arch-seam\] d: forbidden architecture name 'dsv41' in @hasField field argument"
expect_red "const-indirected string concat blocked" "src/scheduler.zig:6:48 \[shared-arch-seam\] e: forbidden architecture name 'dsv41' in string literal"
expect_red "if-wrapped string concat blocked" "src/scheduler.zig:7:32 \[shared-arch-seam\] f: forbidden architecture name 'dsv41' in string literal"
expect_red "unresolvable dynamic @field concat fails closed" "src/scheduler.zig:8:54 \[shared-arch-seam\] g: forbidden unresolvable dynamic field-name expression in @field"

tree
printf '%s\n' \
  'pub const legacy_hdr = "dsv41_nax_r";' \
  'pub const evil = @import("dsv41/dsv41_serving.zig");' > "$TMP/t/src/metal_def.zig"
echo 'shared-arch-seam src/metal_def.zig:legacy_hdr legacy NAX helper' > "$TMP/t/allow"
expect_red "declaration-scoped allowlist does not blind sibling top-level @import" 'src/metal_def.zig:2:18 \[shared-arch-seam\] evil: forbidden concrete architecture @import("dsv41/dsv41_serving.zig")'

tree
mkdir -p "$TMP/t/src/arch" "$TMP/t/src/dsv41" "$TMP/t/src/encoder"
printf '%s\n' 'pub const dsv41 = @import("../dsv41/arch.zig");' > "$TMP/t/src/arch/registry.zig"
printf '%s\n' 'pub fn ok() []const u8 { return "dsv41"; }' > "$TMP/t/src/dsv41/arch.zig"
printf '%s\n' 'pub fn ok() []const u8 { return "hy4flash"; }' > "$TMP/t/src/cooler_warm_test.zig"
printf '%s\n' 'pub const d = @import("dsv41/arch.zig");' > "$TMP/t/src/tests_server.zig"
printf '%s\n' 'pub fn ok() []const u8 { return "qwen4_exp"; }' > "$TMP/t/src/encoder/source.zig"
printf '%s\n' \
  'const serve = @import("arch/serve.zig");' \
  'const cooler = @import("arch/cooler.zig");' \
  'const Tag = enum { a, b };' \
  'pub fn ok(s: anytype, comptime field_name: []const u8, tag: Tag) []const u8 {' \
  '    _ = serve; _ = cooler; _ = @hasField(@TypeOf(s), field_name); _ = @hasField(@TypeOf(s), @tagName(tag));' \
  '    return "steps flash multiple deepseek";' \
  '}' \
  'fn testHelper() []const u8 { return "hy_v4_flash"; }' \
  'test "arch tests allowed" { _ = testHelper(); _ = "qwen4_exp"; _ = .dsv41; }' > "$TMP/t/src/cooler_warm.zig"
expect_green "arch-neutral shared code, generic @hasField(T, param/@tagName), registry, arch folders, tests, testOnly helpers, and encoder stay green"

# cooler-no-mlx-import: tensor/api.zig, step5/**, hy4flash/** non-test files never import mlx.zig
tree
mkdir -p "$TMP/t/src/tensor" "$TMP/t/src/step5" "$TMP/t/src/hy4flash"
printf '%s\n' 'const mlx = @import("../mlx.zig");' 'pub fn f() void { _ = mlx; }' > "$TMP/t/src/tensor/api.zig"
expect_red "tensor/api.zig importing mlx.zig" 'src/tensor/api.zig:1:13 \[cooler-no-mlx-import\] -: forbidden @import("../mlx.zig")'

tree
mkdir -p "$TMP/t/src/step5" "$TMP/t/src/hy4flash"
printf '%s\n' 'const mlx = @import("../mlx.zig");' 'pub fn f() void { _ = mlx; }' > "$TMP/t/src/step5/step5_forward.zig"
printf '%s\n' 'const mlx = @import("../mlx.zig");' 'pub fn g() void { _ = mlx; }' > "$TMP/t/src/hy4flash/hy4_model.zig"
expect_red "step5 prod file importing mlx.zig" 'src/step5/step5_forward.zig:1:13 \[cooler-no-mlx-import\] -: forbidden @import("../mlx.zig")'
expect_red "hy4flash prod file importing mlx.zig" 'src/hy4flash/hy4_model.zig:1:13 \[cooler-no-mlx-import\] -: forbidden @import("../mlx.zig")'

tree
mkdir -p "$TMP/t/src/step5/sub" "$TMP/t/src/hy4flash" "$TMP/t/src/tensor"
printf '%s\n' \
  'const a = @import("./../step5/../mlx.zig");' \
  'const b = @import("../" ++ "mlx.zig");' \
  'const c = @import(' '    \\../mlx.zig' ');' \
  'const p = "../mlx.zig";' \
  'const d = @import(p);' \
  'const e = @import("../MLX.zig");' \
  'const f = @import("mlx");' \
  'pub fn use() void { _ = .{ a, b, c, d, e, f }; }' > "$TMP/t/src/step5/step5_bypass.zig"
printf '%s\n' 'pub fn g() void { _ = @import("../../mlx.zig"); }' > "$TMP/t/src/step5/sub/deep.zig"
expect_red "normalized relative path bypass blocked" 'src/step5/step5_bypass.zig:1:11 \[cooler-no-mlx-import\] -: forbidden @import("./../step5/../mlx.zig")'
expect_red "concat bypass blocked" 'src/step5/step5_bypass.zig:2:11 \[cooler-no-mlx-import\] -: forbidden @import("../mlx.zig")'
expect_red "multiline @import bypass blocked" 'src/step5/step5_bypass.zig:3:11 \[cooler-no-mlx-import\] -: forbidden @import("../mlx.zig")'
expect_red "non-literal const alias bypass blocked" 'src/step5/step5_bypass.zig:7:11 \[cooler-no-mlx-import\] -: forbidden non-literal @import'
expect_red "case-variant bypass blocked" 'src/step5/step5_bypass.zig:8:11 \[cooler-no-mlx-import\] -: forbidden @import("../MLX.zig")'
expect_red "named module mlx bypass blocked" 'src/step5/step5_bypass.zig:9:11 \[cooler-no-mlx-import\] -: forbidden @import("mlx")'
expect_red "nested subdir fn-body relative mlx import blocked" 'src/step5/sub/deep.zig:1:23 \[cooler-no-mlx-import\] g: forbidden @import("../../mlx.zig")'

tree
mkdir -p "$TMP/t/src/tensor" "$TMP/t/src/step5" "$TMP/t/src/hy4flash"
printf '%s\n' 'const core = @import("core.zig");' 'pub fn f() void { _ = core; }' > "$TMP/t/src/tensor/api.zig"
printf '%s\n' 'const api = @import("../tensor/api.zig");' 'pub fn f() void { _ = api; }' > "$TMP/t/src/step5/step5_forward.zig"
printf '%s\n' 'const api = @import("../tensor/api.zig");' 'pub fn g() void { _ = api; }' > "$TMP/t/src/hy4flash/hy4_model.zig"
printf '%s\n' 'const mlx = @import("../mlx.zig");' 'test "oracle" { _ = mlx; }' > "$TMP/t/src/hy4flash/hy4_oracle_test.zig"
printf '%s\n' 'const mlx = @import("../mlx.zig");' 'test "oracle" { _ = mlx; }' > "$TMP/t/src/step5/step5_mtp_test.zig"
expect_green "tensor/api.zig, step5/hy4flash prod on api.zig, and *_test.zig oracle tests stay green"

# arch-test-scope: AST guard over all architectures (including hy4flash, step5, and dynamically discovered arch dirs)
taskpolicy -a "$ZIG" test scripts/lint/arch_test_scope.zig >"$TMP/out" 2>&1 || fail "scripts/lint/arch_test_scope.zig unit tests pass"

tree
printf '%s\n' \
  'test "GLM planted outside its folder" {}' \
  'test "Hy4-Flash vision planted" {}' \
  'test "Step-5 video planted" {}' \
  'test "hy\x34 escaped planted" {}' \
  'test step5_ident_planted {}' > "$TMP/t/src/engine.zig"
expect_red "arch-test-scope catches GLM in shared file" 'src/engine.zig:1:1 \[arch-test-scope\] GLM_planted_outside_its_folder:'
expect_red "arch-test-scope catches Hy4-Flash in shared file" 'src/engine.zig:2:1 \[arch-test-scope\] Hy4_Flash_vision_planted:'
expect_red "arch-test-scope catches Step-5 in shared file" 'src/engine.zig:3:1 \[arch-test-scope\] Step_5_video_planted:'
expect_red "arch-test-scope catches escaped hy4 literal" 'src/engine.zig:4:1 \[arch-test-scope\] hy_x34_escaped_planted:'
expect_red "arch-test-scope catches identifier test name" 'src/engine.zig:5:1 \[arch-test-scope\] step5_ident_planted:'

tree
mkdir -p "$TMP/t/src/mimo2" "$TMP/t/src/nova7"
printf '%s\n' 'pub const tag = 1;' > "$TMP/t/src/nova7/arch.zig"
printf '%s\n' 'test "qwen4 planted in another folder" {}' > "$TMP/t/src/mimo2/mimo_other.zig"
printf '%s\n' 'test "nova7 planted outside its dynamic folder" {}' > "$TMP/t/src/engine.zig"
expect_red "arch-test-scope catches cross-arch test in wrong arch folder" 'src/mimo2/mimo_other.zig:1:1 \[arch-test-scope\] qwen4_planted_in_another_folder:'
expect_red "arch-test-scope discovers dynamic arch folders via arch.zig" 'src/engine.zig:1:1 \[arch-test-scope\] nova7_planted_outside_its_dynamic_folder:'

tree
mkdir -p "$TMP/t/src/hy4flash" "$TMP/t/src/step5" "$TMP/t/src/encoder" "$TMP/t/src/nova7"
printf '%s\n' 'pub const tag = 1;' > "$TMP/t/src/nova7/arch.zig"
printf '%s\n' 'test "Hy4-Flash own folder" {}' > "$TMP/t/src/hy4flash/hy4_model.zig"
printf '%s\n' 'test "Step-5 own folder" {}' > "$TMP/t/src/step5/step5_model.zig"
printf '%s\n' 'test "nova7 own dynamic folder" {}' > "$TMP/t/src/nova7/model.zig"
printf '%s\n' 'test "step5 convert in encoder" {}' > "$TMP/t/src/encoder/step5.zig"
printf '%s\n' 'test "step 5 of pipeline" {}' 'test {}' > "$TMP/t/src/engine.zig"
expect_green "arch-test-scope allows own folders, dynamic arch folder, encoder, unnamed tests, and near misses"

# bench-no-tests: AST guard replacing build.zig's guardBenchFiles substring scan
taskpolicy -a "$ZIG" test scripts/lint/bench_no_tests.zig >"$TMP/out" 2>&1 || fail "scripts/lint/bench_no_tests.zig unit tests pass"

tree
mkdir -p "$TMP/t/src/qwen4" "$TMP/t/src/hy4flash" "$TMP/t/src/exl3_ubench"
printf '%s\n' 'test "named bench test" {}' 'test {}' 'test ident_bench_test {}' > "$TMP/t/src/ubench_shared.zig"
printf '\ttest "tabbed bench test" {}\n' > "$TMP/t/src/qwen4/ubench_qwen4.zig"
printf '%s\n' 'const S = struct { test "nested bench test" {} };' > "$TMP/t/src/hy4flash/ubench.zig"
printf '%s\n' 'test "util bench test" {}' > "$TMP/t/src/exl3_ubench/bench_util.zig"
expect_red "bench-no-tests catches named test in ubench_shared.zig" 'src/ubench_shared.zig:1:1 \[bench-no-tests\] named_bench_test:'
expect_red "bench-no-tests catches unnamed test {} in ubench_shared.zig" 'src/ubench_shared.zig:2:1 \[bench-no-tests\] (unnamed):'
expect_red "bench-no-tests catches identifier test in ubench_shared.zig" 'src/ubench_shared.zig:3:1 \[bench-no-tests\] ident_bench_test:'
expect_red "bench-no-tests catches tabbed test in arch ubench" 'src/qwen4/ubench_qwen4.zig:1:2 \[bench-no-tests\] tabbed_bench_test:'
expect_red "bench-no-tests catches nested struct test in hy4flash ubench" 'src/hy4flash/ubench.zig:1:20 \[bench-no-tests\] nested_bench_test:'
expect_red "bench-no-tests catches test inside exl3_ubench/" 'src/exl3_ubench/bench_util.zig:1:1 \[bench-no-tests\] util_bench_test:'

tree
mkdir -p "$TMP/t/src/custom"
printf '%s\n' '.{ .benches = .{"src/custom/perf_probe.zig"} }' > "$TMP/t/src/custom/build_roots.zon"
printf '%s\n' 'test "listed in build_roots.zon" {}' > "$TMP/t/src/custom/perf_probe.zig"
expect_red "bench-no-tests catches test in custom bench listed in build_roots.zon" 'src/custom/perf_probe.zig:1:1 \[bench-no-tests\] listed_in_build_roots_zon:'

tree
printf '%s\n' 'test "report keeps its tests" {}' > "$TMP/t/src/ubench_report.zig"
printf '%s\n' 'test "fixtures keep tests" {}' > "$TMP/t/src/ubench_report_fixtures_test.zig"
printf '%s\n' '// test "comment only" {}' 'pub const s = "test \"string\" {}";' > "$TMP/t/src/ubench_shared.zig"
expect_green "bench-no-tests allows ubench_report.zig, *_test.zig, and comments/strings in benches"

# rule testing-expect-error
tree
printf '%s\n' 'const std = @import("std");' 'test "raw std" {' '    try std.testing.expectError(error.Boom, error.Boom);' '}' > "$TMP/t/src/p.zig"
expect_red "raw std.testing.expectError" "src/p.zig:3:21 \[testing-expect-error\] raw_std: std.testing.expectError formats payloads"

tree
printf '%s\n' 'const std = @import("std");' 'const testing = std.testing;' 'test "alias testing" {' '    try testing.expectError(error.Boom, error.Boom);' '}' > "$TMP/t/src/p.zig"
expect_red "testing.expectError alias" "src/p.zig:4:17 \[testing-expect-error\] alias_testing: testing.expectError formats payloads"

tree
printf '%s\n' 'const std = @import("std");' 'test "alias t" {' '    const t = std.testing;' '    try t.expectError(error.Boom, error.Boom);' '}' > "$TMP/t/src/p.zig"
expect_red "local t = std.testing alias" "src/p.zig:4:11 \[testing-expect-error\] alias_t: t.expectError formats payloads"

tree
printf '%s\n' 'test "inline import" {' '    try @import("std").testing.expectError(error.Boom, error.Boom);' '}' > "$TMP/t/src/p.zig"
expect_red "inline @import(\"std\").testing.expectError" "src/p.zig:2:32 \[testing-expect-error\] inline_import: std.testing.expectError formats payloads"

tree
printf '%s\n' 'const std = @import("std");' 'const ee = std.testing.expectError;' 'pub fn f() void { _ = ee; }' > "$TMP/t/src/p.zig"
expect_red "aliased std.testing.expectError reference" "src/p.zig:2:24 \[testing-expect-error\] -: std.testing.expectError formats payloads"

tree
printf '%s\n' 'const std = @import("std");' 'const s = std;' 'const t = s.testing;' 'test "chained std" {' '    try t.expectError(error.Boom, error.Boom);' '}' > "$TMP/t/src/p.zig"
expect_red "chained std alias testing.expectError" "src/p.zig:5:11 \[testing-expect-error\] chained_std: t.expectError formats payloads"

tree
printf '%s\n' 'const std = @import("std");' 'const s = std;' 'const ee = s.testing.expectError;' 'pub fn f() void { _ = ee; }' > "$TMP/t/src/p.zig"
expect_red "chained std alias expectError ref" "src/p.zig:3:22 \[testing-expect-error\] -: std.testing.expectError formats payloads"

tree
printf '%s\n' 'const Lib = struct { const zig_std = @import("std"); };' 'const std = Lib.zig_std;' 'test "unresolved std alias" {' '    try std.testing.expectError(error.Boom, error.Boom);' '}' > "$TMP/t/src/p.zig"
expect_red "unresolved field-access std alias" "src/p.zig:4:21 \[testing-expect-error\] unresolved_std_alias: std.testing.expectError formats payloads"

tree
printf '%s\n' 'const std = @import("std");' 'const expectError = @import("test_expect.zig").expectError;' 'const te = @import("test_expect.zig");' \
  'const Fake = struct { fn expectError(_: Fake) void {} };' \
  'const A = struct { const t = std.testing; };' \
  'const B = struct { fn use(t: Fake) void { t.expectError(); } };' \
  'test "helper" {' '    try expectError(error.Boom, error.Boom);' '    try te.expectError(error.Boom, error.Boom);' '}' \
  'test "sibling blocks" {' '    {' '        const t = std.testing;' '        _ = t;' '    }' '    {' '        const t: Fake = .{};' '        t.expectError();' '    }' '}' \
  'fn shadow(t: Fake) void {' '    t.expectError();' '}' \
  'comptime { _ = A; _ = B; _ = shadow; }' > "$TMP/t/src/p.zig"
printf '%s\n' 'const std = @import("std");' 'pub fn expectError(e: anyerror, a: anytype) !void { try std.testing.expectError(e, a); }' > "$TMP/t/src/test_expect.zig"
expect_green "test_expect.expectError, test_expect.zig itself, sibling blocks/containers, and shadowed param"

# the allowlist
tree
printf '%s\n' 'const S = struct { x: u32 };' 'fn handleOf(s: *S) *S { return s; }' 'fn f(self: *const S) *S {' \
  '    return handleOf(@constCast(self));' '}' > "$TMP/t/src/p.zig"
echo 'const-write src/p.zig:f dispatch only, never written' > "$TMP/t/allow"
expect_green "an allowlisted dispatch"
echo 'const-write src/p.zig:other no such fn' >> "$TMP/t/allow"
expect_red "a stale allowlist entry" "stale entry 'const-write src/p.zig:other'"
echo 'const-write src/q.zig:f wrong file' > "$TMP/t/allow"
expect_red "an entry for another file" "\[const-write\] f:"
echo 'no-such-rule src/p.zig:f reason' > "$TMP/t/allow"
expect_red "an unknown rule" "unknown rule 'no-such-rule'"

tree
printf '%s\n' 'const S = struct { x: u32 };' 'fn f(self: *const S) void {' '    @constCast(self).x = 1;' '}' > "$TMP/t/src/p.zig"
echo 'const-write src/p.zig:f' > "$TMP/t/allow"
expect_red "an allowlist entry with no reason" "allowlist: 'const-write src/p.zig:f' needs <rule> <file>:<fn> <reason>"

# the real tree
"$TMP/lint" src tests/guards/lint.allow >"$TMP/out" 2>&1 || fail "the real src/ passes with tests/guards/lint.allow"

[ "$FAIL" -eq 0 ] || { echo "FAIL"; exit 1; }
echo "PASS"
