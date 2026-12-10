//! Value rules the launch-flag parser applies before anything loads. MLX-free, so a host test pins them.
const std = @import("std");

/// True when the flag at `args[i]` is followed by its value: a flag never takes the next flag as its value.
pub fn follows(args: []const []const u8, i: usize) bool {
    return i + 1 < args.len and !std.mem.startsWith(u8, args[i + 1], "--");
}

pub fn isHelp(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h");
}

/// The launch flags `cli_flags.parseLaunchArgs` (and `loop_spec`) read a value for. An unparsed argument named here
/// lacked its value; any other flag is unknown. Arch-owned flags answer through `arch_flags.options`.
pub const launch_value_flags = [_][]const u8{
    "--model",             "--port",             "--host",                  "--tool",              "--edit",
    "--prompt",            "-p",                 "--max-tokens",            "--temp",              "--top-p",
    "--top-k",             "--ctx-size",         "--config-overrides",      "--timeout",           "--drafter",
    "--api-key",           "--api-key-env",      "--admin-key",             "--admin-key-env",     "--drafter-min-depth",
    "--drafter-max-depth", "--mtp-min-depth",    "--mtp-max-depth",         "--max-mtp-ctx",       "--log-level",
    "--log-file",          "--parent-pid",       "--rank",                  "--world-size",        "--tp-coord",
    "--ibv-devices",       "--prefix-cache-mem", "--prefix-cache-disk",     "--preserve-thinking", "--ssm-checkpoint-max",
    "--wired",             "--wired-margin-gib", "--expert-pick-tolerance", "--expert-cache-bias", "--prefill-decode-share",
    "--max-concurrent",    "--model-dir",        "--max-resident-models",   "--max-resident-mem",  "--gpu-warm-secs",
    "--idle-evict-secs",   "--kv-quant",         "--memory-budget-gb",      "--ssd-budget-gb",     "--ssd-prefetch",
    "--loop-depth",        "--loopcd-omega",     "--loopcd-ref",            "--loop-exit-cos",     "--think",
    "--mcp-port",          "--mcp-root",         "--fast-model",
};

pub fn isLaunchValueFlag(arg: []const u8) bool {
    for (launch_value_flags) |f| if (std.mem.eql(u8, arg, f)) return true;
    return false;
}

/// A whole number written in plain decimal digits: `std.fmt.parseInt` also takes a leading `+` and `_`
/// separators (`+80`, `8_0`), which no flag documents; signed `T` takes one leading `-`. Null on
/// anything else or on overflow.
pub fn parseDigits(comptime T: type, text: []const u8) ?T {
    const digits = if (@typeInfo(T).int.signedness == .signed and std.mem.startsWith(u8, text, "-")) text[1..] else text;
    if (digits.len == 0) return null;
    for (digits) |c| if (!std.ascii.isDigit(c)) return null;
    return std.fmt.parseInt(T, text, 10) catch null;
}

/// A TCP port a server can bind: 1..65535.
pub fn parsePort(text: []const u8) ?u16 {
    const n = parseDigits(u16, text) orelse return null;
    return if (n == 0) null else n;
}

/// A sampling temperature: finite, from 0 to 2 (matching request_fields).
pub fn parseTemperature(text: []const u8) ?f32 {
    const v = std.fmt.parseFloat(f32, text) catch return null;
    return if (std.math.isFinite(v) and v >= 0 and v <= 2) v else null;
}

/// A top-p mass: above 0, at most 1.
pub fn parseTopP(text: []const u8) ?f32 {
    const v = std.fmt.parseFloat(f32, text) catch return null;
    return if (std.math.isFinite(v) and v > 0 and v <= 1) v else null;
}

/// A top-k cap: whole number from 0 to 1000 (0 = off, matching request_fields).
pub fn parseTopK(text: []const u8) ?u32 {
    const n = parseDigits(u32, text) orelse return null;
    return if (n <= 1000) n else null;
}

/// Maximum byte length of a `--fast-model` / `server.board.fast_model` model identifier.
pub const MAX_FAST_MODEL_BYTES: usize = 256;

/// A model ID for `--fast-model`: non-empty, <= 256 bytes, no leading/trailing spaces, no ASCII control bytes.
pub fn parseFastModel(text: []const u8) ?[]const u8 {
    if (text.len == 0 or text.len > MAX_FAST_MODEL_BYTES) return null;
    if (text[0] == ' ' or text[text.len - 1] == ' ') return null;
    for (text) |c| {
        if (c < 0x20 or c == 0x7f) return null;
    }
    return text;
}

test "flag value: a flag does not take the next flag as its value" {
    const t = std.testing;
    try t.expect(follows(&.{ "--api-key", "k" }, 0));
    try t.expect(follows(&.{ "--temp", "-1" }, 0));
    try t.expect(!follows(&.{ "--api-key", "--port", "18901" }, 0));
    try t.expect(!follows(&.{"--api-key"}, 0));
}

test "flag value: ports are 1..65535" {
    const t = std.testing;
    try t.expectEqual(@as(?u16, 18901), parsePort("18901"));
    try t.expectEqual(@as(?u16, 65535), parsePort("65535"));
    try t.expectEqual(@as(?u16, null), parsePort("0"));
    try t.expectEqual(@as(?u16, null), parsePort("70000"));
    try t.expectEqual(@as(?u16, null), parsePort("-1"));
    try t.expectEqual(@as(?u16, null), parsePort("http"));
    try t.expectEqual(@as(?u16, null), parsePort("+80"));
    try t.expectEqual(@as(?u16, null), parsePort("8_0"));
    try t.expectEqual(@as(?u16, null), parsePort(""));
}

test "flag value: whole numbers are plain digits, with no sign or underscore" {
    const t = std.testing;
    try t.expectEqual(@as(?u32, 80), parseDigits(u32, "80"));
    try t.expectEqual(@as(?u32, 8), parseDigits(u32, "08"));
    try t.expectEqual(@as(?u32, null), parseDigits(u32, "+80"));
    try t.expectEqual(@as(?u32, null), parseDigits(u32, "-0"));
    try t.expectEqual(@as(?u32, null), parseDigits(u32, "8_0"));
    try t.expectEqual(@as(?u32, null), parseDigits(u32, " 8"));
    try t.expectEqual(@as(?u32, null), parseDigits(u32, "99999999999"));
    try t.expectEqual(@as(?i32, -1), parseDigits(i32, "-1"));
    try t.expectEqual(@as(?i32, null), parseDigits(i32, "-"));
    try t.expectEqual(@as(?i32, null), parseDigits(i32, "+1"));
    try t.expectEqual(@as(?i32, null), parseDigits(i32, "-1_0"));
    try t.expectEqual(@as(?u32, null), parseTopK("+40"));
}

test "flag value: temperature is in [0, 2], top-p is in (0, 1], and top-k is in [0, 1000]" {
    const t = std.testing;
    try t.expectEqual(@as(?f32, 0), parseTemperature("0"));
    try t.expectEqual(@as(?f32, 1.5), parseTemperature("1.5"));
    try t.expectEqual(@as(?f32, 2.0), parseTemperature("2.0"));
    try t.expectEqual(@as(?f32, null), parseTemperature("2.01"));
    try t.expectEqual(@as(?f32, null), parseTemperature("3.0"));
    try t.expectEqual(@as(?f32, null), parseTemperature("-1"));
    try t.expectEqual(@as(?f32, null), parseTemperature("nan"));
    try t.expectEqual(@as(?f32, 1), parseTopP("1"));
    try t.expectEqual(@as(?f32, 0.9), parseTopP("0.9"));
    try t.expectEqual(@as(?f32, null), parseTopP("0"));
    try t.expectEqual(@as(?f32, null), parseTopP("2"));
    try t.expectEqual(@as(?u32, 0), parseTopK("0"));
    try t.expectEqual(@as(?u32, 40), parseTopK("40"));
    try t.expectEqual(@as(?u32, 1000), parseTopK("1000"));
    try t.expectEqual(@as(?u32, null), parseTopK("1001"));
    try t.expectEqual(@as(?u32, null), parseTopK("2000"));
    try t.expectEqual(@as(?u32, null), parseTopK("-1"));
}

test "flag value: --think is listed in launch_value_flags" {
    const t = std.testing;
    try t.expect(isLaunchValueFlag("--think"));
    try t.expect(isLaunchValueFlag("--wired"));
    try t.expect(isLaunchValueFlag("--loop-depth"));
    try t.expect(isLaunchValueFlag("--loop-exit-cos"));
    try t.expect(isLaunchValueFlag("--admin-key"));
    try t.expect(isLaunchValueFlag("--admin-key-env"));
    try t.expect(isLaunchValueFlag("--fast-model"));
    try t.expect(!isLaunchValueFlag("--no-such-flag"));
}

test "flag value: parseFastModel accepts valid model IDs and rejects empty, blank, overlong, or control bytes" {
    const t = std.testing;
    try t.expectEqualStrings("small-4bpw", parseFastModel("small-4bpw").?);
    try t.expectEqualStrings("org/small-model", parseFastModel("org/small-model").?);
    try t.expectEqual(@as(?[]const u8, null), parseFastModel(""));
    try t.expectEqual(@as(?[]const u8, null), parseFastModel("   "));
    try t.expectEqual(@as(?[]const u8, null), parseFastModel(" small-4bpw"));
    try t.expectEqual(@as(?[]const u8, null), parseFastModel("small-4bpw "));
    try t.expectEqual(@as(?[]const u8, null), parseFastModel("bad\nid"));
    try t.expectEqual(@as(?[]const u8, null), parseFastModel("bad\x00id"));
    var overlong: [MAX_FAST_MODEL_BYTES + 1]u8 = @splat('a');
    try t.expectEqual(@as(?[]const u8, null), parseFastModel(&overlong));
}
