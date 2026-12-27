//! Unit tests extracted from `src/cli.zig`.
//! Rooted in `src/tests_server.zig` (`zig build test -Dtest-step=test-server`).
const std = @import("std");
const testing = std.testing;
const test_note = @import("test_note.zig");
const effort_mod = @import("effort.zig");
const model_discovery = @import("model_discovery.zig");
const log = @import("log.zig");
const repl_tools = @import("repl_tools.zig");
const hf_pull = @import("hf_pull.zig");
const pack_state = @import("pack_state.zig");
const model_settings = @import("model_settings.zig");
const cli = @import("cli.zig");
const expectError = @import("test_expect.zig").expectError;
const hooks = cli.test_hooks;

// Public API symbols from cli.zig
const ArgReject = cli.ArgReject;
const classifyUnparsedArg = cli.classifyUnparsedArg;
const parseFlagInt = cli.parseFlagInt;
const parseFlagFloat = cli.parseFlagFloat;
const max_aliases = cli.max_aliases;
const aliases = cli.aliases;
const isBeamsterRepo = cli.isBeamsterRepo;
const installedGb = cli.installedGb;
const Verdict = cli.Verdict;
const verdictFor = cli.verdictFor;
const aliasForRepo = cli.aliasForRepo;
const recommendedAlias = cli.recommendedAlias;
const tierWarning = cli.tierWarning;
const resolveShortName = cli.resolveShortName;
const checkPullable = cli.checkPullable;
const parsePullArgs = cli.parsePullArgs;
const ListOptions = cli.ListOptions;
const parseListArgs = cli.parseListArgs;
const hfCacheEnabled = cli.hfCacheEnabled;
const modelDestPath = cli.modelDestPath;
const shouldDefaultModelsRoot = cli.shouldDefaultModelsRoot;
const freeRepoFiles = cli.freeRepoFiles;
const parseTreeJson = cli.parseTreeJson;
const shouldDownload = cli.shouldDownload;
const Reporter = cli.Reporter;
const PullEvent = cli.PullEvent;
const statusKind = cli.statusKind;
const pullRepo = cli.pullRepo;
const resolveRelativeDir = cli.resolveRelativeDir;
const ensureModelAvailable = cli.ensureModelAvailable;
const ensureModelAvailableWithOptions = cli.ensureModelAvailableWithOptions;
const parseRepoSize = cli.parseRepoSize;
const FetchOutcome = cli.FetchOutcome;
const CatalogRow = cli.CatalogRow;
const fetchCatalogSizes = cli.fetchCatalogSizes;
const writeCatalog = cli.writeCatalog;
const parseRepoFiles = cli.parseRepoFiles;
const catalogRow = cli.catalogRow;
const catalogPackPath = cli.catalogPackPath;
const pullFolder = cli.pullFolder;
const formatSize = cli.formatSize;
const formatMemorySummary = cli.formatMemorySummary;
const Turn = cli.Turn;
const Think = cli.Think;
const ReplOptions = cli.ReplOptions;
const resolveReplApiKey = cli.resolveReplApiKey;
const isNoMtpLookupFlag = cli.isNoMtpLookupFlag;
const parseToolSwitch = cli.parseToolSwitch;
const ToolCommand = cli.ToolCommand;
const parseToolCommand = cli.parseToolCommand;
const parseEditCommand = cli.parseEditCommand;
const parseImageCommand = cli.parseImageCommand;
const parseCdCommand = cli.parseCdCommand;
const unquotePath = cli.unquotePath;
const ThinkFlag = cli.ThinkFlag;
const parseThinkFlag = cli.parseThinkFlag;
const ThinkCommand = cli.ThinkCommand;
const parseThinkCommand = cli.parseThinkCommand;
const acceptedEffort = cli.acceptedEffort;
const writeEffortRefusal = cli.writeEffortRefusal;
const writeEffortReroute = cli.writeEffortReroute;
const writeThinkSetting = cli.writeThinkSetting;
const parseModelEfforts = cli.parseModelEfforts;
const buildReplChatBody = cli.buildReplChatBody;
const ToolCall = cli.ToolCall;
const Reply = cli.Reply;
const formatReplStats = cli.formatReplStats;
const parseReplLine = cli.parseReplLine;
const max_tool_rounds = cli.max_tool_rounds;
const tool_cap_nudge = cli.tool_cap_nudge;
const TurnDriver = cli.TurnDriver;
const runToolTurn = cli.runToolTurn;
const writeReadyBanner = cli.writeReadyBanner;
const writeUpdateNotice = cli.writeUpdateNotice;
const formatPromptStatus = cli.formatPromptStatus;
const writePrompt = cli.writePrompt;
const isPromptFlag = cli.isPromptFlag;
const buildPromptBody = cli.buildPromptBody;

// Test-only hooks from cli.zig
const HfEnv = hooks.HfEnv;
const resolveHfToken = hooks.resolveHfToken;
const setPullMarker = hooks.setPullMarker;
const priorRow = hooks.priorRow;
const sealVerified = hooks.sealVerified;
const wantedFile = hooks.wantedFile;
const packChecksFor = hooks.packChecksFor;
const treeEntryDescends = hooks.treeEntryDescends;
const isModelDir = hooks.isModelDir;
const printModelRow = hooks.printModelRow;
const listLocalRoot = hooks.listLocalRoot;
const dirBytesOneLevel = hooks.dirBytesOneLevel;
const resolveReplApiKeyWithEnv = hooks.resolveReplApiKeyWithEnv;
const changeToolFolder = hooks.changeToolFolder;
const attachImage = hooks.attachImage;
const fetchReplModels = hooks.fetchReplModels;
const streamOneTurn = hooks.streamOneTurn;
const readReplStreamWithLimit = hooks.readReplStreamWithLimit;
const readPromptStream = hooks.readPromptStream;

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
    // Plain digits only: no `+` sign, no `_` separators.
    try testing.expectEqual(@as(?u32, null), parseFlagInt(u32, "+80", 0));
    try testing.expectEqual(@as(?u32, null), parseFlagInt(u32, "8_0", 0));
    try testing.expectEqual(@as(?i32, null), parseFlagInt(i32, "+1", -1));
    try testing.expectEqual(@as(?f32, 0.5), parseFlagFloat("0.5"));
    try testing.expectEqual(@as(?f32, null), parseFlagFloat("warm"));
    try testing.expectEqual(@as(?f32, null), parseFlagFloat("inf"));
}

test "--log-level: only the four levels parse" {
    try testing.expect(log.Level.fromString("debug") != null);
    try testing.expect(log.Level.fromString("verbose") == null);
    try testing.expect(log.Level.fromString("") == null);
}

test "cli: --no-mtp-lookup is its own flag, not --no-mtp" {
    try testing.expect(isNoMtpLookupFlag("--no-mtp-lookup"));
    for ([_][]const u8{ "--no-mtp", "--mtp", "--no-mtp-lookups", "--mtp-lookup" }) |other| {
        try testing.expect(!isNoMtpLookupFlag(other));
    }
}

test "cli: resolveShortName aliases, tags, org/repo, hf.co, unknown" {
    try test_note.needArchs(&.{ "qwen4", "dsv41" });
    // Bare alias picks the family default.
    try testing.expectEqualStrings("beamster/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw", resolveShortName("qwen3.8-flash-next").?.repo);
    // Tagged alias, case-insensitive.
    try testing.expectEqualStrings("beamster/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw", resolveShortName("qwen3.8-flash-next:2.75bpw").?.repo);
    // The packs the STQ series replaced are no longer short names.
    try testing.expect(resolveShortName("qwen3.8-flash-next:2.6bpw") == null);
    try testing.expect(resolveShortName("qwen3.8-flash-next:3bpw") == null);
    try testing.expectEqualStrings("beamster/Qwen3.8-Flash-Next-Sushi-STQ-4bpw", resolveShortName("QWEN3.8-FLASH-NEXT:4BPW").?.repo);
    // :latest behaves like bare.
    try testing.expectEqualStrings("beamster/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw", resolveShortName("qwen3.8-flash-next:latest").?.repo);
    // MiMo and GLM are retired: their short names no longer resolve.
    try testing.expect(resolveShortName("mimo-v2.6-flash") == null);
    try testing.expect(resolveShortName("MiMo-V2.6-Flash:2.3bpw") == null);
    try testing.expect(resolveShortName("glm-5.3-flash") == null);
    try testing.expect(resolveShortName("glm-5.3-flash:2bpw") == null);
    try testing.expectEqualStrings("beamster/Qwen3.8-Flash-Next-Sushi-STQ-2bpw", resolveShortName("qwen3.8-flash-next:2bpw").?.repo);
    // Qwen4-35B-A3B family (separate from qwen3.8-flash-next).
    try testing.expectEqualStrings("beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw", resolveShortName("qwen4-35b-a3b").?.repo);
    try testing.expectEqualStrings("beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw", resolveShortName("qwen4-35b-a3b:latest").?.repo);
    try testing.expectEqualStrings("beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw", resolveShortName("QWEN4-35B-A3B:4BPW").?.repo);
    try testing.expectEqualStrings("beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw", resolveShortName("qwen4-35b-a3b:3bpw").?.repo);
    try testing.expectEqualStrings("beamster/Qwen4-35B-A3B-Sushi-STQ-2.25bpw", resolveShortName("qwen4-35b-a3b:2.25bpw").?.repo);
    try testing.expectEqualStrings("beamster/Qwen4-35B-A3B-Sushi-STQ-2.25bpw", resolveShortName("QWEN4-35B-A3B:2.25BPW").?.repo);
    try testing.expect(resolveShortName("qwen4-35b-a3b:2bpw") == null);
    try testing.expectEqualStrings("beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw", resolveShortName("deepseek-v4.1-flash").?.repo);
    try testing.expectEqualStrings("beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw", resolveShortName("DeepSeek-V4.1-Flash:1.75bpw").?.repo);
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
    try testing.expectEqualStrings("beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw", (try checkPullable("qwen4-35b-a3b")).repo);
    try testing.expectEqualStrings("beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw", (try checkPullable("qwen4-35b-a3b:3bpw")).repo);
    try testing.expectEqualStrings("beamster/Qwen4-35B-A3B-Sushi-STQ-2.25bpw", (try checkPullable("qwen4-35b-a3b:2.25bpw")).repo);
    try testing.expectEqualStrings("beamster/Some-Pack", (try checkPullable("beamster/Some-Pack")).repo);
    try testing.expectEqualStrings("beamster/MiMo-V2.6-Flash-Sushi-2.3bpw", (try checkPullable("beamster/MiMo-V2.6-Flash-Sushi-2.3bpw")).repo);
    try testing.expectEqualStrings("beamster/Qwen3.8-Flash-Next-Sushi-4bpw", (try checkPullable("beamster/Qwen3.8-Flash-Next-Sushi-4bpw")).repo);
    try testing.expectEqualStrings("beamster/Some-Pack", (try checkPullable("hf.co/beamster/Some-Pack:latest")).repo);
    try testing.expectEqualStrings("Beamster/Some-Pack", (try checkPullable("Beamster/Some-Pack")).repo);
    try expectError(error.UnknownModel, checkPullable("mimo-v2.6-flash"));
    try expectError(error.NotBeamster, checkPullable("someone/else"));
    try expectError(error.NotBeamster, checkPullable("https://huggingface.co/Qwen/Qwen3.8-Flash-Next"));
    try expectError(error.NotBeamster, checkPullable("beamster-fake/pack"));
    try expectError(error.NotBeamster, checkPullable("beamster/a/b"));
    try expectError(error.UnknownModel, checkPullable("unlisted-pack"));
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
            try expectError(error.NotBeamster, checkPullable(bad));
        }
    }
}

test "pull and list reject stray arguments and validate --connections" {
    const bare = try parsePullArgs(&.{"m"});
    try testing.expectEqualStrings("m", bare.model);
    try testing.expectEqual(@as(?u8, null), bare.connections);

    const after = try parsePullArgs(&.{ "m", "--connections", "4" });
    try testing.expectEqualStrings("m", after.model);
    try testing.expectEqual(@as(?u8, 4), after.connections);

    const before = try parsePullArgs(&.{ "--connections", "16", "m" });
    try testing.expectEqualStrings("m", before.model);
    try testing.expectEqual(@as(?u8, 16), before.connections);

    const single = try parsePullArgs(&.{ "m", "--connections", "1" });
    try testing.expectEqual(@as(?u8, 1), single.connections);

    try expectError(error.MissingModel, parsePullArgs(&.{}));
    try expectError(error.MissingModel, parsePullArgs(&.{ "--connections", "2" }));
    try expectError(error.MissingConnectionsValue, parsePullArgs(&.{ "m", "--connections" }));
    try expectError(error.MissingConnectionsValue, parsePullArgs(&.{ "--connections", "--other", "m" }));
    try expectError(error.InvalidConnections, parsePullArgs(&.{ "m", "--connections", "0" }));
    try expectError(error.InvalidConnections, parsePullArgs(&.{ "m", "--connections", "17" }));
    try expectError(error.InvalidConnections, parsePullArgs(&.{ "m", "--connections", "-1" }));
    try expectError(error.InvalidConnections, parsePullArgs(&.{ "m", "--connections", "abc" }));
    try expectError(error.UnexpectedArgument, parsePullArgs(&.{ "m", "--connections=4" }));
    try expectError(error.UnexpectedArgument, parsePullArgs(&.{ "m", "--anything" }));
    try expectError(error.UnexpectedArgument, parsePullArgs(&.{ "m", "extra" }));
    // A flag where the model goes is refused as an argument, never looked up as a model name.
    try expectError(error.UnexpectedArgument, parsePullArgs(&.{"--hf-cache"}));
    try testing.expectEqualStrings("extra", cli.pullOffendingArg(&.{ "m", "--connections", "4", "extra" }));
    try testing.expectEqualStrings("0", cli.pullBadConnectionsValue(&.{ "m", "--connections", "0" }));
    try testing.expectEqual(ListOptions{ .hf_cache = false, .include_fixtures = false }, try parseListArgs(&.{}));
    try testing.expectEqual(ListOptions{ .hf_cache = true, .include_fixtures = false }, try parseListArgs(&.{"--hf-cache"}));
    try testing.expectEqual(ListOptions{ .hf_cache = false, .include_fixtures = true }, try parseListArgs(&.{"--include-fixtures"}));
    try testing.expectEqual(ListOptions{ .hf_cache = true, .include_fixtures = true }, try parseListArgs(&.{ "--hf-cache", "--include-fixtures" }));
    try expectError(error.UnexpectedArgument, parseListArgs(&.{"--anything"}));
}

test "cli: NemoChonk catalog defaults, recommendations and pull tiers" {
    if (comptime !@hasField(@import("arch/registry.zig").Tag, "mistral5")) return error.SkipZigTest;
    var buf: [256]u8 = undefined;
    try testing.expectEqualStrings("beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi", resolveShortName("nemochonk-nano").?.repo);
    try testing.expectEqualStrings("beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi", resolveShortName("nemochonk-nano:lossless").?.repo);
    try testing.expectEqualStrings("beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw", resolveShortName("nemochonk-nano:2bpw").?.repo);
    try testing.expectEqualStrings("beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2.75bpw", resolveShortName("nemochonk-nano:2.75bpw").?.repo);
    try testing.expect(recommendedAlias("nemochonk-nano", 31) == null);
    try testing.expectEqualStrings("2bpw", recommendedAlias("nemochonk-nano", 32).?.tag);
    try testing.expectEqualStrings("2bpw", recommendedAlias("nemochonk-nano", 47).?.tag);
    try testing.expectEqualStrings("2.75bpw", recommendedAlias("nemochonk-nano", 48).?.tag);
    try testing.expectEqualStrings("2.75bpw", recommendedAlias("nemochonk-nano", 63).?.tag);
    try testing.expectEqualStrings("lossless", recommendedAlias("nemochonk-nano", 64).?.tag);
    try testing.expect(tierWarning(&buf, "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw", 31) != null);
    try testing.expect(tierWarning(&buf, "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2bpw", 32) == null);
    try testing.expect(tierWarning(&buf, "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2.75bpw", 47) != null);
    try testing.expect(tierWarning(&buf, "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2.75bpw", 48) == null);
    try testing.expect(tierWarning(&buf, "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi", 63) != null);
    try testing.expect(tierWarning(&buf, "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi", 64) == null);
    try testing.expectEqualStrings("beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi", resolveShortName("nemochonk-flash").?.repo);
    try testing.expectEqualStrings("beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi", resolveShortName("nemochonk-flash:lossless").?.repo);
    try testing.expectEqualStrings("beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw", resolveShortName("nemochonk-flash:2.4bpw").?.repo);
    try testing.expect(recommendedAlias("nemochonk-flash", 127) == null);
    try testing.expectEqualStrings("2.4bpw", recommendedAlias("nemochonk-flash", 128).?.tag);
    try testing.expectEqualStrings("2.4bpw", recommendedAlias("nemochonk-flash", 192).?.tag);
    try testing.expectEqualStrings("lossless", recommendedAlias("nemochonk-flash", 256).?.tag);
    try testing.expect(tierWarning(&buf, "beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw", 127) != null);
    try testing.expect(tierWarning(&buf, "beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi-STQ-2.4bpw", 128) == null);
    try testing.expect(tierWarning(&buf, "beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi", 127) != null);
    try testing.expect(tierWarning(&buf, "beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi", 128) == null);
}

test "memory tiers: installed RAM rounds down to whole GB and picks fits or may stream" {
    try test_note.needArchs(&.{ "qwen4", "dsv41" });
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
    const q4_225 = aliasForRepo(resolveShortName("qwen4-35b-a3b:2.25bpw").?.repo).?;
    const q4_3 = aliasForRepo(resolveShortName("qwen4-35b-a3b:3bpw").?.repo).?;
    const q4_4 = aliasForRepo(resolveShortName("qwen4-35b-a3b:4bpw").?.repo).?;
    try testing.expectEqual(Verdict.may_stream, verdictFor(q4_225, 16));
    try testing.expectEqual(Verdict.may_stream, verdictFor(q4_225, 23));
    try testing.expectEqual(Verdict.fits, verdictFor(q4_225, 24));
    try testing.expectEqual(Verdict.may_stream, verdictFor(q4_3, 16));
    try testing.expectEqual(Verdict.may_stream, verdictFor(q4_3, 23));
    try testing.expectEqual(Verdict.fits, verdictFor(q4_3, 24));
    try testing.expectEqual(Verdict.may_stream, verdictFor(q4_4, 24));
    try testing.expectEqual(Verdict.may_stream, verdictFor(q4_4, 31));
    try testing.expectEqual(Verdict.fits, verdictFor(q4_4, 32));
    const dsv41 = aliasForRepo(resolveShortName("deepseek-v4.1-flash").?.repo).?;
    try testing.expectEqual(Verdict.may_stream, verdictFor(dsv41, 48));
    try testing.expectEqual(Verdict.may_stream, verdictFor(dsv41, 63));
    try testing.expectEqual(Verdict.fits, verdictFor(dsv41, 64));
}

test "list recommends one pack per family from the tier table" {
    try test_note.needArchs(&.{ "qwen4", "dsv41" });
    const q = "qwen3.8-flash-next";
    try testing.expect(recommendedAlias(q, 16) == null);
    try testing.expect(recommendedAlias(q, 24) == null);
    try testing.expect(recommendedAlias(q, 31) == null);
    try testing.expectEqualStrings("2bpw", recommendedAlias(q, 32).?.tag);
    try testing.expectEqualStrings("2bpw", recommendedAlias(q, 48).?.tag);
    try testing.expectEqualStrings("2.75bpw", recommendedAlias(q, 64).?.tag);
    try testing.expectEqualStrings("2.75bpw", recommendedAlias(q, 95).?.tag);
    try testing.expectEqualStrings("4bpw", recommendedAlias(q, 96).?.tag);
    try testing.expectEqualStrings("4bpw", recommendedAlias(q, 128).?.tag);
    const q4 = "qwen4-35b-a3b";
    try testing.expect(recommendedAlias(q4, 15) == null);
    try testing.expectEqualStrings("2.25bpw", recommendedAlias(q4, 16).?.tag);
    try testing.expectEqualStrings("2.25bpw", recommendedAlias(q4, 23).?.tag);
    try testing.expectEqualStrings("3bpw", recommendedAlias(q4, 24).?.tag);
    try testing.expectEqualStrings("3bpw", recommendedAlias(q4, 31).?.tag);
    try testing.expectEqualStrings("4bpw", recommendedAlias(q4, 32).?.tag);
    try testing.expectEqualStrings("4bpw", recommendedAlias(q4, 64).?.tag);
    try testing.expectEqualStrings("4bpw", recommendedAlias(q4, 128).?.tag);
    try testing.expect(recommendedAlias("mimo-v2.6-flash", 96) == null);
    try testing.expect(recommendedAlias("mimo-v2.6-flash", 128) == null);
    try testing.expect(recommendedAlias("glm-5.3-flash", 96) == null);
    try testing.expect(recommendedAlias("glm-5.3-flash", 128) == null);
    try testing.expect(recommendedAlias("deepseek-v4.1-flash", 63) == null);
    try testing.expectEqualStrings("1.75bpw", recommendedAlias("deepseek-v4.1-flash", 64).?.tag);
    try testing.expectEqualStrings("1.75bpw", recommendedAlias("deepseek-v4.1-flash", 255).?.tag);
    try testing.expectEqualStrings("2.7bpw", recommendedAlias("deepseek-v4.1-flash", 256).?.tag);
    try testing.expectEqualStrings("beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw", resolveShortName("deepseek-v4.1-flash").?.repo);
    try testing.expectEqualStrings("beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw", resolveShortName("deepseek-v4.1-flash:2.7bpw").?.repo);
}

test "pull warns only below the documented tier, naming --memory-budget-gb" {
    try test_note.needArchs(&.{ "qwen4", "dsv41" });
    var buf: [256]u8 = undefined;
    try testing.expect(tierWarning(&buf, "beamster/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw", 64) == null);
    try testing.expect(tierWarning(&buf, "beamster/unlisted-pack", 8) == null);
    const warn = tierWarning(&buf, "beamster/Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw", 48).?;
    try testing.expect(std.mem.indexOf(u8, warn, "documented 64 GB") != null);
    try testing.expect(std.mem.indexOf(u8, warn, "--memory-budget-gb") != null);
    try testing.expect(tierWarning(&buf, "beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw", 64) == null);
    const dsv41_warn = tierWarning(&buf, "beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-1.75bpw", 48).?;
    try testing.expect(std.mem.indexOf(u8, dsv41_warn, "documented 64 GB") != null);
    try testing.expect(tierWarning(&buf, "beamster/Qwen4-35B-A3B-Sushi-STQ-2.25bpw", 24) == null);
    const q4_225_warn = tierWarning(&buf, "beamster/Qwen4-35B-A3B-Sushi-STQ-2.25bpw", 16).?;
    try testing.expect(std.mem.indexOf(u8, q4_225_warn, "documented 24 GB") != null);
    try testing.expect(tierWarning(&buf, "beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw", 24) == null);
    const q4_3_warn = tierWarning(&buf, "beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw", 16).?;
    try testing.expect(std.mem.indexOf(u8, q4_3_warn, "documented 24 GB") != null);
    try testing.expect(tierWarning(&buf, "beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw", 32) == null);
    const q4_4_warn = tierWarning(&buf, "beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw", 24).?;
    try testing.expect(std.mem.indexOf(u8, q4_4_warn, "documented 32 GB") != null);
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
    const list = aliases();
    var down = FakeFetch{ .reachable = false };
    var outcomes: [max_aliases]FetchOutcome = undefined;
    try testing.expect(!fetchCatalogSizes(&down, &FakeFetch.fetch, outcomes[0..list.len]));
    var up = FakeFetch{ .reachable = true };
    try testing.expect(fetchCatalogSizes(&up, &FakeFetch.fetch, outcomes[0..list.len]));
    for (outcomes[0..list.len]) |outcome| try testing.expect(outcome == .size);
}

test "list: a pack the API does not return is listed as not yet published, without a size" {
    try test_note.needArchs(&.{"dsv41"});
    const list = aliases();
    var api = FakeFetch{ .reachable = true, .missing = "beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw" };
    var outcomes: [max_aliases]FetchOutcome = undefined;
    try testing.expect(fetchCatalogSizes(&api, &FakeFetch.fetch, outcomes[0..list.len]));
    var rows: [max_aliases]CatalogRow = undefined;
    for (list, 0..) |a, i| rows[i] = catalogRow(a, outcomes[i], false);
    var buf: [2048]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try writeCatalog(&w, 96, rows[0..list.len]);
    var found: usize = 0;
    var lines = std.mem.splitScalar(u8, w.buffered(), '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "deepseek-v4.1-flash:2.7bpw")) continue;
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

test "list on a 64 GB Mac: sizes, downloaded, verdicts, and one pack recommended per model, Qwen 2.75bpw and DeepSeek 1.75bpw" {
    try test_note.needArchs(&.{ "qwen4", "dsv41" });
    const list = aliases();
    var rows: [max_aliases]CatalogRow = undefined;
    for (list, 0..) |a, i| rows[i] = .{ .alias = a, .size = (@as(u64, i) + 1) << 30, .downloaded = i == 1 };
    var buf: [4096]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try writeCatalog(&w, installedGb(68_719_476_736), rows[0..list.len]);
    const out = w.buffered();
    try testing.expect(std.mem.indexOf(u8, out, "This Mac: 64 GB") != null);
    var lines = std.mem.splitScalar(u8, out, '\n');
    var recommended: usize = 0;
    var qwen = false;
    var qwen4_35b = false;
    var dsv41 = false;
    var nano = false;
    var hy4 = false;
    while (lines.next()) |line| {
        if (std.mem.indexOf(u8, line, "<- recommended") == null) continue;
        recommended += 1;
        try testing.expect(std.mem.indexOf(u8, line, "fits") != null);
        if (std.mem.startsWith(u8, line, "qwen3.8-flash-next:2.75bpw")) {
            qwen = true;
            // The second row is the downloaded one.
            try testing.expect(std.mem.indexOf(u8, line, "yes") != null);
        } else if (std.mem.startsWith(u8, line, "qwen4-35b-a3b:4bpw")) {
            qwen4_35b = true;
        } else if (std.mem.startsWith(u8, line, "deepseek-v4.1-flash:1.75bpw")) {
            dsv41 = true;
        } else if (std.mem.startsWith(u8, line, "nemochonk-nano:lossless")) {
            nano = true;
        } else if (std.mem.startsWith(u8, line, "hy4.1-flash:2.25bpw")) {
            hy4 = true;
        }
    }
    try testing.expect(qwen and qwen4_35b and dsv41);
    const has_nano = @hasField(@import("arch/registry.zig").Tag, "mistral5");
    const has_hy4 = @hasField(@import("arch/registry.zig").Tag, "hy4flash");
    try testing.expectEqual(has_nano, nano);
    try testing.expectEqual(has_hy4, hy4);
    try testing.expectEqual(@as(usize, 3) + @intFromBool(has_nano) + @intFromBool(has_hy4), recommended);
    try testing.expect(std.mem.indexOf(u8, out, "may stream (--memory-budget-gb)") != null);
}

test "list on 16 GB, 24 GB and 32 GB Macs: recommends one pack per family independently from the tier table" {
    try test_note.needArchs(&.{"qwen4"});
    const list = aliases();
    var rows_buf: [max_aliases]CatalogRow = undefined;
    for (list, 0..) |a, i| rows_buf[i] = .{ .alias = a, .size = (@as(u64, i) + 1) << 30, .downloaded = false };
    const rows = rows_buf[0..list.len];
    var buf: [4096]u8 = undefined;
    {
        var w = std.Io.Writer.fixed(&buf);
        try writeCatalog(&w, 16, rows);
        var lines = std.mem.splitScalar(u8, w.buffered(), '\n');
        var recommended: usize = 0;
        var qwen4_225bpw = false;
        while (lines.next()) |line| {
            if (std.mem.indexOf(u8, line, "<- recommended") == null) continue;
            recommended += 1;
            try testing.expect(std.mem.indexOf(u8, line, "may stream (--memory-budget-gb)") != null);
            if (std.mem.startsWith(u8, line, "qwen4-35b-a3b:2.25bpw")) qwen4_225bpw = true;
        }
        try testing.expect(qwen4_225bpw);
        try testing.expectEqual(@as(usize, 1), recommended);
    }
    {
        var w = std.Io.Writer.fixed(&buf);
        try writeCatalog(&w, 24, rows);
        var lines = std.mem.splitScalar(u8, w.buffered(), '\n');
        var recommended: usize = 0;
        var qwen4_3bpw = false;
        while (lines.next()) |line| {
            if (std.mem.indexOf(u8, line, "<- recommended") == null) continue;
            recommended += 1;
            try testing.expect(std.mem.indexOf(u8, line, "fits") != null);
            if (std.mem.startsWith(u8, line, "qwen4-35b-a3b:3bpw")) qwen4_3bpw = true;
        }
        try testing.expect(qwen4_3bpw);
        try testing.expectEqual(@as(usize, 1), recommended);
    }
    {
        var w = std.Io.Writer.fixed(&buf);
        try writeCatalog(&w, 32, rows);
        var lines = std.mem.splitScalar(u8, w.buffered(), '\n');
        var recommended: usize = 0;
        var qwen38_2bpw = false;
        var qwen4_4bpw = false;
        var nano_2bpw = false;
        while (lines.next()) |line| {
            if (std.mem.indexOf(u8, line, "<- recommended") == null) continue;
            recommended += 1;
            if (std.mem.startsWith(u8, line, "qwen3.8-flash-next:2bpw")) {
                qwen38_2bpw = true;
                try testing.expect(std.mem.indexOf(u8, line, "may stream") != null);
            } else if (std.mem.startsWith(u8, line, "qwen4-35b-a3b:4bpw")) {
                qwen4_4bpw = true;
                try testing.expect(std.mem.indexOf(u8, line, "fits") != null);
            } else if (std.mem.startsWith(u8, line, "nemochonk-nano:2bpw")) {
                nano_2bpw = true;
                try testing.expect(std.mem.indexOf(u8, line, "fits") != null);
            }
        }
        const has_nano = @hasField(@import("arch/registry.zig").Tag, "mistral5");
        try testing.expect(qwen38_2bpw and qwen4_4bpw);
        try testing.expectEqual(has_nano, nano_2bpw);
        try testing.expectEqual(@as(usize, if (has_nano) 3 else 2), recommended);
    }
}

test "list: a pack size is the sum of its Hugging Face blob sizes" {
    try testing.expectEqual(@as(u64, 600), try parseRepoSize(testing.allocator,
        \\{"siblings":[{"rfilename":"config.json","size":100},{"rfilename":"model.safetensors","size":500},{"rfilename":"x"}]}
    ));
    try expectError(error.InvalidModelInfo, parseRepoSize(testing.allocator, "[]"));
    try expectError(error.InvalidModelInfo, parseRepoSize(testing.allocator, "not json"));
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
    try expectError(error.InvalidModelInfo, parseRepoFiles(testing.allocator, "[]"));
}

test "cli: every short name is a published Sushi pack" {
    const dp = @import("download_progress.zig");
    for (aliases()) |a| {
        try testing.expect(isBeamsterRepo(a.repo));
        try testing.expect(!dp.isRetiredCatalogPack(a.repo));
        try testing.expect(!dp.isTestFixtureRepo(a.repo));
        try testing.expect(std.mem.startsWith(u8, a.repo, "beamster/Qwen3.8-Flash-Next-Sushi-STQ-") or
            std.mem.startsWith(u8, a.repo, "beamster/Qwen4-35B-A3B-Sushi-STQ-") or
            std.mem.startsWith(u8, a.repo, "beamster/GLM-5.3-Flash-Sushi-") or
            std.mem.startsWith(u8, a.repo, "beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-") or
            std.mem.startsWith(u8, a.repo, "beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi") or
            std.mem.startsWith(u8, a.repo, "beamster/NemoChonk-Flash-422B-A24B-Preview-Sushi") or
            std.mem.startsWith(u8, a.repo, "beamster/Hy4.1-Flash-Sushi-STQ"));
    }
}

test "cli: modelDestPath layout" {
    const allocator = testing.allocator;
    const p = try modelDestPath(allocator, "/Users/x", "org/repo");
    defer allocator.free(p);
    try testing.expectEqualStrings("/Users/x/.sushi/models/org/repo", p);
}

test "cli: shouldDownload chat-default selection" {
    try testing.expect(shouldDownload("config.json"));
    try testing.expect(shouldDownload("model.safetensors"));
    try testing.expect(shouldDownload("model-00001-of-00002.safetensors"));
    try testing.expect(shouldDownload("tokenizer.json"));
    try testing.expect(shouldDownload("chat_template.jinja"));
    try testing.expect(shouldDownload("tokenizer-compat/tokenizer.json"));
    try testing.expect(shouldDownload("tokenizer-compat/chat_template.jinja"));
    try testing.expect(!shouldDownload("tokenizer-compat/other.bin"));
    try testing.expect(shouldDownload("mtp/weights.safetensors"));
    try testing.expect(!shouldDownload("extra/model.safetensors"));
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
        try expectError(error.Usage, parseThinkFlag(word));
    try testing.expectEqual(ThinkFlag{ .think = .{ .effort = .xhigh }, .consumed = true }, try parseThinkFlag("xhigh"));
    try testing.expectEqual(ThinkFlag{ .think = .{ .effort = .off }, .consumed = true }, try parseThinkFlag("off"));
    try testing.expectEqual(ThinkFlag{ .think = .{ .effort = .off }, .consumed = true }, try parseThinkFlag("none"));
}

test "cli: /think shows, sets an accepted word, and refuses the rest" {
    const qwen = effort_mod.effortArms("qwen4_exp") orelse return;
    const qwen_listed = [_]effort_mod.Effort{ .off, .low, .medium, .xhigh };
    try testing.expectEqual(@as(?ThinkCommand, null), parseThinkCommand("/thinking about it", qwen));
    var notice: [160]u8 = undefined;
    var nw: std.Io.Writer = .fixed(&notice);
    try testing.expect(try writeEffortReroute(&nw, "Qwen3.8-Flash-Next", .high, qwen));
    try testing.expectEqualStrings("[effort] Qwen3.8-Flash-Next has no `high` effort; served at `xhigh`\n", nw.buffered());
    nw = .fixed(&notice);
    try testing.expect(!try writeEffortReroute(&nw, "Qwen3.8-Flash-Next", .low, qwen));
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
    try testing.expectEqual(@as(?[]const u8, null), cli.replToolsJson(.{}, false));
    try testing.expect(std.mem.indexOf(u8, cli.replToolsJson(.{ .tools = true }, false).?, "write_file") == null);
    try testing.expect(std.mem.indexOf(u8, cli.replToolsJson(.{ .tools = true, .edit = true }, false).?, "edit_file") != null);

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
    const plain = try buildReplChatBody(allocator, history[2..], .model_default, cli.replToolsJson(.{}, true));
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
    try testing.expectEqual(ArgReject.equals_form, classifyUnparsedArg("--model=/tmp/m", false, true));
    try testing.expectEqual(ArgReject.equals_form, classifyUnparsedArg("--port=1234", false, false));
    // Even in last position the '=' hint is the useful one.
    try testing.expectEqual(ArgReject.equals_form, classifyUnparsedArg("--model=/tmp/m", true, false));

    // A known value flag in the LAST position fell out because its value is
    // missing — the loop's `flag_value.follows` guard is the only way to reach here.
    try testing.expectEqual(ArgReject.missing_value, classifyUnparsedArg("--model", true, true));
    // An unknown flag in the last position is unknown, not "missing its value".
    try testing.expectEqual(ArgReject.unknown, classifyUnparsedArg("--bogus", true, false));

    // Anything else is simply not a flag we know.
    try testing.expectEqual(ArgReject.unknown, classifyUnparsedArg("--frobnicate", false, false));
    try testing.expectEqual(ArgReject.unknown, classifyUnparsedArg("stray", false, false));
    // An '=' outside a flag is not the equals form.
    try testing.expectEqual(ArgReject.unknown, classifyUnparsedArg("a=b", false, false));
    try testing.expectEqual(ArgReject.unknown, classifyUnparsedArg("a=b", true, false));

    // Every reason carries actionable advice, and the equals-form one names
    // the shape that actually works.
    for ([_]ArgReject{ .equals_form, .missing_value, .unknown }) |r| {
        try testing.expect(r.hint().len > 0);
    }
    try testing.expect(std.mem.indexOf(u8, ArgReject.equals_form.hint(), "separate argument") != null);
}

test "cli: list skips tiny-models and test-fixtures by default and shows them with --include-fixtures" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(base);
    const root = try std.fmt.allocPrint(testing.allocator, "{s}/models", .{base});
    defer testing.allocator.free(root);

    for ([_][]const u8{
        "models/tiny-models/qwen4-tiny",
        "models/test-fixtures/legacy-tiny",
        "models/org/tiny-models",
        "models/org/test-fixtures",
        "models/org/real-pack",
        "models/flat-pack",
        "external/ext-tiny-target/linked-tiny",
        "external/ext-fixture-target",
    }) |rel| {
        try model_discovery.writePackStub(io, tmp.dir, rel);
        var sb: [256]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&sb, "{s}/model.safetensors", .{rel}), .data = "0123" });
    }
    // Also pin symlinked fixture directories at depth 1 and depth 2 (separate root so both real and symlinked dirs are tested).
    const sym_root = try std.fmt.allocPrint(testing.allocator, "{s}/sym-models", .{base});
    defer testing.allocator.free(sym_root);
    try tmp.dir.createDirPath(io, "sym-models/org");
    try model_discovery.writePackStub(io, tmp.dir, "sym-models/org/real-pack");
    try tmp.dir.writeFile(io, .{ .sub_path = "sym-models/org/real-pack/model.safetensors", .data = "0123" });
    try tmp.dir.symLink(io, "../external/ext-tiny-target", "sym-models/tiny-models", .{ .is_directory = true });
    try tmp.dir.symLink(io, "../../external/ext-fixture-target", "sym-models/org/test-fixtures", .{ .is_directory = true });

    // Default (`include_fixtures = false`): skips depth-1 and depth-2 fixture directories (real and symlinked).
    {
        var seen_arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer seen_arena.deinit();
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        var out = std.Io.Writer.Allocating.init(testing.allocator);
        defer out.deinit();
        var count: usize = 0;
        try testing.expect(try listLocalRoot(io, testing.allocator, seen_arena.allocator(), &out.writer, root, .{}, false, false, &seen, &count));
        const text = out.written();
        try testing.expectEqual(@as(usize, 2), count);
        try testing.expect(std.mem.indexOf(u8, text, "org/real-pack") != null);
        try testing.expect(std.mem.indexOf(u8, text, "flat-pack") != null);
        try testing.expect(std.mem.indexOf(u8, text, "tiny-models") == null);
        try testing.expect(std.mem.indexOf(u8, text, "test-fixtures") == null);
    }
    {
        var seen_arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer seen_arena.deinit();
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        var out = std.Io.Writer.Allocating.init(testing.allocator);
        defer out.deinit();
        var count: usize = 0;
        try testing.expect(try listLocalRoot(io, testing.allocator, seen_arena.allocator(), &out.writer, sym_root, .{}, false, false, &seen, &count));
        const text = out.written();
        try testing.expectEqual(@as(usize, 1), count);
        try testing.expect(std.mem.indexOf(u8, text, "org/real-pack") != null);
        try testing.expect(std.mem.indexOf(u8, text, "tiny-models") == null);
        try testing.expect(std.mem.indexOf(u8, text, "test-fixtures") == null);
    }

    // Opt-in (`--include-fixtures`): includes fixture directories at both depth 1 and depth 2 (real and symlinked).
    {
        var seen_arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer seen_arena.deinit();
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        var out = std.Io.Writer.Allocating.init(testing.allocator);
        defer out.deinit();
        var count: usize = 0;
        try testing.expect(try listLocalRoot(io, testing.allocator, seen_arena.allocator(), &out.writer, root, .{ .include_fixtures = true }, false, false, &seen, &count));
        const text = out.written();
        try testing.expectEqual(@as(usize, 6), count);
        try testing.expect(std.mem.indexOf(u8, text, "tiny-models/qwen4-tiny") != null);
        try testing.expect(std.mem.indexOf(u8, text, "test-fixtures/legacy-tiny") != null);
        try testing.expect(std.mem.indexOf(u8, text, "org/tiny-models") != null);
        try testing.expect(std.mem.indexOf(u8, text, "org/test-fixtures") != null);
        try testing.expect(std.mem.indexOf(u8, text, "org/real-pack") != null);
        try testing.expect(std.mem.indexOf(u8, text, "flat-pack") != null);
    }
    {
        var seen_arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer seen_arena.deinit();
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        var out = std.Io.Writer.Allocating.init(testing.allocator);
        defer out.deinit();
        var count: usize = 0;
        try testing.expect(try listLocalRoot(io, testing.allocator, seen_arena.allocator(), &out.writer, sym_root, .{ .include_fixtures = true }, false, false, &seen, &count));
        const text = out.written();
        try testing.expectEqual(@as(usize, 3), count);
        try testing.expect(std.mem.indexOf(u8, text, "tiny-models/linked-tiny") != null);
        try testing.expect(std.mem.indexOf(u8, text, "org/test-fixtures") != null);
        try testing.expect(std.mem.indexOf(u8, text, "org/real-pack") != null);
    }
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
    try expectError(error.PromptStreamIncomplete, readPromptStream(testing.allocator, &r, &w.writer));
}

test "cli: one-shot generation error is a failure even with a done marker" {
    var r: std.Io.Reader = .fixed("data: {\"error\":{\"message\":\"decode failed\"}}\n\ndata: [DONE]\n\n");
    var w: std.Io.Writer.Allocating = .init(testing.allocator);
    defer w.deinit();
    try expectError(error.PromptGenerationFailed, readPromptStream(testing.allocator, &r, &w.writer));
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

test "thinking policy CLI: Qwen accepts only its own words and reroutes high/max to xhigh" {
    const qwen = effort_mod.effortArms("qwen4_exp") orelse return;
    try testing.expectEqual(ThinkFlag{ .think = .{ .effort = .on }, .consumed = true }, try parseThinkFlag("on"));
    try testing.expectEqual(ThinkFlag{ .think = .{ .effort = .minimal }, .consumed = true }, try parseThinkFlag("minimal"));
    try testing.expectEqual(@as(?ThinkCommand, .{ .set = .{ .effort = .xhigh } }), parseThinkCommand("/think high", qwen));
    try testing.expectEqual(@as(?ThinkCommand, .{ .set = .{ .effort = .xhigh } }), parseThinkCommand("/think max", qwen));
    try testing.expect(parseThinkCommand("/think minimal", qwen).? == .refuse);
    try testing.expectEqual(@as(?effort_mod.Effort, null), acceptedEffort(.on, qwen));
}

test "list: a downloaded pack with a newer published revision gets an update line under its row" {
    const list = aliases();
    var rows: [max_aliases]CatalogRow = undefined;
    for (list, 0..) |a, i| rows[i] = .{ .alias = a, .size = 1 << 30, .downloaded = true };
    rows[list.len - 1].update = .{ .local = "1.0", .latest = "2.0", .command = "sushi pull example-pack" };
    var buf: [4096]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try writeCatalog(&w, 96, rows[0..list.len]);
    const out = w.buffered();
    var name_buf: [64]u8 = undefined;
    const last = list[list.len - 1];
    const last_prefix = try std.fmt.bufPrint(&name_buf, "{s}:{s} ", .{ last.name, last.tag });
    var lines = std.mem.splitScalar(u8, out, '\n');
    var saw_row = false;
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, last_prefix)) continue;
        saw_row = true;
        try testing.expectEqualStrings("  update available: 2.0 (you have 1.0) — sushi pull example-pack", lines.next().?);
        break;
    }
    try testing.expect(saw_row);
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

    var auth = try hooks.hfAuthInit(a, io, .{ .token_path = token_path, .home = root }, root);
    var argv = std.ArrayList([]const u8).empty;
    defer argv.deinit(a);
    try hooks.hfAuthAppendArgs(auth, &argv, a);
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
    hooks.hfAuthDeinit(&auth, a, io);
    try expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, header_path, .{}));

    var anon = try hooks.hfAuthInit(a, io, .{ .home = root }, root);
    defer hooks.hfAuthDeinit(&anon, a, io);
    var none = std.ArrayList([]const u8).empty;
    defer none.deinit(a);
    try hooks.hfAuthAppendArgs(anon, &none, a);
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
            .child_add => self.curl_started.store(true, .release),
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
            _ = pullRepo(alloc, ioo, .{ .repo = "beamster/Stalled" }, dest_dir, reporter, false, 2) catch {};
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
    const a = aliases()[0];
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
    const repo = aliases()[0].repo;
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
    const repo = aliases()[0].repo;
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
    try expectError(error.FileNotFound, sealVerified(io, tmp.dir, silentReporter(), &missing));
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

    const old_key = @import("server_state.zig").shared().g_api_key;
    defer @import("server_state.zig").shared().g_api_key = old_key;
    @import("server_state.zig").shared().g_api_key = "strict-test-key";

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
    @import("server_state.zig").shared().g_api_key = null;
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
    try expectError(error.SseLineTooLong, readReplStreamWithLimit(a, &over_reader, &over_out.writer, 16));
}

test "M-62: pullRepo follows Link: rel=\"next\" tree pagination until exhausted and keeps page-2 files across updates" {
    const a = testing.allocator;
    const io = testing.io;
    const srv = try bindLoopbackForReplTest();
    defer _ = std.c.close(srv.fd);

    const endpoint = try std.fmt.allocPrintSentinel(a, "http://127.0.0.1:{d}", .{srv.port}, 0);
    defer a.free(endpoint);
    const prev_ep_z: ?[:0]u8 = if (std.c.getenv("SUSHI_HF_ENDPOINT")) |e| try a.dupeSentinel(u8, std.mem.span(e), 0) else null;
    defer {
        if (prev_ep_z) |z| {
            _ = setenv("SUSHI_HF_ENDPOINT", z.ptr, 1);
            a.free(z);
        } else _ = unsetenv("SUSHI_HF_ENDPOINT");
    }
    _ = setenv("SUSHI_HF_ENDPOINT", endpoint.ptr, 1);

    const PagedStub = struct {
        fd: c_int,
        port: u16,
        stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        page2_hits: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

        fn run(self: *@This()) void {
            var p1_buf: [512]u8 = undefined;
            const p1_body = "[{\"type\":\"file\",\"path\":\"config.json\",\"size\":2}]";
            const p1_resp = std.fmt.bufPrint(
                &p1_buf,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nLink: <http://127.0.0.1:{d}/api/models/beamster/Paged/tree/main?recursive=true&cursor=p2>; rel=\"next\"\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ self.port, p1_body.len, p1_body },
            ) catch return;
            const p2_body = "[{\"type\":\"file\",\"path\":\"model.safetensors\",\"size\":5}]";
            var p2_buf: [512]u8 = undefined;
            const p2_resp = std.fmt.bufPrint(
                &p2_buf,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ p2_body.len, p2_body },
            ) catch return;
            const cfg_resp = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
            const w_resp = "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\n12345";
            const meta_resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 20\r\nConnection: close\r\n\r\n{\"sha\":\"commit0001\"}";
            const not_found = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";

            while (!self.stop.load(.acquire)) {
                const c = std.c.accept(self.fd, null, null);
                if (c < 0) break;
                defer _ = std.c.close(c);
                var req_buf: [2048]u8 = undefined;
                const n = std.c.read(c, &req_buf, req_buf.len);
                if (n <= 0) continue;
                const req = req_buf[0..@intCast(n)];
                const resp: []const u8 = if (std.mem.indexOf(u8, req, "cursor=p2") != null) blk: {
                    _ = self.page2_hits.fetchAdd(1, .monotonic);
                    break :blk p2_resp;
                } else if (std.mem.indexOf(u8, req, "/tree/main") != null)
                    p1_resp
                else if (std.mem.indexOf(u8, req, "/resolve/main/config.json") != null)
                    cfg_resp
                else if (std.mem.indexOf(u8, req, "/resolve/main/model.safetensors") != null)
                    w_resp
                else if (std.mem.indexOf(u8, req, "/api/models/beamster/Paged ") != null)
                    meta_resp
                else
                    not_found;
                var off: usize = 0;
                while (off < resp.len) {
                    const w = std.c.write(c, resp[off..].ptr, resp.len - off);
                    if (w <= 0) break;
                    off += @intCast(w);
                }
            }
        }
    };

    var stub: PagedStub = .{ .fd = srv.fd, .port = srv.port };
    const th = try std.Thread.spawn(.{}, PagedStub.run, .{&stub});
    defer {
        stub.stop.store(true, .release);
        // Connect once to unblock accept() cleanly.
        var addr: std.posix.sockaddr.in = .{
            .family = std.posix.AF.INET,
            .port = std.mem.nativeToBig(u16, srv.port),
            .addr = std.mem.nativeToBig(u32, 0x7f000001),
            .zero = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
        };
        const wake = std.c.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            _ = std.c.connect(wake, @ptrCast(&addr), @sizeOf(std.posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        th.join();
    }

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const dest = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dest);

    const Noop = struct {
        fn report(_: *anyopaque, _: []const u8) void {}
        fn event(_: *anyopaque, _: cli.PullEvent) bool {
            return true;
        }
    };
    var dummy: u8 = 0;
    const reporter: Reporter = .{ .impl = &dummy, .reportFn = &Noop.report, .eventFn = &Noop.event };

    // First pull downloads files from BOTH page 1 and page 2.
    try pullRepo(a, io, .{ .repo = "beamster/Paged" }, dest, reporter, false, 2);
    try testing.expect(stub.page2_hits.load(.monotonic) >= 1);
    const cfg_got = try tmp.dir.readFileAlloc(io, "config.json", a, .limited(64));
    defer a.free(cfg_got);
    const w_got = try tmp.dir.readFileAlloc(io, "model.safetensors", a, .limited(64));
    defer a.free(w_got);
    try testing.expectEqualStrings("{}", cfg_got);
    try testing.expectEqualStrings("12345", w_got);

    // Second pull against existing manifest MUST still keep page-2's model.safetensors (not prune it).
    try pullRepo(a, io, .{ .repo = "beamster/Paged" }, dest, reporter, false, 2);
    try testing.expect(stub.page2_hits.load(.monotonic) >= 2);
    _ = try tmp.dir.statFile(io, "model.safetensors", .{});
}

test "R3A-04: parseReplLine guards out-of-range predicted_ms before u64 cast" {
    const a = testing.allocator;
    // Large finite predicted_ms whose ns conversion exceeds maxInt(u64) or overflows to +inf must not panic.
    for ([_][]const u8{
        "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}],\"timings\":{\"predicted_ms\":1e20}}",
        "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}],\"timings\":{\"predicted_ms\":1e308}}",
        "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}],\"timings\":{\"predicted_ms\":-5}}",
    }) |line| {
        var delta = cli.parseReplLine(a, line) orelse return error.ExpectedDelta;
        defer delta.deinit(a);
        try testing.expectEqualStrings("hi", delta.content);
        try testing.expectEqual(@as(u64, 0), delta.stats.eval_duration_ns);
    }

    const ok_line = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}],\"timings\":{\"predicted_ms\":12.5}}";
    var ok_delta = cli.parseReplLine(a, ok_line) orelse return error.ExpectedDelta;
    defer ok_delta.deinit(a);
    try testing.expectEqualStrings("ok", ok_delta.content);
    try testing.expectEqual(@as(u64, 12_500_000), ok_delta.stats.eval_duration_ns);
}

test "dual budget CLI: --weight-budget-gb parses, composes with --memory-budget-gb, rejects duplicate ssd and W > M, and decouples launch locks" {
    const cli_flags = @import("cli_flags.zig");
    const streaming_budget = @import("billing/budget.zig");
    const a = testing.allocator;
    const io = testing.io;
    const saved_locks = model_settings.shared().launch_locks;
    defer model_settings.shared().launch_locks = saved_locks;
    const base_ctx: cli_flags.ValidationContext = .{ .in_process = false, .has_run_model_dir = false, .use_default_models_root = false };

    // 1. Valid --weight-budget-gb parses cleanly.
    for ([_]struct { text: []const u8, want: u32 }{
        .{ .text = "0.1", .want = 1 },
        .{ .text = "40", .want = 400 },
        .{ .text = "40.5", .want = 405 },
        .{ .text = "512.0", .want = 5120 },
    }) |c| {
        const parsed = cli_flags.tryParseLaunchArgs(a, io, &.{ "sushi", "--weight-budget-gb", c.text }, 1).ok;
        try testing.expectEqual(c.want, parsed.weight_budget_tenths);
        try testing.expect(parsed.weight_budget_given);
    }

    // 2. Invalid/missing --weight-budget-gb refused.
    for ([_][]const u8{ "0", "512.1", "40.25", "abc", "-1", "40." }) |bad| {
        const r = cli_flags.tryParseLaunchArgs(a, io, &.{ "sushi", "--weight-budget-gb", bad }, 1);
        try testing.expect(r == .refused);
        try testing.expectEqual(cli_flags.ParseDiagnostic.Kind.bad_value, r.refused.kind);
        try testing.expect(std.mem.indexOf(u8, r.refused.message(), "--weight-budget-gb") != null);
    }
    try testing.expect(cli_flags.tryParseLaunchArgs(a, io, &.{ "sushi", "--weight-budget-gb" }, 1) == .refused);

    // 3. Composable M + W succeeds when W <= M (including equality and legacy --ssd-budget-gb).
    {
        model_settings.shared().launch_locks = .{};
        var p = cli_flags.tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--serve", "--memory-budget-gb", "53", "--weight-budget-gb", "40.5" }, 1).ok;
        try testing.expect(cli_flags.tryValidateAndFinalize(a, io, &p, base_ctx) == .ok);
        try testing.expectEqualStrings("53", model_settings.shared().launch_locks.model("memory_budget_gb").?.text());
        try testing.expectEqualStrings("40.5", model_settings.shared().launch_locks.model("weight_budget_gb").?.text());
        try testing.expectEqualStrings("--weight-budget-gb 40.5", model_settings.shared().launch_locks.model("ssd_budget_gb").?.text());
    }
    {
        model_settings.shared().launch_locks = .{};
        var p = cli_flags.tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--serve", "--memory-budget-gb", "45", "--weight-budget-gb", "45" }, 1).ok;
        try testing.expect(cli_flags.tryValidateAndFinalize(a, io, &p, base_ctx) == .ok);
    }
    {
        model_settings.shared().launch_locks = .{};
        var p = cli_flags.tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--serve", "--memory-budget-gb", "53", "--ssd-budget-gb", "40" }, 1).ok;
        try testing.expect(cli_flags.tryValidateAndFinalize(a, io, &p, base_ctx) == .ok);
        try testing.expectEqualStrings("53", model_settings.shared().launch_locks.model("memory_budget_gb").?.text());
        try testing.expectEqualStrings("40", model_settings.shared().launch_locks.model("ssd_budget_gb").?.text());
        try testing.expectEqualStrings("--ssd-budget-gb 40", model_settings.shared().launch_locks.model("weight_budget_gb").?.text());
    }

    // 4. --weight-budget-gb + --ssd-budget-gb is refused as duplicate.
    {
        var p = cli_flags.tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--serve", "--weight-budget-gb", "40.5", "--ssd-budget-gb", "40" }, 1).ok;
        const v = cli_flags.tryValidateAndFinalize(a, io, &p, base_ctx);
        try testing.expect(v == .refused);
        try testing.expectEqual(cli_flags.ParseDiagnostic.Kind.conflict, v.refused.kind);
        try testing.expectEqualStrings(streaming_budget.budget_flags_conflict_msg, v.refused.message());
    }

    // 5. W > M is refused for both --weight-budget-gb and legacy --ssd-budget-gb.
    {
        var p = cli_flags.tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--serve", "--memory-budget-gb", "40", "--weight-budget-gb", "42.5" }, 1).ok;
        const v = cli_flags.tryValidateAndFinalize(a, io, &p, base_ctx);
        try testing.expect(v == .refused);
        try testing.expectEqual(cli_flags.ParseDiagnostic.Kind.conflict, v.refused.kind);
        try testing.expectEqualStrings("--weight-budget-gb (42.5) cannot exceed --memory-budget-gb (40)", v.refused.message());
    }
    {
        var p = cli_flags.tryParseLaunchArgs(a, io, &.{ "sushi", "--model", "/m", "--serve", "--memory-budget-gb", "40", "--ssd-budget-gb", "42" }, 1).ok;
        const v = cli_flags.tryValidateAndFinalize(a, io, &p, base_ctx);
        try testing.expect(v == .refused);
        try testing.expectEqual(cli_flags.ParseDiagnostic.Kind.conflict, v.refused.kind);
        try testing.expectEqualStrings("--ssd-budget-gb (42) cannot exceed --memory-budget-gb (40)", v.refused.message());
    }

    // 6. Launch locks decouple memory_budget_gb from weight_budget_gb / ssd_budget_gb.
    model_settings.shared().launch_locks = .{};
    cli_flags.pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false, .memory_budget_tenths = 530 });
    try testing.expect(model_settings.shared().launch_locks.model("memory_budget_gb").?.set);
    try testing.expectEqualStrings("53", model_settings.shared().launch_locks.model("memory_budget_gb").?.text());
    try testing.expect(!model_settings.shared().launch_locks.model("weight_budget_gb").?.set);
    try testing.expect(!model_settings.shared().launch_locks.model("ssd_budget_gb").?.set);

    model_settings.shared().launch_locks = .{};
    cli_flags.pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false, .weight_budget_tenths = 405 });
    try testing.expect(!model_settings.shared().launch_locks.model("memory_budget_gb").?.set);
    try testing.expectEqualStrings("40.5", model_settings.shared().launch_locks.model("weight_budget_gb").?.text());
    try testing.expectEqualStrings("--weight-budget-gb 40.5", model_settings.shared().launch_locks.model("ssd_budget_gb").?.text());

    model_settings.shared().launch_locks = .{};
    cli_flags.pinLaunchFlags(.{ .ctx_size = 0, .kv_quant = null, .mtp = null, .vision = null, .models_dir = null, .no_update_check = false, .ssd_budget_bytes = 40 << 30 });
    try testing.expect(!model_settings.shared().launch_locks.model("memory_budget_gb").?.set);
    try testing.expectEqualStrings("40", model_settings.shared().launch_locks.model("ssd_budget_gb").?.text());
    try testing.expectEqualStrings("--ssd-budget-gb 40", model_settings.shared().launch_locks.model("weight_budget_gb").?.text());
}

test "format corpus: one-shot thinking reaches served templates and effort budgets" {
    const request_policy = @import("request_policy.zig");
    const think_tags = @import("text_chat.zig").think_tags;
    const chat_mod = @import("text_chat.zig").chat;
    try test_note.needArchs(&.{"qwen4"});
    const a = std.testing.allocator;
    const families = .{
        .{ "qwen4_exp", @embedFile("fixtures/qwen38_flash_next_chat_template.jinja") },
    };
    inline for (families) |family| {
        var choices = std.ArrayList(cli.Think).empty;
        defer choices.deinit(a);
        try choices.appendSlice(a, &.{ .model_default, .on });
        for (effort_mod.effortArms(family[0]).?) |arm| try choices.append(a, .{ .effort = arm.effort });
        for (choices.items) |think| {
            const body = try cli.buildPromptBody(a, "  literal prompt\n", think, .{});
            defer a.free(body);
            const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
            defer parsed.deinit();
            const root = parsed.value.object;
            const effort = try request_policy.parseReasoningEffort(root, false, effort_mod.effortArms(family[0]));
            const enable = request_policy.resolveEnableThinking(request_policy.ThinkRequest.fromChat(try request_policy.checkedOf(.chat, root)), effort, true);
            try std.testing.expectEqual(think != .effort or think.effort != .off, enable);
            if (think == .effort) {
                try std.testing.expectEqual(@as(i32, switch (think.effort) {
                    .low => 2048,
                    .medium => 8192,
                    else => -1,
                }), effort.?.budget);
            }
            var cc: chat_mod.ChatConfig = .{ .chat_template = family[1], .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
            const rendered = try chat_mod.renderChatTemplate(a, &.{.{ .role = "user", .content = root.get("messages").?.array.items[0].object.get("content").?.string }}, &cc, null, null, enable, if (effort) |e| e.effort else null, false);
            defer a.free(rendered);
            try std.testing.expect(std.mem.indexOf(u8, rendered, "literal prompt") != null);
            try std.testing.expectEqual(enable, think_tags.promptTailOpensThink(rendered));
            if (think == .effort and think.effort == .xhigh)
                try std.testing.expect(std.mem.indexOf(u8, rendered, "Reasoning effort is set to xhigh.") != null);
        }
    }
}

test "issue #1601: classifyHfStatus and sushi list catalogRow/writeCatalog distinguish token_rejected vs not_found" {
    // (a) Expired token 401 -> anonymous 200 succeeds on public repo.
    try testing.expectEqual(cli.HfStatus.ok, cli.classifyHfStatus(true, 401, 200));
    // (b) Expired token 401 -> anonymous 401/403/404 surfaces token_rejected (never not_found).
    try testing.expectEqual(cli.HfStatus.token_rejected, cli.classifyHfStatus(true, 401, 401));
    try testing.expectEqual(cli.HfStatus.token_rejected, cli.classifyHfStatus(true, 401, 403));
    try testing.expectEqual(cli.HfStatus.token_rejected, cli.classifyHfStatus(true, 401, 404));
    // (b2) Expired token 401 -> anonymous transient failure stays failed.
    try testing.expectEqual(cli.HfStatus.failed, cli.classifyHfStatus(true, 401, 503));
    try testing.expectEqual(cli.HfStatus.failed, cli.classifyHfStatus(true, 401, null));
    // (c) No token + 404 still reports not_found ("not yet published").
    try testing.expectEqual(cli.HfStatus.not_found, cli.classifyHfStatus(false, 404, null));
    try testing.expectEqual(cli.HfStatus.not_found, cli.classifyHfStatus(false, 401, null));
    try testing.expectEqual(cli.HfStatus.ok, cli.classifyHfStatus(false, 200, null));
    try testing.expectEqual(cli.HfStatus.failed, cli.classifyHfStatus(false, 502, null));

    // (d) `sushi list` formatting: token_rejected renders "(HTTP 401: token rejected)", never "(not yet published)".
    const a_pub: cli.Alias = .{ .name = "demo", .tag = "pub", .repo = "beamster/Pub", .tier_gb = 16 };
    const a_priv: cli.Alias = .{ .name = "demo", .tag = "priv", .repo = "beamster/Priv", .tier_gb = 16 };
    const a_miss: cli.Alias = .{ .name = "demo", .tag = "miss", .repo = "beamster/Miss", .tier_gb = 16 };
    const rows = [_]CatalogRow{
        catalogRow(a_pub, .{ .size = 2 << 30 }, false),
        catalogRow(a_priv, .token_rejected, false),
        catalogRow(a_miss, .not_found, false),
    };
    var buf: [2048]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try writeCatalog(&w, 64, &rows);
    const out = w.buffered();
    var saw_pub = false;
    var saw_priv = false;
    var saw_miss = false;
    var lines = std.mem.splitScalar(u8, out, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "demo:pub")) {
            saw_pub = true;
            try testing.expect(std.mem.indexOf(u8, line, "not yet published") == null);
            try testing.expect(std.mem.indexOf(u8, line, "token rejected") == null);
        } else if (std.mem.startsWith(u8, line, "demo:priv")) {
            saw_priv = true;
            try testing.expect(std.mem.indexOf(u8, line, "(HTTP 401: token rejected)") != null);
            try testing.expect(std.mem.indexOf(u8, line, "(not yet published)") == null);
        } else if (std.mem.startsWith(u8, line, "demo:miss")) {
            saw_miss = true;
            try testing.expect(std.mem.indexOf(u8, line, "(not yet published)") != null);
            try testing.expect(std.mem.indexOf(u8, line, "token rejected") == null);
        }
    }
    try testing.expect(saw_pub and saw_priv and saw_miss);
}

test "issue #1601: expired HF_TOKEN retries anonymously for public pull/list, surfaces HTTP 401 for private, preserves 404 without token" {
    const a = testing.allocator;
    const io = testing.io;
    const srv = try bindLoopbackForReplTest();
    defer _ = std.c.close(srv.fd);

    const endpoint = try std.fmt.allocPrintSentinel(a, "http://127.0.0.1:{d}", .{srv.port}, 0);
    defer a.free(endpoint);
    const prev_ep: ?[:0]u8 = if (std.c.getenv("SUSHI_HF_ENDPOINT")) |e| try a.dupeSentinel(u8, std.mem.span(e), 0) else null;
    const prev_tok: ?[:0]u8 = if (std.c.getenv("HF_TOKEN")) |e| try a.dupeSentinel(u8, std.mem.span(e), 0) else null;
    const prev_tok_path: ?[:0]u8 = if (std.c.getenv("HF_TOKEN_PATH")) |e| try a.dupeSentinel(u8, std.mem.span(e), 0) else null;
    const prev_hf_home: ?[:0]u8 = if (std.c.getenv("HF_HOME")) |e| try a.dupeSentinel(u8, std.mem.span(e), 0) else null;
    defer {
        if (prev_ep) |z| {
            _ = setenv("SUSHI_HF_ENDPOINT", z.ptr, 1);
            a.free(z);
        } else _ = unsetenv("SUSHI_HF_ENDPOINT");
        if (prev_tok) |z| {
            _ = setenv("HF_TOKEN", z.ptr, 1);
            a.free(z);
        } else _ = unsetenv("HF_TOKEN");
        if (prev_tok_path) |z| {
            _ = setenv("HF_TOKEN_PATH", z.ptr, 1);
            a.free(z);
        } else _ = unsetenv("HF_TOKEN_PATH");
        if (prev_hf_home) |z| {
            _ = setenv("HF_HOME", z.ptr, 1);
            a.free(z);
        } else _ = unsetenv("HF_HOME");
        hooks.resetHfTokenWarned();
    }
    _ = setenv("SUSHI_HF_ENDPOINT", endpoint.ptr, 1);

    const AuthStub = struct {
        fd: c_int,
        stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        auth_401_hits: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        anon_pub_hits: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

        fn run(self: *@This()) void {
            const unauth = "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            const forbidden = "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            const not_found = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            const tree_body = "[{\"type\":\"file\",\"path\":\"config.json\",\"size\":2},{\"type\":\"file\",\"path\":\"model.safetensors\",\"size\":5}]";
            var tree_buf: [512]u8 = undefined;
            const tree_resp = std.fmt.bufPrint(
                &tree_buf,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ tree_body.len, tree_body },
            ) catch return;
            const cfg_resp = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
            const w_resp = "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\n12345";
            const blobs_body = "{\"siblings\":[{\"rfilename\":\"config.json\",\"size\":2},{\"rfilename\":\"model.safetensors\",\"size\":5}]}";
            var blobs_buf: [512]u8 = undefined;
            const blobs_resp = std.fmt.bufPrint(
                &blobs_buf,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ blobs_body.len, blobs_body },
            ) catch return;
            const meta_resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 20\r\nConnection: close\r\n\r\n{\"sha\":\"commit1601\"}";

            while (!self.stop.load(.acquire)) {
                const c = std.c.accept(self.fd, null, null);
                if (c < 0) break;
                defer _ = std.c.close(c);
                var req_buf: [2048]u8 = undefined;
                const n = std.c.read(c, &req_buf, req_buf.len);
                if (n <= 0) continue;
                const req = req_buf[0..@intCast(n)];
                const has_expired_tok = std.mem.indexOf(u8, req, "Bearer expired-tok") != null;
                const is_dl_only_401 = std.mem.indexOf(u8, req, "beamster/DlOnly401") != null;
                const resp: []const u8 = if (has_expired_tok and (!is_dl_only_401 or std.mem.indexOf(u8, req, "/resolve/main/") != null)) blk: {
                    _ = self.auth_401_hits.fetchAdd(1, .monotonic);
                    break :blk unauth;
                } else if (std.mem.indexOf(u8, req, "beamster/PubRepo") != null or is_dl_only_401) blk: {
                    _ = self.anon_pub_hits.fetchAdd(1, .monotonic);
                    if (std.mem.indexOf(u8, req, "/tree/main") != null) break :blk tree_resp;
                    if (std.mem.indexOf(u8, req, "/resolve/main/config.json") != null) break :blk cfg_resp;
                    if (std.mem.indexOf(u8, req, "/resolve/main/model.safetensors") != null) break :blk w_resp;
                    if (std.mem.indexOf(u8, req, "blobs=true") != null) break :blk blobs_resp;
                    if (std.mem.indexOf(u8, req, "/api/models/beamster/") != null) break :blk meta_resp;
                    break :blk not_found;
                } else if (std.mem.indexOf(u8, req, "beamster/PrivRepo") != null)
                    forbidden
                else
                    not_found;
                var off: usize = 0;
                while (off < resp.len) {
                    const w = std.c.write(c, resp[off..].ptr, resp.len - off);
                    if (w <= 0) break;
                    off += @intCast(w);
                }
            }
        }
    };

    var stub: AuthStub = .{ .fd = srv.fd };
    const th = try std.Thread.spawn(.{}, AuthStub.run, .{&stub});
    defer {
        stub.stop.store(true, .release);
        var addr: std.posix.sockaddr.in = .{
            .family = std.posix.AF.INET,
            .port = std.mem.nativeToBig(u16, srv.port),
            .addr = std.mem.nativeToBig(u32, 0x7f000001),
            .zero = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
        };
        const wake = std.c.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            _ = std.c.connect(wake, @ptrCast(&addr), @sizeOf(std.posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        th.join();
    }

    const Capture = struct {
        alloc: std.mem.Allocator,
        lines: std.ArrayList(u8) = .empty,

        fn report(raw: *anyopaque, line: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.lines.appendSlice(self.alloc, line) catch {};
            self.lines.append(self.alloc, '\n') catch {};
        }
        fn event(_: *anyopaque, _: cli.PullEvent) bool {
            return true;
        }
        fn reset(self: *@This()) void {
            self.lines.clearRetainingCapacity();
        }
        fn deinit(self: *@This()) void {
            self.lines.deinit(self.alloc);
        }
    };

    var cap: Capture = .{ .alloc = a };
    defer cap.deinit();
    const reporter: Reporter = .{ .impl = @ptrCast(&cap), .reportFn = &Capture.report, .eventFn = &Capture.event };

    // Case A: Expired HF_TOKEN on public repo -> pullRepo retries anonymously, warns once, downloads all files.
    hooks.resetHfTokenWarned();
    _ = setenv("HF_TOKEN", "expired-tok", 1);
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        const dest = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dest);

        try pullRepo(a, io, .{ .repo = "beamster/PubRepo" }, dest, reporter, false, 1);
        const cfg_got = try tmp.dir.readFileAlloc(io, "config.json", a, .limited(64));
        defer a.free(cfg_got);
        const w_got = try tmp.dir.readFileAlloc(io, "model.safetensors", a, .limited(64));
        defer a.free(w_got);
        try testing.expectEqualStrings("{}", cfg_got);
        try testing.expectEqualStrings("12345", w_got);
        try testing.expect(stub.auth_401_hits.load(.monotonic) >= 1);
        try testing.expect(stub.anon_pub_hits.load(.monotonic) >= 3);
        try testing.expect(std.mem.indexOf(u8, cap.lines.items, cli.hf_token_rejected_warning) != null);
        // Warning emitted at most once.
        try testing.expectEqual(
            std.mem.indexOf(u8, cap.lines.items, cli.hf_token_rejected_warning),
            std.mem.lastIndexOf(u8, cap.lines.items, cli.hf_token_rejected_warning),
        );

        // `sushi list` size lookup on public repo with expired token retries anonymously and sets anon_only.
        var anon_only = false;
        const size_out = hooks.fetchSizeForTest(a, io, "beamster/PubRepo", &anon_only, reporter);
        try testing.expectEqual(FetchOutcome{ .size = 7 }, size_out);
        try testing.expect(anon_only);
    }

    // Case A2: File-download endpoint itself returns 401 on expired token (even if tree returned 200) ->
    // single-stream curlDownload retries anonymously and downloads all files cleanly.
    cap.reset();
    hooks.resetHfTokenWarned();
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        const dest = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dest);

        try pullRepo(a, io, .{ .repo = "beamster/DlOnly401" }, dest, reporter, false, 1);
        const w_got = try tmp.dir.readFileAlloc(io, "model.safetensors", a, .limited(64));
        defer a.free(w_got);
        try testing.expectEqualStrings("12345", w_got);
        try testing.expect(std.mem.indexOf(u8, cap.lines.items, cli.hf_token_rejected_warning) != null);
    }

    // Case B: Expired HF_TOKEN on private/gated repo (anonymous -> 403) -> surfaces HTTP 401 token-rejected error,
    // NEVER misleading "not yet published".
    cap.reset();
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        const dest = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dest);

        try expectError(error.PullFailed, pullRepo(a, io, .{ .repo = "beamster/PrivRepo" }, dest, reporter, false, 1));
        try testing.expect(std.mem.indexOf(u8, cap.lines.items, cli.hf_token_rejected_error) != null);
        try testing.expect(std.mem.indexOf(u8, cap.lines.items, "not be published yet") == null);

        var anon_only = false;
        try testing.expectEqual(FetchOutcome.token_rejected, hooks.fetchSizeForTest(a, io, "beamster/PrivRepo", &anon_only, reporter));
        try testing.expect(!anon_only);
    }

    // Case C: No token + missing repo (404) -> still reports "not be published yet" and `.not_found`.
    cap.reset();
    _ = unsetenv("HF_TOKEN");
    {
        var empty_home = testing.tmpDir(.{});
        defer empty_home.cleanup();
        const empty_root = try empty_home.dir.realPathFileAlloc(io, ".", a);
        defer a.free(empty_root);
        const missing_tok = try std.fmt.allocPrintSentinel(a, "{s}/no-token", .{empty_root}, 0);
        defer a.free(missing_tok);
        _ = setenv("HF_TOKEN_PATH", missing_tok.ptr, 1);

        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        const dest = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dest);

        try expectError(error.PullFailed, pullRepo(a, io, .{ .repo = "beamster/UnpubRepo" }, dest, reporter, false, 1));
        try testing.expect(std.mem.indexOf(u8, cap.lines.items, "it may not be published yet") != null);
        try testing.expect(std.mem.indexOf(u8, cap.lines.items, "token was rejected") == null);

        var anon_only = false;
        try testing.expectEqual(FetchOutcome.not_found, hooks.fetchSizeForTest(a, io, "beamster/UnpubRepo", &anon_only, reporter));
    }
}

test "issue #1601: curlGetWithAuth and curlGetPage do not double-free on 401 retry failure, handle 302->401, and strip Authorization on cross-origin redirect" {
    const a = testing.allocator;
    const io = testing.io;
    const origin_srv = try bindLoopbackForReplTest();
    defer _ = std.c.close(origin_srv.fd);
    const cdn_srv = try bindLoopbackForReplTest();
    defer _ = std.c.close(cdn_srv.fd);

    const prev_tok: ?[:0]u8 = if (std.c.getenv("HF_TOKEN")) |e| try a.dupeSentinel(u8, std.mem.span(e), 0) else null;
    defer {
        if (prev_tok) |z| {
            _ = setenv("HF_TOKEN", z.ptr, 1);
            a.free(z);
        } else _ = unsetenv("HF_TOKEN");
        hooks.resetHfTokenWarned();
    }
    _ = setenv("HF_TOKEN", "expired-tok", 1);

    const CdnStub = struct {
        fd: c_int,
        stop: std.atomic.Value(bool) = .init(false),
        hits: std.atomic.Value(u32) = .init(0),
        saw_auth: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            const ok = "HTTP/1.1 200 OK\r\nContent-Length: 3\r\nConnection: close\r\n\r\ncdn";
            while (!self.stop.load(.acquire)) {
                const c = std.c.accept(self.fd, null, null);
                if (c < 0) break;
                defer _ = std.c.close(c);
                var req_buf: [2048]u8 = undefined;
                const n = std.c.read(c, &req_buf, req_buf.len);
                if (n <= 0) continue;
                const req = req_buf[0..@intCast(n)];
                _ = self.hits.fetchAdd(1, .monotonic);
                if (std.mem.indexOf(u8, req, "Authorization:") != null or
                    std.mem.indexOf(u8, req, "authorization:") != null or
                    std.mem.indexOf(u8, req, "expired-tok") != null)
                {
                    self.saw_auth.store(true, .release);
                }
                _ = std.c.write(c, ok.ptr, ok.len);
            }
        }
    };

    const OriginStub = struct {
        fd: c_int,
        origin_port: u16,
        cdn_port: u16,
        stop: std.atomic.Value(bool) = .init(false),
        origin_saw_auth_on_redir: std.atomic.Value(bool) = .init(false),
        anon_retry_saw_auth: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            var next_buf: [256]u8 = undefined;
            const unauth_with_link = std.fmt.bufPrint(
                &next_buf,
                "HTTP/1.1 401 Unauthorized\r\nLink: <http://127.0.0.1:{d}/page2>; rel=\"next\"\r\nContent-Length: 9\r\nConnection: close\r\n\r\nbad-token",
                .{self.origin_port},
            ) catch return;
            var redir_cdn_buf: [256]u8 = undefined;
            const redir_cdn = std.fmt.bufPrint(
                &redir_cdn_buf,
                "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{d}/blob\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                .{self.cdn_port},
            ) catch return;
            const bad_proto = "HTTP/1.1 302 Found\r\nLocation: unsupported://fail\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            const redir_same = "HTTP/1.1 302 Found\r\nLocation: /same-401\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            const ok_same = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";

            while (!self.stop.load(.acquire)) {
                const c = std.c.accept(self.fd, null, null);
                if (c < 0) break;
                defer _ = std.c.close(c);
                var req_buf: [2048]u8 = undefined;
                const n = std.c.read(c, &req_buf, req_buf.len);
                if (n <= 0) continue;
                const req = req_buf[0..@intCast(n)];
                const has_tok = std.mem.indexOf(u8, req, "Bearer expired-tok") != null;
                const has_any_auth = std.mem.indexOf(u8, req, "Authorization:") != null or
                    std.mem.indexOf(u8, req, "authorization:") != null;
                const resp: []const u8 = if (std.mem.indexOf(u8, req, "GET /retry-fail ") != null)
                    (if (has_tok) unauth_with_link else bad_proto)
                else if (std.mem.indexOf(u8, req, "GET /redir-cdn ") != null) blk: {
                    if (has_tok) self.origin_saw_auth_on_redir.store(true, .release);
                    break :blk redir_cdn;
                } else if (std.mem.indexOf(u8, req, "GET /redir-401 ") != null)
                    redir_same
                else if (std.mem.indexOf(u8, req, "GET /same-401 ") != null) blk: {
                    if (has_tok) break :blk unauth_with_link;
                    if (has_any_auth) self.anon_retry_saw_auth.store(true, .release);
                    break :blk ok_same;
                } else ok_same;
                _ = std.c.write(c, resp.ptr, resp.len);
            }
        }
    };

    const wakePort = struct {
        fn wake(port: u16) void {
            var addr: std.posix.sockaddr.in = .{
                .family = std.posix.AF.INET,
                .port = std.mem.nativeToBig(u16, port),
                .addr = std.mem.nativeToBig(u32, 0x7f000001),
                .zero = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
            };
            const s = std.c.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
            if (s >= 0) {
                _ = std.c.connect(s, @ptrCast(&addr), @sizeOf(std.posix.sockaddr.in));
                _ = std.c.close(s);
            }
        }
    }.wake;

    var cdn: CdnStub = .{ .fd = cdn_srv.fd };
    const t_cdn = try std.Thread.spawn(.{}, CdnStub.run, .{&cdn});
    defer {
        cdn.stop.store(true, .release);
        wakePort(cdn_srv.port);
        t_cdn.join();
    }
    var origin: OriginStub = .{ .fd = origin_srv.fd, .origin_port = origin_srv.port, .cdn_port = cdn_srv.port };
    const t_origin = try std.Thread.spawn(.{}, OriginStub.run, .{&origin});
    defer {
        origin.stop.store(true, .release);
        wakePort(origin_srv.port);
        t_origin.join();
    }

    var dummy: u8 = 0;
    const quiet_rep: Reporter = .{
        .impl = &dummy,
        .reportFn = struct {
            fn f(_: *anyopaque, _: []const u8) void {}
        }.f,
    };

    // 1. Authenticated 401 -> anonymous curl failure MUST NOT double-free first.body / first.next_link.
    const fail_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/retry-fail", .{origin_srv.port});
    defer a.free(fail_url);
    try expectError(error.FetchFailed, hooks.curlGetWithAuthForTest(a, io, fail_url, true, true, quiet_rep));
    try expectError(error.FetchFailed, hooks.curlGetPageForTest(a, io, fail_url, true, quiet_rep));

    // 2. Cross-origin (distinct port) redirect via curl -L -H @file MUST strip Authorization on CDN hop.
    const cdn_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/redir-cdn", .{origin_srv.port});
    defer a.free(cdn_url);
    const got_cdn = try hooks.curlGetWithAuthForTest(a, io, cdn_url, true, true, quiet_rep);
    defer a.free(got_cdn.body);
    try testing.expectEqualStrings("cdn", got_cdn.body);
    try testing.expect(origin.origin_saw_auth_on_redir.load(.acquire));
    try testing.expectEqual(@as(u32, 1), cdn.hits.load(.monotonic));
    try testing.expect(!cdn.saw_auth.load(.acquire));

    // 3. Same-origin 302 -> 401 retries anonymously without sending any Authorization header.
    const redir401_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/redir-401", .{origin_srv.port});
    defer a.free(redir401_url);
    const got_r401 = try hooks.curlGetWithAuthForTest(a, io, redir401_url, true, true, quiet_rep);
    defer a.free(got_r401.body);
    try testing.expectEqual(cli.HfStatus.ok, got_r401.kind);
    try testing.expect(got_r401.anon_fallback);
    try testing.expectEqualStrings("ok", got_r401.body);
    try testing.expect(!origin.anon_retry_saw_auth.load(.acquire));
}

test "issue #1601: parallel ranged pull retries anonymously on HTTP 401 and surfaces HTTP 401 on private repo" {
    const a = testing.allocator;
    const io = testing.io;
    const srv = try bindLoopbackForReplTest();
    defer _ = std.c.close(srv.fd);

    const endpoint = try std.fmt.allocPrintSentinel(a, "http://127.0.0.1:{d}", .{srv.port}, 0);
    defer a.free(endpoint);
    const prev_ep: ?[:0]u8 = if (std.c.getenv("SUSHI_HF_ENDPOINT")) |e| try a.dupeSentinel(u8, std.mem.span(e), 0) else null;
    const prev_tok: ?[:0]u8 = if (std.c.getenv("HF_TOKEN")) |e| try a.dupeSentinel(u8, std.mem.span(e), 0) else null;
    const prev_min: ?[:0]u8 = if (std.c.getenv("SUSHI_PULL_PARALLEL_MIN_BYTES")) |e| try a.dupeSentinel(u8, std.mem.span(e), 0) else null;
    const prev_chunk: ?[:0]u8 = if (std.c.getenv("SUSHI_PULL_CHUNK_BYTES")) |e| try a.dupeSentinel(u8, std.mem.span(e), 0) else null;
    defer {
        if (prev_ep) |z| {
            _ = setenv("SUSHI_HF_ENDPOINT", z.ptr, 1);
            a.free(z);
        } else _ = unsetenv("SUSHI_HF_ENDPOINT");
        if (prev_tok) |z| {
            _ = setenv("HF_TOKEN", z.ptr, 1);
            a.free(z);
        } else _ = unsetenv("HF_TOKEN");
        if (prev_min) |z| {
            _ = setenv("SUSHI_PULL_PARALLEL_MIN_BYTES", z.ptr, 1);
            a.free(z);
        } else _ = unsetenv("SUSHI_PULL_PARALLEL_MIN_BYTES");
        if (prev_chunk) |z| {
            _ = setenv("SUSHI_PULL_CHUNK_BYTES", z.ptr, 1);
            a.free(z);
        } else _ = unsetenv("SUSHI_PULL_CHUNK_BYTES");
        hooks.resetHfTokenWarned();
    }
    _ = setenv("SUSHI_HF_ENDPOINT", endpoint.ptr, 1);
    _ = setenv("HF_TOKEN", "expired-tok", 1);
    _ = setenv("SUSHI_PULL_PARALLEL_MIN_BYTES", "2", 1);
    _ = setenv("SUSHI_PULL_CHUNK_BYTES", "2", 1);

    const payload = "ABCDEFGH";
    const RangeStub = struct {
        fd: c_int,
        stop: std.atomic.Value(bool) = .init(false),
        auth_401_hits: std.atomic.Value(u32) = .init(0),
        anon_206_hits: std.atomic.Value(u32) = .init(0),

        fn parseRange(req: []const u8, total: usize) ?struct { s: usize, e: usize } {
            const needle = "Range: bytes=";
            const pos = std.mem.indexOf(u8, req, needle) orelse return null;
            const rest = req[pos + needle.len ..];
            const end_line = std.mem.indexOfAny(u8, rest, "\r\n") orelse rest.len;
            const val = rest[0..end_line];
            const dash = std.mem.indexOfScalar(u8, val, '-') orelse return null;
            const s = std.fmt.parseInt(usize, val[0..dash], 10) catch return null;
            const e = std.fmt.parseInt(usize, val[dash + 1 ..], 10) catch return null;
            if (s > e or e >= total) return null;
            return .{ .s = s, .e = e };
        }

        fn run(self: *@This()) void {
            const unauth = "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            const forbidden = "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            const tree_body = "[{\"type\":\"file\",\"path\":\"model.safetensors\",\"size\":8}]";
            var tree_buf: [256]u8 = undefined;
            const tree_resp = std.fmt.bufPrint(
                &tree_buf,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ tree_body.len, tree_body },
            ) catch return;
            const meta_resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 19\r\nConnection: close\r\n\r\n{\"sha\":\"par1601ok\"}";

            while (!self.stop.load(.acquire)) {
                const c = std.c.accept(self.fd, null, null);
                if (c < 0) break;
                defer _ = std.c.close(c);
                var req_buf: [2048]u8 = undefined;
                const n = std.c.read(c, &req_buf, req_buf.len);
                if (n <= 0) continue;
                const req = req_buf[0..@intCast(n)];
                const has_tok = std.mem.indexOf(u8, req, "Bearer expired-tok") != null;
                if (std.mem.indexOf(u8, req, "/tree/main") != null) {
                    _ = std.c.write(c, tree_resp.ptr, tree_resp.len);
                    continue;
                }
                if (std.mem.indexOf(u8, req, "/api/models/beamster/") != null) {
                    _ = std.c.write(c, meta_resp.ptr, meta_resp.len);
                    continue;
                }
                if (has_tok) {
                    _ = self.auth_401_hits.fetchAdd(1, .monotonic);
                    _ = std.c.write(c, unauth.ptr, unauth.len);
                    continue;
                }
                if (std.mem.indexOf(u8, req, "beamster/ParPriv") != null) {
                    _ = std.c.write(c, forbidden.ptr, forbidden.len);
                    continue;
                }
                if (parseRange(req, payload.len)) |r| {
                    _ = self.anon_206_hits.fetchAdd(1, .monotonic);
                    const slice = payload[r.s .. r.e + 1];
                    var hbuf: [256]u8 = undefined;
                    const resp = std.fmt.bufPrint(
                        &hbuf,
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {d}-{d}/{d}\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                        .{ r.s, r.e, payload.len, slice.len, slice },
                    ) catch continue;
                    _ = std.c.write(c, resp.ptr, resp.len);
                } else {
                    _ = std.c.write(c, forbidden.ptr, forbidden.len);
                }
            }
        }
    };

    var stub: RangeStub = .{ .fd = srv.fd };
    const th = try std.Thread.spawn(.{}, RangeStub.run, .{&stub});
    defer {
        stub.stop.store(true, .release);
        var addr: std.posix.sockaddr.in = .{
            .family = std.posix.AF.INET,
            .port = std.mem.nativeToBig(u16, srv.port),
            .addr = std.mem.nativeToBig(u32, 0x7f000001),
            .zero = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
        };
        const wake = std.c.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            _ = std.c.connect(wake, @ptrCast(&addr), @sizeOf(std.posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        th.join();
    }

    const Capture = struct {
        alloc: std.mem.Allocator,
        lines: std.ArrayList(u8) = .empty,
        mu: std.c.pthread_mutex_t = .{},

        fn report(raw: *anyopaque, line: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            self.lines.appendSlice(self.alloc, line) catch {};
            self.lines.append(self.alloc, '\n') catch {};
        }
        fn event(_: *anyopaque, _: cli.PullEvent) bool {
            return true;
        }
        fn reset(self: *@This()) void {
            self.lines.clearRetainingCapacity();
        }
        fn deinit(self: *@This()) void {
            self.lines.deinit(self.alloc);
        }
    };

    var cap: Capture = .{ .alloc = a };
    defer cap.deinit();
    const reporter: Reporter = .{ .impl = @ptrCast(&cap), .reportFn = &Capture.report, .eventFn = &Capture.event };

    // 1. Public parallel pull: workers hit 401 on auth, retry anonymously with 206, assemble full file, warn once.
    hooks.resetHfTokenWarned();
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        const dest = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dest);

        try pullRepo(a, io, .{ .repo = "beamster/ParPub" }, dest, reporter, false, 2);
        const got = try tmp.dir.readFileAlloc(io, "model.safetensors", a, .limited(64));
        defer a.free(got);
        try testing.expectEqualStrings(payload, got);
        try testing.expect(stub.auth_401_hits.load(.monotonic) >= 1);
        try testing.expect(stub.anon_206_hits.load(.monotonic) >= 4);
        try testing.expect(std.mem.indexOf(u8, cap.lines.items, cli.hf_token_rejected_warning) != null);
        try testing.expectEqual(
            std.mem.indexOf(u8, cap.lines.items, cli.hf_token_rejected_warning),
            std.mem.lastIndexOf(u8, cap.lines.items, cli.hf_token_rejected_warning),
        );
    }

    // 2. Private parallel pull: workers hit 401 -> anon 403 -> TokenRejected error surfaced cleanly.
    cap.reset();
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        const dest = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dest);

        try expectError(error.PullFailed, pullRepo(a, io, .{ .repo = "beamster/ParPriv" }, dest, reporter, false, 2));
        try testing.expect(std.mem.indexOf(u8, cap.lines.items, cli.hf_token_rejected_error) != null);
    }
}
