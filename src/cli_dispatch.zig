//! Subcommand dispatch and standalone info outputs (`--help`, `--version`)
//! for `sushi` (`src/main.zig`).
//!
//! Rank 1 leaf in the CLI DAG (never imports `main.zig`, `cli_serve.zig`, or `cli_offline.zig`).
const std = @import("std");
const trunk = @import("trunk.zig");
const streaming_budget = @import("billing/budget.zig");
const bills_refusal = @import("billing/refusal.zig");
const cli_parse = @import("cli_parse.zig");
const cli_ops_call = @import("cli_ops_call.zig");
const host_http_call = @import("host_http_call.zig");
const server_api_admin_call = @import("server_api_admin_call.zig");
const mcp_call = @import("mcp_call.zig");
const split = @import("unit_split.zig");
const mlb_call = @import("model_load_billing_call.zig");
const trunk_kld_call = @import("trunk_kld_call.zig");
const help = @import("help.zig");
const flag_value = @import("flag_value.zig");
const arch_flags = @import("arch/flags.zig");
const log = @import("log.zig");
const version_mod = @import("version.zig");

pub fn printText(io: std.Io, text: []const u8) void {
    var stdout_buf: [4096]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
    stdout_w.interface.writeAll(text) catch {};
    stdout_w.interface.flush() catch {};
}

pub fn printUsage(io: std.Io) void {
    printText(io, help.text());
}

/// Report app + engine version WITHOUT booting the server.
pub fn printVersion(io: std.Io, app_version: []const u8) void {
    const info = version_mod.Info{
        .app = app_version,
        .git = version_mod.gitDescribe(),
        .engine = "cooler",
        .nax = trunk.naxStatus(),
    };
    var ver_buf: [512]u8 = undefined;
    var ver_w = std.Io.File.stdout().writerStreaming(io, &ver_buf);
    version_mod.writeReport(&ver_w.interface, info) catch {};
    ver_w.interface.flush() catch {};
}

/// Hidden compatibility output for `--guest-manifest`: 1.1-1.9.3 `sushi update`
/// runs it as its post-swap smoke test and parses `.version`.
pub fn printGuestManifestCompat(io: std.Io, app_version: []const u8) void {
    var out_buf: [256]u8 = undefined;
    var out_w = std.Io.File.stdout().writerStreaming(io, &out_buf);
    version_mod.writeGuestManifestCompat(&out_w.interface, app_version) catch {};
    out_w.interface.flush() catch {};
}

/// Crisp one-line redirect printed when someone runs the removed `sushi convert` command.
pub const convert_moved_msg = "sushi convert has moved to the standalone `bento` binary — run `bento --help` (e.g. `bento pack ...` or `bento quant ...`)";

/// True when the leading subcommand `cmd` never touches MLX/Metal in the `sushi` process
/// (including removed `convert`, which exits immediately with a pointer to `bento`).
pub fn firstCommandSkipsGpu(cmd: []const u8) bool {
    return std.mem.eql(u8, cmd, "pull") or std.mem.eql(u8, cmd, "list") or std.mem.eql(u8, cmd, "launch") or
        std.mem.eql(u8, cmd, "update") or std.mem.eql(u8, cmd, "repack") or std.mem.eql(u8, cmd, "memory-bill") or
        std.mem.eql(u8, cmd, "convert") or std.mem.eql(u8, cmd, "mcp") or
        arch_flags.commandSkipsGpu(cmd);
}

/// True for standalone info flags that exit before touching MLX/Metal.
pub fn flagSkipsGpu(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--version") or std.mem.eql(u8, arg, "--guest-manifest") or
        std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h");
}

/// False for the commands and flags that never touch MLX, so they do not wake Metal.
pub fn commandUsesGpu(proc_args: std.process.Args) bool {
    var it = std.process.Args.Iterator.init(proc_args);
    _ = it.next();
    var first = true;
    while (it.next()) |a| {
        if (first and firstCommandSkipsGpu(a)) return false;
        first = false;
        if (flagSkipsGpu(a)) return false;
    }
    return true;
}

/// State handed from `dispatchSubcommand` to launch-flag parsing when a subcommand falls through
/// into serve/run/bench (`sushi run`, `sushi serve`, `sushi bench --model`, or bare flags).
pub const DispatchState = struct {
    args: []const []const u8,
    arg_start: usize = 1,
    run_model_dir: ?[]u8 = null,
    use_default_models_root: bool = false,
    bench_run: ?*cli_ops_call.BenchInProcessOpaque = null,
    /// Started once the model is up, in place of a listener: `bench --model`'s run, or the engine dylib's host.
    embedded: ?*const fn () anyerror!std.Thread = null,
    /// The engine dylib: the host process owns SIGINT/SIGTERM.
    hosted: bool = false,
    repl_after_serve: bool = false,

    pub fn deinit(self: *DispatchState, allocator: std.mem.Allocator) void {
        if (self.bench_run) |r| cli_ops_call.benchFinish(r);
        if (self.run_model_dir) |d| allocator.free(d);
        self.bench_run = null;
        self.run_model_dir = null;
    }
};

pub const DispatchResult = union(enum) {
    done,
    proceed: DispatchState,
};

/// The argument `sushi pull` names when it refuses one: the extra one, or an unknown flag.
fn pullOffender(rest: []const []const u8) []const u8 {
    return cli_parse.pullOffendingArg(rest);
}

/// Why `sushi run <model> [options]` (`rest` = everything after `run`) refuses before resolving anything: a
/// flag where the model goes, or a `--model` naming a second checkpoint the positional one would silently
/// win over. Null when the arguments are coherent.
pub fn runArgsRefusal(buf: []u8, rest: []const []const u8) ?[]const u8 {
    if (rest.len == 0) return null;
    if (std.mem.startsWith(u8, rest[0], "-")) {
        return std.fmt.bufPrint(buf, "sushi run: expected a model before any flag, got '{s}' (usage: sushi run <model> [options])", .{rest[0]}) catch "sushi run: expected a model before any flag (usage: sushi run <model> [options])";
    }
    var has_weight_budget = false;
    var has_ssd_budget = false;
    var mem_tenths: u32 = 0;
    var weight_tenths: u32 = 0;
    var ssd_bytes: u64 = 0;
    var i: usize = 1;
    while (i < rest.len) : (i += 1) {
        if ((std.mem.eql(u8, rest[i], "--prompt") or std.mem.eql(u8, rest[i], "-p") or std.mem.eql(u8, rest[i], "--lora") or std.mem.eql(u8, rest[i], "--mtp-lora")) and flag_value.follows(rest, i)) {
            i += 1;
            continue;
        }
        if (std.mem.eql(u8, rest[i], "--model") or std.mem.startsWith(u8, rest[i], "--model=")) {
            return std.fmt.bufPrint(buf, "sushi run {s}: --model names a second model; pass one (sushi run <model>, or sushi serve --model <path>)", .{rest[0]}) catch "sushi run: --model names a second model; pass one";
        }
        if (std.mem.eql(u8, rest[i], "--memory-budget-gb") and flag_value.follows(rest, i)) {
            i += 1;
            mem_tenths = streaming_budget.parseMemoryBudgetGbTenths(rest[i]) catch 0;
        } else if (std.mem.startsWith(u8, rest[i], "--memory-budget-gb=")) {
            mem_tenths = streaming_budget.parseMemoryBudgetGbTenths(rest[i]["--memory-budget-gb=".len..]) catch 0;
        } else if (std.mem.eql(u8, rest[i], "--weight-budget-gb")) {
            has_weight_budget = true;
            if (flag_value.follows(rest, i)) {
                i += 1;
                weight_tenths = streaming_budget.parseWeightBudgetGbTenths(rest[i]) catch 0;
            }
        } else if (std.mem.startsWith(u8, rest[i], "--weight-budget-gb=")) {
            has_weight_budget = true;
            weight_tenths = streaming_budget.parseWeightBudgetGbTenths(rest[i]["--weight-budget-gb=".len..]) catch 0;
        } else if (std.mem.eql(u8, rest[i], "--ssd-budget-gb")) {
            has_ssd_budget = true;
            if (flag_value.follows(rest, i)) {
                i += 1;
                ssd_bytes = streaming_budget.parseSsdBudgetGb(rest[i]) catch 0;
            }
        } else if (std.mem.startsWith(u8, rest[i], "--ssd-budget-gb=")) {
            has_ssd_budget = true;
            ssd_bytes = streaming_budget.parseSsdBudgetGb(rest[i]["--ssd-budget-gb=".len..]) catch 0;
        }
    }
    if (has_weight_budget and has_ssd_budget) {
        return streaming_budget.budget_flags_conflict_msg;
    }
    const eff_w_tenths: u32 = if (weight_tenths > 0)
        weight_tenths
    else if (ssd_bytes > 0)
        streaming_budget.bytesToMemoryBudgetTenthsCeil(ssd_bytes)
    else
        0;
    if (mem_tenths > 0 and eff_w_tenths > mem_tenths) {
        var wbuf: [16]u8 = undefined;
        var mbuf: [16]u8 = undefined;
        const wflag: []const u8 = if (weight_tenths == 0 and ssd_bytes > 0) "--ssd-budget-gb" else "--weight-budget-gb";
        return std.fmt.bufPrint(buf, "{s} ({s}) cannot exceed --memory-budget-gb ({s})", .{
            wflag,
            bills_refusal.formatTenthsGb(&wbuf, eff_w_tenths),
            bills_refusal.formatTenthsGb(&mbuf, mem_tenths),
        }) catch streaming_budget.weight_exceeds_memory_msg;
    }
    return null;
}

test "cli dispatch: run refuses a flag in the model slot and a second model via --model" {
    const t = std.testing;
    var buf: [256]u8 = undefined;
    try t.expect(runArgsRefusal(&buf, &.{"m"}) == null);
    try t.expect(runArgsRefusal(&buf, &.{ "m", "--prompt", "hi", "--port", "8080" }) == null);
    try t.expect(runArgsRefusal(&buf, &.{ "m", "-p", "explain --model flag" }) == null);
    try t.expectEqualStrings(
        "sushi run m: --model names a second model; pass one (sushi run <model>, or sushi serve --model <path>)",
        runArgsRefusal(&buf, &.{ "m", "--model", "/tmp/other" }).?,
    );
    try t.expect(runArgsRefusal(&buf, &.{ "m", "--model=/tmp/other" }) != null);
    try t.expectEqualStrings(
        "sushi run: expected a model before any flag, got '--model' (usage: sushi run <model> [options])",
        runArgsRefusal(&buf, &.{ "--model", "x" }).?,
    );
    try t.expect(runArgsRefusal(&buf, &.{"--hf-cache"}) != null);
    try t.expectEqualStrings("--hf-cache", pullOffender(&.{"--hf-cache"}));
    try t.expectEqualStrings("extra", pullOffender(&.{ "m", "extra" }));
    // Early pre-pull rejection of conflicting budget flags and W > M.
    try t.expectEqualStrings(
        streaming_budget.budget_flags_conflict_msg,
        runArgsRefusal(&buf, &.{ "m", "--weight-budget-gb", "40", "--ssd-budget-gb", "40" }).?,
    );
    try t.expectEqualStrings(
        "--weight-budget-gb (60) cannot exceed --memory-budget-gb (53)",
        runArgsRefusal(&buf, &.{ "m", "--memory-budget-gb", "53", "--weight-budget-gb", "60" }).?,
    );
    try t.expectEqualStrings(
        "--ssd-budget-gb (60) cannot exceed --memory-budget-gb (53)",
        runArgsRefusal(&buf, &.{ "m", "--memory-budget-gb", "53", "--ssd-budget-gb", "60" }).?,
    );
    try t.expect(runArgsRefusal(&buf, &.{ "m", "--memory-budget-gb", "53", "--weight-budget-gb", "42" }) == null);
}

test "cli dispatch: removed convert subcommand skips GPU init and points to bento" {
    const t = std.testing;
    try t.expect(firstCommandSkipsGpu("convert"));
    try t.expect(firstCommandSkipsGpu("pull"));
    try t.expect(!firstCommandSkipsGpu("serve"));
    try t.expect(!firstCommandSkipsGpu("run"));
    try t.expect(!firstCommandSkipsGpu("kld"));
    try t.expect(flagSkipsGpu("--version"));
    try t.expect(flagSkipsGpu("--guest-manifest"));
    try t.expect(!flagSkipsGpu("--serve"));
    try t.expect(std.mem.indexOf(u8, convert_moved_msg, "bento") != null);
}

/// Handles standalone subcommands (`pull`, `list`, `launch`, `kld`, `convert`, `repack`,
/// `memory-bill`, `update`, arch commands, and subcommand `--help`) or prepares fallthrough state
/// for `run`, `serve`, `bench --model`, and bare launch flags.
pub fn dispatchSubcommand(
    allocator: std.mem.Allocator,
    io: std.Io,
    initial_args: []const []const u8,
) !DispatchResult {
    var state: DispatchState = .{ .args = initial_args };
    errdefer state.deinit(allocator);

    if (initial_args.len < 2 or initial_args[1].len == 0 or initial_args[1][0] == '-') {
        return .{ .proceed = state };
    }

    const cmd = initial_args[1];
    const asks_help = initial_args.len > 2 and flag_value.isHelp(initial_args[2]);
    if (asks_help and std.mem.eql(u8, cmd, "pull")) {
        printText(io, help.pull_usage);
        return .done;
    } else if (asks_help and std.mem.eql(u8, cmd, "list")) {
        printText(io, help.list_usage);
        return .done;
    } else if (asks_help and (std.mem.eql(u8, cmd, "run") or std.mem.eql(u8, cmd, "serve"))) {
        printUsage(io);
        return .done;
    } else if (std.mem.eql(u8, cmd, "pull")) {
        const pull_args = cli_parse.parsePullArgs(initial_args[2..]) catch |err| {
            switch (err) {
                error.MissingModel => log.err("usage: sushi pull <model> [--connections <n>]\n", .{}),
                error.UnexpectedArgument => log.err("sushi pull: unexpected argument '{s}' (usage: sushi pull <model> [--connections <n>])\n", .{pullOffender(initial_args[2..])}),
                error.MissingConnectionsValue => log.err("sushi pull: --connections expects an integer in 1..16 (usage: sushi pull <model> [--connections <n>])\n", .{}),
                error.InvalidConnections => log.err("sushi pull: --connections expects an integer in 1..16; got '{s}'\n", .{cli_parse.pullBadConnectionsValue(initial_args[2..])}),
            }
            std.process.exit(1);
        };
        try cli_ops_call.cliCmdPull(allocator, io, pull_args);
        return .done;
    } else if (std.mem.eql(u8, cmd, "list")) {
        const list_opts = cli_parse.parseListArgs(initial_args[2..]) catch {
            log.err("sushi list: unexpected argument (usage: sushi list [--hf-cache] [--include-fixtures])\n", .{});
            std.process.exit(1);
        };
        try cli_ops_call.cliCmdList(allocator, io, list_opts);
        return .done;
    } else if (std.mem.eql(u8, cmd, "run")) {
        if (initial_args.len < 3) {
            log.err("usage: sushi run <model> [options]\n", .{});
            std.process.exit(1);
        }
        var refusal_buf: [256]u8 = undefined;
        if (runArgsRefusal(&refusal_buf, initial_args[2..])) |why| {
            log.err("{s}\n", .{why});
            std.process.exit(1);
        }
        var run_hf_cache = false;
        var ri: usize = 3;
        while (ri < initial_args.len) : (ri += 1) {
            if ((std.mem.eql(u8, initial_args[ri], "--prompt") or std.mem.eql(u8, initial_args[ri], "-p") or std.mem.eql(u8, initial_args[ri], "--lora") or std.mem.eql(u8, initial_args[ri], "--mtp-lora")) and flag_value.follows(initial_args, ri)) {
                ri += 1;
            } else if (std.mem.eql(u8, initial_args[ri], "--hf-cache")) {
                run_hf_cache = true;
            }
        }
        state.run_model_dir = try cli_ops_call.cliEnsureModelAvailableWithOptions(allocator, io, initial_args[2], .{
            .use_hf_cache = if (run_hf_cache) true else null,
        });
        // `run` is the chat UX — refuse non-chat models up front instead
        // of booting a server whose chat surface can only 400.
        if (server_api_admin_call.discoveryClassifyModelPath(io, allocator, state.run_model_dir.?)) |kind| {
            if (kind != .chat) {
                log.err("'{s}' is {s} — `sushi run` starts a chat REPL, which it can't serve.\n", .{ initial_args[2], kind.describe() });
                std.process.exit(1);
            }
        }
        state.arg_start = 3;
        state.use_default_models_root = true;
        state.repl_after_serve = std.Io.File.stdin().isTty(io) catch false;
        return .{ .proceed = state };
    } else if (std.mem.eql(u8, cmd, "serve")) {
        state.arg_start = 2;
        state.use_default_models_root = true;
        return .{ .proceed = state };
    } else if (std.mem.eql(u8, cmd, "launch")) {
        if (initial_args.len < 3) {
            log.err("usage: sushi launch <agent> — supported: {s}\n", .{cli_ops_call.launchAgentNames()});
            std.process.exit(1);
        }
        try cli_ops_call.launchCmdLaunch(allocator, io, initial_args[2..]);
        return .done;
    } else if (std.mem.eql(u8, cmd, "kld")) {
        if (comptime split.call_trunk_kld_extern) {
            try trunk_kld_call.cmdKld(allocator, io, initial_args[2..]);
        } else {
            try @import("module_root").trunk_kld_backend.kld.cmdKld(allocator, io, initial_args[2..]);
        }
        return .done;
    } else if (std.mem.eql(u8, cmd, "bench")) {
        if (try cli_ops_call.benchStart(allocator, io, initial_args[2..])) |run| {
            state.bench_run = run;
            state.embedded = cli_ops_call.benchEmbeddedClient;
            cli_ops_call.benchSetCurrent(run);
            // The serve parser below reads the flags the bench left, as `sushi serve --model` does.
            state.args = try cli_ops_call.benchArgv(run, initial_args[0]);
            state.arg_start = 1;
            return .{ .proceed = state };
        }
        return .done;
    } else if (std.mem.eql(u8, cmd, "convert")) {
        log.err("{s}\n", .{convert_moved_msg});
        std.process.exit(1);
    } else if (std.mem.eql(u8, cmd, "repack")) {
        try cli_ops_call.repackCmdRepack(allocator, io, initial_args[2..]);
        return .done;
    } else if (std.mem.eql(u8, cmd, "memory-bill")) {
        if (comptime split.call_model_load_billing_extern) {
            try mlb_call.cmdMemoryBill(allocator, io, initial_args[2..]);
        } else {
            try @import("module_root").model_load_billing_backend.memory_bill.cmdMemoryBill(allocator, io, initial_args[2..]);
        }
        return .done;
    } else if (std.mem.eql(u8, cmd, "update")) {
        try host_http_call.updateCmdUpdate(allocator, io, initial_args[2..]);
        return .done;
    } else if (std.mem.eql(u8, cmd, "mcp")) {
        try mcp_call.stdioRun(allocator, io, initial_args[2..]);
        return .done;
    } else if (try arch_flags.runCommand(allocator, io, cmd, initial_args[2..])) {
        return .done;
    } else {
        log.err("unknown command '{s}' (expected {s})\n", .{ cmd, help.knownCommands() });
        std.process.exit(1);
    }
}
