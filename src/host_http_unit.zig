//! Host HTTP / server / dispatch compilation unit (`host_http.o`) under `-Dunits=true`:
//! compiled in parallel with `host_net_tls.o`, `host_cli_ops.o`, `mcp.o`, `server_api_infer.o`,
//! `server_api_admin.o`, `engine.o`, `text_chat.o`, `shared_cells.o`, `cooler.o`, `trellis.o`,
//! per-arch units, and `bento*.o`.
//!
//! Owns host-specific `Shared` / `SharedThreadLocal` cells (`!@hasDecl(root, "sushi_unit")`),
//! exports `sushi_host_main` (for `src/exe.zig`) and `sushi_engine_v1` (for
//! `src/engine_dylib_root.zig`), contains ZERO `std.http.Client` / `std.crypto.tls` (outbound
//! TLS lives solely in `host_net_tls.o`), and imports ZERO `src/<arch>/`, ZERO
//! `src/arch/registry.zig`, ZERO `engine_digest`, and ZERO `-Darchs` so `sushi` and
//! `libsushi_engine.dylib` share the exact same `host_http.o`.
const std = @import("std");
const main_mod = @import("main.zig");
const engine_dylib_mod = @import("engine_dylib.zig");
const shared_cell = @import("shared_cell.zig");
const server_state = @import("server_state.zig");
const request_arm = @import("request_arm.zig");
const model_registry_mod = @import("model_registry.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const decode_constraints = @import("text_chat.zig").decode_constraints;

const host_cells = engine_dylib_mod.host_cells;

// What `sushi_trellis` reads from its `tensor_host` root, matching `main.zig`.
pub const tensor = main_mod.tensor;
pub const io_util = main_mod.io_util;
pub const log = main_mod.log;
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const host_backend = struct {};
pub const cli_ops_backend = struct {};
pub const mcp_backend = struct {};
pub const text_chat_backend = struct {};
pub const server_api_infer_backend = struct {};
pub const server_api_admin_backend = struct {};
pub const media_backend = struct {};
pub const engram_backend = struct {};
pub const kv_cache_io_backend = struct {};
pub const expert_io_tp_backend = struct {};
pub const engine_backend = struct {};
pub const scheduler_backend = struct {};
pub const model_load_billing_backend = struct {};
pub const trunk_kld_backend = struct {};
pub const arch_registry_test = struct {};

pub const std_options = main_mod.std_options;

comptime {
    @export(&hostMain, .{ .name = "sushi_host_main", .visibility = .hidden });
    @export(&hostNoteActivity, .{ .name = "sushi_host_note_activity", .visibility = .hidden });
    @export(&hostLoopCloseBound, .{ .name = "sushi_host_loop_close_bound", .visibility = .hidden });
    shared_cell.validateRegistry(host_cells);
    for (host_cells) |Cell| {
        _ = &Cell.keep;
    }
    _ = engine_dylib_mod.table;
}

fn hostNoteActivity() callconv(.c) void {
    server_state.shared().gauge_sampler.noteActivity();
}

fn hostLoopCloseBound(
    alloc_ptr: *const std.mem.Allocator,
    lm: *model_registry_mod.LoadedModel,
    tok: *const tokenizer_mod.Tokenizer,
    prompt_ptr: [*]const u32,
    prompt_len: usize,
    enable_thinking: bool,
    out: *decode_constraints.ThinkBound,
) callconv(.c) bool {
    const b = request_arm.loopCloseBound(alloc_ptr.*, lm.handle != null, lm.chat_config, tok, prompt_ptr[0..prompt_len], enable_thinking) orelse return false;
    out.* = b;
    return true;
}

fn hostMain(argc: c_int, argv: [*][*:0]u8, envp: [*:null]?[*:0]u8) callconv(.c) u8 {
    // Force-retain every exported `Shared` / `SharedThreadLocal` accessor in ReleaseFast.
    engine_dylib_mod.keepUnitSharedCells();

    var env_count: usize = 0;
    while (envp[env_count] != null) : (env_count += 1) {}
    const args: std.process.Args.Vector = argv[0..@intCast(argc)];
    const environ: std.process.Environ.Block = .{ .slice = envp[0..env_count :null] };
    if (std.Options.debug_threaded_io) |t| {
        if (@sizeOf(std.Io.Threaded.Argv0) != 0) t.argv0.value = argv[0];
        t.environ = .{ .process_environ = .{ .block = environ } };
        t.environ_initialized = environ.isEmpty();
    }
    const gpa = std.heap.c_allocator;
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    var threaded: std.Io.Threaded = .init(gpa, .{ .argv0 = .init(.{ .vector = args }), .environ = .{ .block = environ } });
    defer threaded.deinit();
    var environ_map = std.process.Environ.createMap(.{ .block = environ }, gpa) catch |e| std.process.fatal("failed to parse environment variables: {t}", .{e});
    defer environ_map.deinit();
    const preopens = std.process.Preopens.init(arena.allocator()) catch |e| std.process.fatal("failed to init preopens: {t}", .{e});
    main_mod.main(.{
        .minimal = .{ .args = .{ .vector = args }, .environ = .{ .block = environ } },
        .arena = &arena,
        .gpa = gpa,
        .io = threaded.io(),
        .environ_map = &environ_map,
        .preopens = preopens,
    });
    return 0;
}
