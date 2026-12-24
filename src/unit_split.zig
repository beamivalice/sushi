//! Compile-unit identity for `-Dunits` builds.
//!
//! Each `.o` compile unit sets `pub const sushi_unit = .<name>;` on its root file
//! (`src/shared_cells_unit.zig` -> `.shared_cells`, `src/cooler_unit.zig` -> `.cooler`,
//! `src/trellis/unit.zig` -> `.trellis`). Process-wide `SharedOwned` / `SharedThreadLocalOwned`
//! cells are owned by their designated compile unit (`shared_cells.o` for cross-cutting leaves;
//! domain units for domain-owned cells), while legacy `Shared` cells remain owned by `.host`
//! (omitting `sushi_unit` so `shared_cell.in_unit == false`).
//!
//! When `-Dunits=false`, all cross-unit flags are `false` and every wrapper compiles to a direct
//! local call with zero overhead. Under `-Dunits=true`, test roots (`current == .host`) link the
//! shared `*_test.o` unit set (`test_seams = true`) while keeping inline-tested domains local via
//! `build_options.unit_local_<domain>`.
const root = @import("root");
const std = @import("std");
const build_options = @import("build_options");

pub const Unit = enum {
    monolithic,
    shared_cells,
    text_chat,
    host,
    host_net_tls,
    host_cli_ops,
    mcp,
    scheduler,
    model_load_billing,
    trunk_kld,
    engram,
    media,
    kv_cache_io,
    expert_io_tp,
    server_api_infer,
    server_api_admin,
    cooler,
    trellis,
    qwen4,
    qwen4_forward,
    qwen4_attn,
    dsv41,
    dsv41_forward,
    dsv41_kld_aux,
    step5,
    step5_forward,
    mistral5,
    mistral5_forward,
    glimmer,
    glimmer_forward,
    bento,
    bento_tune,
    bento_codecs,
    bento_qwen4,
    bento_dsv41,
    bento_step5,
    bento_mistral5,
    metallib_resolve,
    link,
};

fn optBool(comptime name: []const u8, comptime default: bool) bool {
    return if (@hasDecl(build_options, name)) @field(build_options, name) else default;
}

pub const units_enabled: bool = optBool("units", false);

pub const current: Unit = if (!units_enabled)
    .monolithic
else if (@hasDecl(root, "sushi_unit"))
    @as(Unit, root.sushi_unit)
else
    .host;

/// True when `u`'s implementation lives inside this compile unit (owning `SharedOwned(u, ...)`
/// cells and dispatching locally instead of via `@extern`).
///
/// Under `-Dunits=false`, every unit is local. Under `-Dunits=true`, standalone `.o` units own
/// only themselves, while test roots (`current == .host`) can keep specific inline-tested domains
/// local via `build_options.unit_local_<domain>` while linking shared `*_test.o` units for the rest.
pub fn isLocal(comptime u: Unit) bool {
    if (!units_enabled) return true;
    if (current == u) return true;
    if (current == .host) return optBool("unit_local_" ++ @tagName(u), false);
    return false;
}

pub const is_bento: bool = units_enabled and (current == .bento or std.mem.startsWith(u8, @tagName(current), "bento_"));

/// True when this compile unit (`bento_tune.o`) exports `sushi_bento_tune_run`.
pub const export_bento_tune: bool = units_enabled and current == .bento_tune;

/// True when this compile unit calls `bento_codecs.o` via C-ABI `extern` symbols
/// (`sushi_bento_codecs_*`) instead of compiling heavy GPU/quantization codec bodies locally.
pub const call_bento_codecs_extern: bool = units_enabled and !isLocal(.bento_codecs);

/// True when this compile unit (`bento_codecs.o`) exports `sushi_bento_codecs_*` C-ABI symbols.
pub const export_bento_codecs: bool = units_enabled and current == .bento_codecs;

/// True when this compile unit calls Cooler via C-ABI `extern` symbols (`sushi_cooler_*`)
/// instead of compiling Cooler implementation bodies locally.
pub const call_cooler_extern: bool = units_enabled and !isLocal(.cooler);

/// True when this compile unit exports Cooler C-ABI symbols (`sushi_cooler_*`).
pub const export_cooler: bool = units_enabled and isLocal(.cooler);

/// True when this compile unit calls Trellis via C-ABI `extern` symbols (`sushi_trellis_*`)
/// instead of compiling Trellis implementation bodies locally.
pub const call_trellis_extern: bool = units_enabled and !isLocal(.trellis);

/// True when this compile unit exports Trellis C-ABI symbols (`sushi_trellis_*`).
pub const export_trellis: bool = units_enabled and current == .trellis;

/// Non-arch, non-bento callers of `scheduler.o` (`sushi_scheduler_*`).
/// CRITICAL: `bento` links `qwen4*.o`, `dsv41*.o`, `engram.o`, `cooler.o`, `trellis.o`,
/// `text_chat.o`, and `shared_cells.o` WITHOUT `scheduler.o`, `model_load_billing.o`, or
/// `trunk_kld.o` — NEVER express these flags as `current != .<unit>`.
pub const call_scheduler_extern: bool = units_enabled and (current == .host or current == .host_net_tls or current == .host_cli_ops or current == .server_api_infer or current == .server_api_admin or current == .model_load_billing or current == .trunk_kld) and !isLocal(.scheduler);

/// True when this compile unit (`scheduler.o` or a test binary keeping `scheduler` local) exports `sushi_scheduler_*` C-ABI symbols.
pub const export_scheduler: bool = units_enabled and isLocal(.scheduler);

/// Non-arch, non-bento callers of `model_load_billing.o` (`sushi_mlb_*`).
pub const call_model_load_billing_extern: bool = units_enabled and (current == .host or current == .host_net_tls or current == .host_cli_ops or current == .server_api_infer or current == .server_api_admin or current == .scheduler or current == .trunk_kld) and !isLocal(.model_load_billing);

/// True when this compile unit (`model_load_billing.o` or a test binary keeping `model_load_billing` local) exports `sushi_mlb_*` C-ABI symbols.
pub const export_model_load_billing: bool = units_enabled and isLocal(.model_load_billing);

/// Callers of `trunk_kld.o` (`sushi_trunk_kld_*`).
/// Both `sushi` / `libsushi_engine.dylib`, `bento`, and `TestSharedUnits` link `trunk_kld*.o`, so
/// arch, bento, and test units share one compiled `Trunk` / `model_weights` / `checkpoint_catalog`
/// / `imatrix` / `kld` implementation instead of duplicating ~160–240 KB of `__text` per unit.
/// Test binaries that directly inline-test `trunk_kld` internals (`test-load`, `test-host-*`) set
/// `unit_local_trunk_kld = true`.
pub const call_trunk_kld_extern: bool = units_enabled and current != .trunk_kld and !optBool("unit_local_trunk_kld", false);

/// True when this compile unit (`trunk_kld.o` or a test binary keeping `trunk_kld` local) exports `sushi_trunk_kld_*` C-ABI symbols.
pub const export_trunk_kld: bool = units_enabled and isLocal(.trunk_kld);

/// Compatibility alias for `src/server.zig` (`host_http.o` / `host_net_tls.o` / `host_cli_ops.o` /
/// `server_api_{infer,admin}.o` calling scheduler/engine C-ABI).
pub const call_engine_extern: bool = units_enabled and (current == .host or current == .host_net_tls or current == .host_cli_ops or current == .server_api_infer or current == .server_api_admin) and !isLocal(.scheduler);

/// True when this compile unit calls Engram / EngramStore via C-ABI `extern` symbols
/// (`sushi_engram_*`, `sushi_engram_store_*`) instead of compiling `src/engram.zig` /
/// `src/engram_store.zig` locally.
pub const call_engram_extern: bool = units_enabled and !isLocal(.engram);

/// True when this compile unit (`engram.o` or a test binary keeping `engram` local) exports Engram C-ABI symbols.
pub const export_engram: bool = units_enabled and isLocal(.engram);

/// True when this compile unit calls KV cache / prefix cache / SSD tier / KV offload via C-ABI
/// `extern` symbols (`sushi_kv_cache_io_*`) instead of compiling the 21 KV impl files locally.
pub const call_kv_cache_io_extern: bool = units_enabled and !isLocal(.kv_cache_io);

/// True when this compile unit (`kv_cache_io.o` or a test binary keeping `kv_cache_io` local)
/// exports `sushi_kv_cache_io_*` C-ABI symbols.
pub const export_kv_cache_io: bool = units_enabled and isLocal(.kv_cache_io);

/// True when this compile unit calls expert I/O, streaming, planning, or TP via C-ABI `extern`
/// symbols (`sushi_expert_io_tp_*`) instead of compiling the 27 expert/TP impl files locally.
pub const call_expert_io_tp_extern: bool = units_enabled and !isLocal(.expert_io_tp);

/// True when this compile unit (`expert_io_tp.o` or a test binary keeping `expert_io_tp` local)
/// exports `sushi_expert_io_tp_*` C-ABI symbols.
pub const export_expert_io_tp: bool = units_enabled and isLocal(.expert_io_tp);

/// True when this compile unit calls Media / Vision / VisionQueue via C-ABI `extern` symbols
/// (`sushi_media_*`) instead of compiling `src/request_media.zig`, `src/vision.zig`, and
/// `src/vision_queue.zig` locally.
pub const call_media_extern: bool = units_enabled and !isLocal(.media);

/// True when this compile unit (`media.o` or a test binary keeping `media` local) exports Media C-ABI symbols.
pub const export_media: bool = units_enabled and isLocal(.media);

/// True when this compile unit calls HTTP inference API handlers in `server_api_infer.o` via
/// C-ABI `extern` symbols (`sushi_link_server_api_infer_entry`) instead of compiling them locally.
pub const call_server_api_infer_extern: bool = units_enabled and !isLocal(.server_api_infer);

/// True when this compile unit (`server_api_infer.o` or a test binary keeping it local) exports HTTP inference API C-ABI symbols.
pub const export_server_api_infer: bool = units_enabled and isLocal(.server_api_infer);

/// True when this compile unit calls HTTP admin/WebUI/diagnostic handlers in `server_api_admin.o`
/// via C-ABI `extern` symbols (`sushi_link_server_api_admin_entry`) instead of compiling them locally.
pub const call_server_api_admin_extern: bool = units_enabled and !isLocal(.server_api_admin);

/// True when this compile unit (`server_api_admin.o` or a test binary keeping it local) exports HTTP admin/WebUI API C-ABI symbols.
pub const export_server_api_admin: bool = units_enabled and isLocal(.server_api_admin);

/// True when this compile unit calls outbound HTTP/TLS, self-update, pack-update, or
/// loop-download hooks (`sushi_link_host_net_tls_entry`) in `host_net_tls.o` instead of
/// compiling `std.http.Client` / `std.crypto.tls` locally.
pub const call_host_net_tls_extern: bool = units_enabled and !isLocal(.host_net_tls);

/// True when this compile unit (`host_net_tls.o` or a test binary keeping it local) exports `sushi_host_net_tls_entry`.
pub const export_host_net_tls: bool = units_enabled and isLocal(.host_net_tls);

/// Alias for `call_host_net_tls_extern` kept for existing call sites.
pub const call_host_extern: bool = call_host_net_tls_extern;

/// True when this compile unit calls CLI/REPL/bench/downloads/launch/repack operations in
/// `host_cli_ops.o` via C-ABI `extern` symbols (`sushi_link_cli_ops_entry`) instead of
/// compiling them locally.
pub const call_cli_ops_extern: bool = units_enabled and !isLocal(.host_cli_ops);

/// True when this compile unit (`host_cli_ops.o` or a test binary keeping it local) exports `sushi_cli_ops_entry`.
pub const export_cli_ops: bool = units_enabled and isLocal(.host_cli_ops);

/// True when this compile unit calls MCP stdio/HTTP/board/worker operations in `mcp.o` via
/// C-ABI `extern` symbols (`sushi_link_mcp_entry`) instead of compiling `src/mcp/*` locally.
pub const call_mcp_extern: bool = units_enabled and !isLocal(.mcp);

/// True when this compile unit (`mcp.o` or a test binary keeping it local) exports `sushi_mcp_entry`.
pub const export_mcp: bool = units_enabled and isLocal(.mcp);

/// True when this compile unit calls pure-CPU `text_chat.o` via C-ABI `extern` symbols
/// (`sushi_text_chat_*`) instead of compiling `text/tokenizer*`, `template/*`, `chat.zig`,
/// `text/json_grammar*`, `tool_calls/*`, `reply*`, or `<arch>_chat.zig` bodies locally.
pub const call_text_chat_extern: bool = units_enabled and !isLocal(.text_chat);

/// True when this compile unit (`text_chat.o`) exports `sushi_text_chat_*` C-ABI symbols.
pub const export_text_chat: bool = units_enabled and current == .text_chat;

/// True when a test binary or `sushi-ubench` links precompiled `metallib_resolve_test.o`.
pub const call_metallib_extern: bool = optBool("unit_extern_metallib", false);
