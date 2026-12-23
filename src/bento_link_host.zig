//! Thin host module for `bento` under `-Dunits=true`.
//!
//! Re-exports the minimal Cooler/arch/manifest surface `bento_main.zig` needs (all shared cells
//! live in `shared_cells.o`, `cooler.o`, `trellis.o`, `kv_cache_io.o`, and `expert_io_tp.o`),
//! and wires `arch/units_link` for `qwen4` + `dsv41` so `bento` links the exact same
//! `{shared_cells, cooler, trellis, kv_cache_io, expert_io_tp, qwen4, dsv41, bento}.o` units
//! compiled for `sushi` with zero second compilation.
const build_options = @import("build_options");
const std = @import("std");
pub const tensor = @import("tensor.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");

pub const timeline = @import("timeline_trace.zig");
pub const pipeline_manifest = @import("pipeline_manifest.zig");
pub const arch_config = @import("arch/config.zig");
pub const cli_error = @import("cli_error.zig");
pub const engine_digest_abi = @import("engine_digest_abi.zig");
pub const version_abi = @import("version_abi.zig");
pub const bento_cli = @import("bento_abi.zig").cli;

const UnitEntry = unit_call.Entry;
const mlb_kld_call = @import("mlb_kld_call.zig");
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const checkpoint_catalog = @import("checkpoint_catalog.zig");
const kv_quant_config = @import("kv_quant_config.zig");
const kld_abi = @import("kld_abi.zig");
const trunk = @import("trunk.zig");

/// Unreachable C-ABI stubs for `trunk_kld.o`'s `cmd_kld` / `kld_loadModel` -> `model_load_billing.o`
/// hooks (reachable only via `dsv41.o`'s `ArchVTable.offline`, which `bento` never invokes).
/// `bento_qwen4.o` runs `kld.loadModel` locally via `bento_unit_host_qwen4.zig`'s `kld_mlb_backend`
/// (`!split.is_bento`), while still sharing `Trunk.*`, `model_weights.*`, `CheckpointCatalog`, and
/// `imatrix` from `trunk_kld.o`.
const kld_mlb_stubs = struct {
    pub fn kld_parseBudgetFlag(_: mlb_kld_call.KldBudgetFlagKind, _: []const u8) anyerror!mlb_kld_call.KldBudgetParseResult {
        return error.EngineUnsupported;
    }
    pub fn kld_checkBudgetConflict(_: u64, _: u64) anyerror!u32 {
        return error.EngineUnsupported;
    }
    pub fn kld_prepareConfig(_: std.Io, _: std.mem.Allocator, _: *model_mod.ModelConfig, _: *const kld_abi.Options) anyerror!bool {
        return error.EngineUnsupported;
    }
    pub fn kld_resolveStreaming(_: std.Io, _: std.mem.Allocator, _: *model_mod.ModelConfig, _: ?*const checkpoint_catalog.CheckpointCatalog, _: *const kld_abi.Options) anyerror!mlb_kld_call.KldStreamingSummary {
        return error.EngineUnsupported;
    }
    pub fn kld_loadTrunkAndSetup(_: std.Io, _: std.mem.Allocator, _: []const u8, _: *model_mod.ModelConfig, _: ?*const checkpoint_catalog.CheckpointCatalog, _: kv_quant_config.KVQuantConfig, _: *model_weights.Weights, _: *trunk.Trunk) anyerror!void {
        return error.EngineUnsupported;
    }
    pub fn kld_wiredMarginRefusal(_: []u8) ?[]const u8 {
        return null;
    }
};

fn bentoStep5Entry(idx: u32) callconv(.c) ?UnitEntry {
    if (comptime @hasDecl(build_options, "link_bento_step5") and build_options.link_bento_step5) {
        return switch (idx) {
            0 => @extern(UnitEntry, .{ .name = "sushi_bento_step5_run" }),
            else => null,
        };
    }
    return null;
}

fn bentoMistral5Entry(idx: u32) callconv(.c) ?UnitEntry {
    if (comptime @hasDecl(build_options, "link_bento_mistral5") and build_options.link_bento_mistral5) {
        return switch (idx) {
            0 => @extern(UnitEntry, .{ .name = "sushi_bento_mistral5_convert" }),
            1 => @extern(UnitEntry, .{ .name = "sushi_bento_mistral5_repackVisionFast8" }),
            2 => @extern(UnitEntry, .{ .name = "sushi_bento_mistral5_packRange" }),
            3 => @extern(UnitEntry, .{ .name = "sushi_bento_mistral5_probeRun" }),
            4 => @extern(UnitEntry, .{ .name = "sushi_bento_mistral5_backfillTokens" }),
            else => null,
        };
    }
    return null;
}

pub const arch_registry_root = struct {
    pub fn exportAlways() void {
        @import("arch/units_link.zig").exportFor(&.{ "qwen4", "dsv41" });
        comptime {
            unit_call.verifySigs(mlb_kld_call.Sigs, kld_mlb_stubs);
            unit_call.exportAll("sushi_mlb_", kld_mlb_stubs);
            @export(&bentoStep5Entry, .{ .name = "sushi_bento_link_step5_entry", .visibility = .hidden });
            @export(&bentoMistral5Entry, .{ .name = "sushi_bento_link_mistral5_entry", .visibility = .hidden });
        }
    }
};
