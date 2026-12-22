//! Thin host module for `bento` under `-Dunits=true`.
//!
//! Owns `shared_all` cells (since `bento_main.zig` has no `sushi_unit`), re-exports the minimal
//! Cooler/arch/manifest surface `bento_main.zig` needs, and wires `arch/units_link` for
//! `qwen4` + `dsv41` so `bento` links the exact same `{cooler, exl3, qwen4, dsv41, bento}.o`
//! units compiled for `sushi` with zero second compilation.
const build_options = @import("build_options");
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
pub const shared_all = @import("shared_all.zig");
pub const bento_cli = @import("bento_abi.zig").cli;

const UnitEntry = unit_call.Entry;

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
            @export(&bentoStep5Entry, .{ .name = "sushi_bento_link_step5_entry", .visibility = .hidden });
            @export(&bentoMistral5Entry, .{ .name = "sushi_bento_link_mistral5_entry", .visibility = .hidden });
        }
    }
};
