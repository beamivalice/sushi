//! Shared comptime wiring helper for `-Dunits=true` test roots (`src/tests*.zig`).
//!
//! Ensures every test binary linking precompiled `*_test.o` units exports the exact
//! `.host`-owned cells plus any inline-tested local domain's C-ABI exports (such as Cooler in
//! `test-kernels`, Engram in `test-load`, Media in `test-server`, and `kv_cache_io` /
//! `expert_io_tp` while kept local in test binaries) without duplicating exports for linked
//! `*_test.o` units.
const std = @import("std");
const unit_split = @import("unit_split.zig");

fn hostNoteActivity() callconv(.c) void {
    @import("server_state.zig").shared().gauge_sampler.noteActivity();
}

fn hostLoopCloseBound(
    alloc_ptr: *const std.mem.Allocator,
    lm: *@import("model_registry.zig").LoadedModel,
    tok: *const @import("text_chat.zig").tokenizer.Tokenizer,
    prompt_ptr: [*]const u32,
    prompt_len: usize,
    enable_thinking: bool,
    out: *@import("text_chat.zig").decode_constraints.ThinkBound,
) callconv(.c) bool {
    const b = @import("request_arm.zig").loopCloseBound(alloc_ptr.*, lm.handle != null, lm.chat_config, tok, prompt_ptr[0..prompt_len], enable_thinking) orelse return false;
    out.* = b;
    return true;
}

/// Exports `.host`-owned cells and any local domain C-ABI providers required by linked `*_test.o`
/// objects. No-op under `-Dunits=false`.
pub fn exportGpuTestHost() void {
    comptime {
        if (!unit_split.units_enabled) return;
        const host_cells = .{
            @import("server_state.zig").state_cell,
            @import("server_state.zig").refusal_tls,
            @import("metrics.zig").state_cell,
            @import("metrics_history.zig").process_cell,
            @import("model_discovery.zig").stub_meta_cache_cell,
            @import("mcp_types.zig").thinking_watchdog_cell,
        };
        for (host_cells) |Cell| _ = &Cell.keep;
        @export(&hostNoteActivity, .{ .name = "sushi_host_note_activity", .visibility = .hidden });
        @export(&hostLoopCloseBound, .{ .name = "sushi_host_loop_close_bound", .visibility = .hidden });
        if (unit_split.export_cooler) {
            _ = @import("cooler_unit.zig");
        }
        if (unit_split.export_engram) {
            @import("engram_exports.zig").exportAll();
            if (@import("build_options").test_seams) {
                _ = &@import("engram.zig").Prefetch.starts_for_test_cell.keep;
                _ = &@import("engram_store_types.zig").test_state_cell.keep;
            }
        }
        if (unit_split.export_media) {
            const media_state = @import("media_state.zig");
            _ = &media_state.state_cell.keep;
            @import("media_exports.zig").exportAll();
        }
        if (unit_split.export_kv_cache_io) {
            for (@import("kv_cache_io_cells.zig").cells) |Cell| _ = &Cell.keep;
            @import("kv_cache_io_exports.zig").exportAll();
        }
        if (unit_split.export_expert_io_tp) {
            for (@import("expert_io_tp_cells.zig").cells) |Cell| _ = &Cell.keep;
            @import("expert_io_tp_exports.zig").exportAll();
        }
        if (unit_split.export_scheduler) {
            const scheduler_cells = .{
                @import("adaptive_config.zig").active_profiles_cell,
                @import("adaptive_serving.zig").current_cell,
                @import("scheduler/control_plane.zig").state_cell,
                @import("scheduler/prefill_driver.zig").state_cell,
                @import("prefill_plan.zig").state_cell,
                @import("sleep_inhibit.zig").state_cell,
                @import("spec_stats.zig").state_cell,
                @import("spec_types.zig").state_cell,
                @import("mtp_group_planner.zig").state_cell,
                @import("mtp_policy.zig").state_cell,
                @import("mtp_round.zig").state_cell,
            };
            for (scheduler_cells) |Cell| _ = &Cell.keep;
            @import("scheduler_exports.zig").exportAll();
        }
        if (unit_split.export_model_load_billing) {
            @import("model_load_billing_exports.zig").exportAll();
        }
        if (unit_split.export_trunk_kld) {
            @import("trunk_kld_exports.zig").exportAll();
        }
    }
}

/// Bridges `sushi_link_*_entry` symbols for test binaries (`test-server`, `test-server-cli`)
/// that link `host_net_tls_test.o`, `host_cli_ops_test.o`, `mcp_test.o`,
/// `server_api_infer_test.o`, or `server_api_admin_test.o`.
pub fn exportServerTestBridge() void {
    comptime {
        if (!unit_split.units_enabled) return;
        const unit_call = @import("unit_call.zig");
        if (unit_split.export_host_net_tls) @import("host_net_tls_exports.zig").exportAll();
        if (unit_split.export_cli_ops) @import("cli_ops_exports.zig").exportAll();
        if (unit_split.export_mcp) @import("mcp_exports.zig").exportAll();
        if (unit_split.export_server_api_infer) @import("server_api_infer_exports.zig").exportAll();
        if (unit_split.export_server_api_admin) @import("server_api_admin_exports.zig").exportAll();

        const Bridge = struct {
            extern fn sushi_host_net_tls_entry(idx: u32) callconv(.c) ?unit_call.Entry;
            extern fn sushi_server_api_infer_entry(idx: u32) callconv(.c) ?unit_call.Entry;
            extern fn sushi_server_api_admin_entry(idx: u32) callconv(.c) ?unit_call.Entry;
            extern fn sushi_cli_ops_entry(idx: u32) callconv(.c) ?unit_call.Entry;
            extern fn sushi_mcp_entry(idx: u32) callconv(.c) ?unit_call.Entry;
            fn hostNetTls(idx: u32) callconv(.c) ?unit_call.Entry {
                return sushi_host_net_tls_entry(idx);
            }
            fn serverApiInfer(idx: u32) callconv(.c) ?unit_call.Entry {
                return sushi_server_api_infer_entry(idx);
            }
            fn serverApiAdmin(idx: u32) callconv(.c) ?unit_call.Entry {
                return sushi_server_api_admin_entry(idx);
            }
            fn cliOps(idx: u32) callconv(.c) ?unit_call.Entry {
                return sushi_cli_ops_entry(idx);
            }
            fn mcp(idx: u32) callconv(.c) ?unit_call.Entry {
                return sushi_mcp_entry(idx);
            }
        };
        @export(&Bridge.hostNetTls, .{ .name = "sushi_link_host_net_tls_entry", .visibility = .hidden });
        @export(&Bridge.serverApiInfer, .{ .name = "sushi_link_server_api_infer_entry", .visibility = .hidden });
        @export(&Bridge.serverApiAdmin, .{ .name = "sushi_link_server_api_admin_entry", .visibility = .hidden });
        @export(&Bridge.cliOps, .{ .name = "sushi_link_cli_ops_entry", .visibility = .hidden });
        @export(&Bridge.mcp, .{ .name = "sushi_link_mcp_entry", .visibility = .hidden });
    }
}

/// Lightweight host export for `test-host-*` roots that link `text_chat_test.o` /
/// `metallib_resolve_test.o` (and optionally `shared_cells_test.o`).
pub fn exportCpuTestHost() void {
    comptime {
        if (!unit_split.units_enabled) return;
        if (unit_split.isLocal(.shared_cells)) {
            const err_name = @import("err_name.zig");
            const arch_vtable_cell = @import("arch/vtable_cell.zig");
            const local_cells = .{
                err_name.last_tls,
                @import("log.zig").state_cell,
                @import("sushi_device").state_cell,
                @import("io_util.zig").call_id_seq_cell,
                @import("cache_stats.zig").state_cell,
                arch_vtable_cell.arch_raw_cell,
                arch_vtable_cell.prefix_raw_cell,
                arch_vtable_cell.arch_table_ptr_cell,
                arch_vtable_cell.prefix_table_cell,
            } ++ @import("runtime_cells.zig").cells ++ @import("kernel_cells.zig").cells ++
                (if (@import("build_options").test_seams) .{
                    @import("test_seam_cells.zig").state_cell,
                    @import("test_seam_cells.zig").on_started_tls,
                } else .{});
            for (local_cells) |Cell| _ = &Cell.keep;
            if (@import("build_options").test_seams) @import("test_seam_cells.zig").exportTrellisPolicySeams();
            _ = &arch_vtable_cell.keepRegisterRaw;
            err_name.exportLookup();
            _ = &err_name.keepLookup;
        }
    }
}
