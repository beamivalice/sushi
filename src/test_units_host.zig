//! Shared comptime wiring helper for `-Dunits=true` test roots (`src/tests*.zig`).
//!
//! Ensures every test binary linking precompiled `*_test.o` units exports the exact
//! `.host`-owned cells plus any inline-tested local domain's C-ABI exports (such as Cooler in
//! `test-kernels`, Engram in `test-load`, Media in `test-server`, and `kv_cache_io` /
//! `expert_io_tp` while kept local in test binaries) without duplicating exports for linked
//! `*_test.o` units.
const unit_split = @import("unit_split.zig");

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
            } ++ @import("runtime_cells.zig").cells ++ @import("kernel_cells.zig").cells;
            for (local_cells) |Cell| _ = &Cell.keep;
            _ = &arch_vtable_cell.keepRegisterRaw;
            err_name.exportLookup();
            _ = &err_name.keepLookup;
        }
    }
}
