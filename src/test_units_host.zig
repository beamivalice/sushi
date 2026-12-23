//! Shared comptime wiring helper for `-Dunits=true` test roots (`src/tests*.zig`).
//!
//! Ensures every test binary linking precompiled `*_test.o` units exports the exact
//! `.host`-owned `shared_all` cells (plus any inline-tested local domain's C-ABI exports
//! such as Cooler in `test-kernels`, Engram in `test-load`, or Media in `test-server`)
//! without duplicating exports for units linked as `*_test.o`.
const unit_split = @import("unit_split.zig");

/// Exports `.host`-owned `shared_all` cells and any local domain C-ABI providers required by
/// linked `*_test.o` objects. No-op under `-Dunits=false`.
pub fn exportGpuTestHost() void {
    comptime {
        if (!unit_split.units_enabled) return;
        _ = &@import("shared_all.zig").keep;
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
    }
}

/// Lightweight host export for `test-host-*` roots that link `text_chat_test.o` /
/// `metallib_resolve_test.o` (and optionally `shared_cells_test.o`).
pub fn exportCpuTestHost() void {
    comptime {
        if (!unit_split.units_enabled) return;
        _ = &@import("arch/vtable.zig").keepRegisterRaw;
        if (unit_split.isLocal(.shared_cells)) {
            const err_name = @import("err_name.zig");
            const local_cells = .{
                err_name.last_tls,
                @import("log.zig").state_cell,
                @import("sushi_device").state_cell,
                @import("io_util.zig").call_id_seq_cell,
                @import("cache_stats.zig").state_cell,
            };
            for (local_cells) |Cell| _ = &Cell.keep;
            err_name.exportLookup();
            _ = &err_name.keepLookup;
        }
    }
}
