//! Pure-leaf process-wide vtable registry cells owned by `shared_cells.o` (`.shared_cells`).
//!
//! Imports ONLY `std`, `shared_cell.zig`, and `arch/meta.zig` — ZERO tensor, model, chat,
//! prefix, or concrete architecture modules — so `shared_cells.o` stays minimal while `sushi`,
//! `bento` (`sushi_unit = .link`), and `libsushi_engine.dylib` all share a single process-wide
//! registry for `ArchVTable` and `PrefixVTable`.
const std = @import("std");
const shared_cell = @import("../shared_cell.zig");
const meta = @import("meta.zig");

/// Fixed-capacity raw vtable pointer list populated by `sushi_arch_*_vtable_register_raw`.
pub const RawSlots = struct {
    /// 0 = empty, 1 = writing, 2 = published.
    state: std.atomic.Value(u8) = .init(0),
    ptrs: [meta.enabled.len]*const anyopaque = undefined,
    len: usize = 0,

    pub fn publish(self: *RawSlots, ptrs: [*]const *const anyopaque, len: usize) void {
        while (true) {
            const cur = self.state.load(.acquire);
            if (cur == 2) return;
            if (cur == 0) {
                if (self.state.cmpxchgWeak(0, 1, .acq_rel, .acquire) == null) {
                    const n = @min(len, self.ptrs.len);
                    for (0..n) |i| self.ptrs[i] = ptrs[i];
                    self.len = n;
                    self.state.store(2, .release);
                    return;
                }
            }
            std.atomic.spinLoopHint();
        }
    }
};

/// Type-erased prefix vtable registry stored in `shared_cells.o` so `kv_cache_io.o` and
/// `arch/prefix_vtable.zig` never import `arch/vtable.zig`.
pub const PrefixTableRaw = struct {
    /// 0 = uninitialized, 1 = registering, 2 = ready.
    init_state: std.atomic.Value(u8) = .init(0),
    entries: [meta.enabled.len]?*const anyopaque = @splat(null),
    aux: ?*const anyopaque = null,
    disk: ?*const anyopaque = null,
};

pub const arch_raw_cell = shared_cell.SharedOwned(.shared_cells, RawSlots, "arch_vtable_raw_registry", .{});
pub const prefix_raw_cell = shared_cell.SharedOwned(.shared_cells, RawSlots, "arch_prefix_vtable_raw_registry", .{});

/// Process-wide pointer to the lazily initialized `arch/vtable.zig:Table` singleton.
pub const arch_table_ptr_cell = shared_cell.SharedOwned(.shared_cells, std.atomic.Value(?*anyopaque), "arch_vtable_table_ptr", .init(null));

/// Process-wide prefix vtable registry populated by `arch/prefix_vtable.zig` or `arch/vtable.zig`.
pub const prefix_table_cell = shared_cell.SharedOwned(.shared_cells, PrefixTableRaw, "arch_prefix_vtable_registry", .{});

fn registerArchRawC(ptrs: [*]const *const anyopaque, len: usize) callconv(.c) void {
    arch_raw_cell.get().publish(ptrs, len);
}

fn registerPrefixRawC(ptrs: [*]const *const anyopaque, len: usize) callconv(.c) void {
    prefix_raw_cell.get().publish(ptrs, len);
}

comptime {
    if (shared_cell.isUnitOwner(.shared_cells)) {
        @export(&registerArchRawC, .{ .name = "sushi_arch_vtable_register_raw", .visibility = .hidden });
        @export(&registerPrefixRawC, .{ .name = "sushi_arch_prefix_vtable_register_raw", .visibility = .hidden });
    }
}

pub fn keepRegisterRaw() void {
    if (shared_cell.isUnitOwner(.shared_cells)) {
        std.mem.doNotOptimizeAway(&registerArchRawC);
        std.mem.doNotOptimizeAway(&registerPrefixRawC);
    }
}
