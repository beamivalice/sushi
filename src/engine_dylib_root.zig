//! Thin link root for `libsushi_engine.dylib` under `-Dunits=true`.
//!
//! Shares the exact same `host.o`, `cooler.o`, `exl3.o`, and selected guest arch `.o` units
//! (`qwen4.o`, `dsv41.o`) with `sushi`, while exporting ONLY `_mlx_serve_engine_v1`
//! as the dylib's public ABI (all internal cross-unit and C/ObjC symbols have hidden visibility).
pub const sushi_unit = .link;

const build_options = @import("build_options");
const version_options = @import("version_options");
const unit_call = @import("unit_call.zig");

/// `libsushi_engine.dylib` runs embedded with no HTTP listener and omits `server_api.o` / `webui_assets`.
fn linkServerApiEntry(_: u32) callconv(.c) ?unit_call.Entry {
    return null;
}

comptime {
    @import("engine_digest_root.zig").exportRoot(@This(), version_options.git_sha);
    @import("version_abi.zig").exportProvider(version_options);
    @import("arch/units_link.zig").exportFor(build_options.archs);
    @export(&linkServerApiEntry, .{ .name = "sushi_link_server_api_entry", .visibility = .hidden });
}
