//! Thin link root for `libsushi_engine.dylib` under `-Dunits=true`.
//!
//! Shares the exact same `host_http.o`, `cooler.o`, `trellis.o`, and selected guest arch `.o` units
//! (`qwen4.o`, `dsv41.o`) with `sushi`, while exporting ONLY `_sushi_engine_v1`
//! as the dylib's public ABI (all internal cross-unit and C/ObjC symbols have hidden visibility).
pub const sushi_unit = .link;

const build_options = @import("build_options");
const version_options = @import("version_options");
const unit_call = @import("unit_call.zig");

/// `libsushi_engine.dylib` runs embedded with no HTTP listener, outbound TLS/updater, CLI ops,
/// or MCP server and omits `host_net_tls.o` / `server_api_infer.o` / `server_api_admin.o` /
/// `host_cli_ops.o` / `mcp.o` / `webui_assets`.
fn linkHostNetTlsEntry(_: u32) callconv(.c) ?unit_call.Entry {
    return null;
}

fn linkServerApiInferEntry(_: u32) callconv(.c) ?unit_call.Entry {
    return null;
}

fn linkServerApiAdminEntry(_: u32) callconv(.c) ?unit_call.Entry {
    return null;
}

fn linkCliOpsEntry(_: u32) callconv(.c) ?unit_call.Entry {
    return null;
}

fn linkMcpEntry(_: u32) callconv(.c) ?unit_call.Entry {
    return null;
}

comptime {
    @import("engine_digest_root.zig").exportRoot(@This(), version_options.git_sha);
    @import("version_abi.zig").exportProvider(version_options);
    @import("arch/units_link.zig").exportFor(build_options.archs);
    @export(&linkHostNetTlsEntry, .{ .name = "sushi_link_host_net_tls_entry", .visibility = .hidden });
    @export(&linkServerApiInferEntry, .{ .name = "sushi_link_server_api_infer_entry", .visibility = .hidden });
    @export(&linkServerApiAdminEntry, .{ .name = "sushi_link_server_api_admin_entry", .visibility = .hidden });
    @export(&linkCliOpsEntry, .{ .name = "sushi_link_cli_ops_entry", .visibility = .hidden });
    @export(&linkMcpEntry, .{ .name = "sushi_link_mcp_entry", .visibility = .hidden });
}
