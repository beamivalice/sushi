//! Thin linking executable root for `sushi` under `-Dunits=true`.
//!
//! `host.o`, `cooler.o`, `exl3.o`, and each selected architecture `.o` (`qwen4.o`, `dsv41.o`,
//! `mistral5.o`) compile in parallel as independent objects. This tiny root wires
//! per-build `-Darchs` registration (`sushi_arch_register_all`), `engine_digest`, and
//! `metallib_resolve`, then hands `argc`/`argv`/`envp` to `sushi_host_main`.
pub const sushi_unit = .link;

const std = @import("std");
const build_options = @import("build_options");
const version_options = @import("version_options");
const unit_call = @import("unit_call.zig");

// Keep frame-pointer unwinding active under `-Dstrip=true` (aarch64-macos ABI preserves x29).
pub const std_options: std.Options = .{
    .allow_stack_tracing = true,
};

extern fn sushi_host_net_tls_entry(idx: u32) callconv(.c) ?unit_call.Entry;
extern fn sushi_server_api_infer_entry(idx: u32) callconv(.c) ?unit_call.Entry;
extern fn sushi_server_api_admin_entry(idx: u32) callconv(.c) ?unit_call.Entry;
extern fn sushi_cli_ops_entry(idx: u32) callconv(.c) ?unit_call.Entry;
extern fn sushi_mcp_entry(idx: u32) callconv(.c) ?unit_call.Entry;

fn linkHostNetTlsEntry(idx: u32) callconv(.c) ?unit_call.Entry {
    return sushi_host_net_tls_entry(idx);
}

fn linkServerApiInferEntry(idx: u32) callconv(.c) ?unit_call.Entry {
    return sushi_server_api_infer_entry(idx);
}

fn linkServerApiAdminEntry(idx: u32) callconv(.c) ?unit_call.Entry {
    return sushi_server_api_admin_entry(idx);
}

fn linkCliOpsEntry(idx: u32) callconv(.c) ?unit_call.Entry {
    return sushi_cli_ops_entry(idx);
}

fn linkMcpEntry(idx: u32) callconv(.c) ?unit_call.Entry {
    return sushi_mcp_entry(idx);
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

extern fn sushi_host_main(argc: c_int, argv: [*]const [*:0]const u8, envp: [*:null]const ?[*:0]const u8) callconv(.c) u8;

pub fn main(init: std.process.Init.Minimal) u8 {
    const argv = init.args.vector;
    return sushi_host_main(@intCast(argv.len), argv.ptr, init.environ.block.slice.ptr);
}
