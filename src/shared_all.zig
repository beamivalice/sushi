//! Remaining process-wide `Shared` / `SharedThreadLocal` cell registry for arch-shared
//! runtime modules pending extraction into dedicated runtime `.o` units.
//!
//! Cross-cutting leaves (`log`, `err_name`, `device`, `chip`, `wired_pin`, `fill_marks`,
//! `io_util`, `kv_offload/types`, `billing/ledger`, `cache_stats`, `expert_stats`, `load_clock`,
//! `setting_source`, `ssd_io_governor`, `status`, `forward_refusal`) are owned by `shared_cells.o`
//! (`src/shared_cells_unit.zig`); Cooler cells by `cooler.o`; Engine/scheduler/chat cells by
//! `engine.o`; Media cells by `media.o`; Host-only cells by `host.o`.
const shared_cell = @import("shared_cell.zig");
const arch_chat_vtable = @import("arch/chat_vtable.zig");
const arch_vtable = @import("arch/vtable.zig");
const arch_flags = @import("arch/flags.zig");
const arch_handle = @import("arch/handle.zig");
const arch_cooler_pipelines = @import("arch/cooler_pipelines.zig");
const billing_policy = @import("billing/policy.zig");
const billing_machine = @import("billing/machine.zig");
const billing_ledger_plan = @import("billing/ledger_plan.zig");
const expert_stream_prepare = @import("expert_stream/prepare.zig");
const expert_stream_slabs = @import("expert_stream/slabs.zig");
const expert_stream = @import("expert_stream.zig");
const expert_io = @import("expert_io.zig");
const expert_plan = @import("expert_plan.zig");
const forward_diag = @import("forward_diag.zig");
const kv_cache = @import("kv_cache.zig");
const kv_disk_fs = @import("kv_disk_fs.zig");
const kv_disk_index = @import("kv_disk_index.zig");
const kv_disk_cache = @import("kv_disk_cache.zig");
const kv_disk_restore = @import("kv_disk_restore.zig");
const prefix_cache = @import("prefix_cache.zig");
const disk_placement = @import("disk_placement.zig");
const mtp_qmv = @import("mtp_qmv.zig");
const mtp_depth_bounds = @import("mtp_depth_bounds.zig");
const moe_gqmv = @import("moe_gqmv.zig");
const settings_resolve = @import("settings_resolve.zig");
const model_settings = @import("model_settings.zig");
const runtime_state = @import("runtime_state.zig");
const model = @import("model.zig");
const model_weights = @import("model_weights.zig");
const tp = @import("tp.zig");
const spec_decode_state = @import("spec/decode_state.zig");
const ssm_cache = @import("ssm_cache.zig");
const transient_peak = @import("transient_peak.zig");
const sampler_draw = @import("sampler_draw.zig");
const checkpoint_catalog = @import("checkpoint_catalog.zig");
const safetensors = @import("safetensors.zig");
const gpu_mem = @import("gpu_mem.zig");
const affine_int8_nax = @import("affine_int8_nax.zig");
const fp8_int8_nax = @import("fp8_int8_nax.zig");
const fp8_block = @import("fp8_block.zig");
const attn_kernels = @import("attn_kernels.zig");
const hc_kernels = @import("hc_kernels.zig");
const sparse_select = @import("sparse_select.zig");
const imatrix = @import("imatrix.zig");
const trunk = @import("trunk.zig");
const verify_moe = @import("verify_moe.zig");
const vision_common = @import("vision_common_types.zig");
const generate = @import("generate.zig");
const lookup_spec = @import("lookup_spec.zig");

pub const cells = .{
    arch_chat_vtable.table_cell,
    arch_vtable.table_cell,
    arch_flags.refusal_bufs_tls,
    arch_handle.state_cell,
    arch_cooler_pipelines.state_cell,
    billing_policy.pricing_ablation_tls,
    billing_machine.state_cell,
    billing_ledger_plan.state_cell,
    expert_stream_prepare.active_fill_wait_hook_tls,
    expert_stream_slabs.state_cell,
    expert_stream.state_cell,
    expert_io.state_cell,
    expert_plan.state_cell,
    forward_diag.state_cell,
    kv_cache.KVCache.kv_cap_buf_grows_cell,
    kv_disk_fs.delete_failures_cell,
    kv_disk_index.cut_write_failures_cell,
    kv_disk_cache.state_cell,
    kv_disk_restore.state_cell,
    prefix_cache.state_cell,
    disk_placement.state_cell,
    mtp_qmv.config_table_cell,
    mtp_depth_bounds.state_cell,
    moe_gqmv.state_cell,
    settings_resolve.state_cell,
    model_settings.state_cell,
    runtime_state.state_cell,
    model.state_cell,
    model_weights.state_cell,
    tp.state_cell,
    tp.local_forward_tls,
    tp.jaccl.state_cell,
    spec_decode_state.tick_ubench_left_cell,
    ssm_cache.member_gen_cell,
    transient_peak.state_cell,
    sampler_draw.ladder_cell,
    checkpoint_catalog.state_cell,
    checkpoint_catalog.active_catalog_tls,
    safetensors.state_cell,
    gpu_mem.state_cell,
    affine_int8_nax.state_cell,
    affine_int8_nax.swiglu_sig_tables_cell,
    fp8_int8_nax.state_cell,
    fp8_block.state_cell,
    attn_kernels.state_cell,
    hc_kernels.state_cell,
    sparse_select.state_cell,
    imatrix.state_cell,
    trunk.state_cell,
    verify_moe.state_cell,
    vision_common.state_cell,
    generate.state_cell,
    lookup_spec.state_cell,
};

comptime {
    shared_cell.validateRegistry(cells);
    for (cells) |Cell| {
        _ = &Cell.keep;
    }
}

pub fn keep() void {
    shared_cell.keepAll(cells);
    arch_vtable.keepRegisterRaw();
    arch_chat_vtable.keepRegisterRaw();
}
