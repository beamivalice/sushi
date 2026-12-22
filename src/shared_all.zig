//! Process-wide `Shared` / `SharedThreadLocal` cell registry owned by the linking host unit.
//!
//! Call `keep()` from the owner unit's startup/comptime root so `ReleaseFast` and Mach-O
//! dead-stripping never discard cells that only consumer `.o` units (`cooler.o`, `exl3.o`,
//! per-arch `.o`, `bento.o`) call.
const shared_cell = @import("shared_cell.zig");
const err_name = @import("err_name.zig");
const log = @import("log.zig");
const device = @import("sushi_device");
const wired_pin = @import("wired_pin.zig");
const fill_marks = @import("fill_marks.zig");
const chip = @import("chip.zig");
const io_util = @import("io_util.zig");
const pipeline_manifest = @import("pipeline_manifest.zig");
const mlx = @import("tensor.zig");
const plan_api = @import("tensor/plan/plan_api.zig");
const arena_host = @import("tensor/plan/arena_host.zig");
const kv_offload_types = @import("kv_offload/types.zig");
const arch_chat_vtable = @import("arch/chat_vtable.zig");
const arch_vtable = @import("arch/vtable.zig");
const arch_flags = @import("arch/flags.zig");
const arch_handle = @import("arch/handle.zig");
const arch_cooler_pipelines = @import("arch/cooler_pipelines.zig");
const billing_ledger = @import("billing/ledger.zig");
const billing_policy = @import("billing/policy.zig");
const billing_machine = @import("billing/machine.zig");
const billing_ledger_plan = @import("billing/ledger_plan.zig");
const expert_stream_prepare = @import("expert_stream/prepare.zig");
const expert_stream_slabs = @import("expert_stream/slabs.zig");
const expert_stream = @import("expert_stream.zig");
const expert_io = @import("expert_io.zig");
const expert_plan = @import("expert_plan.zig");
const expert_stats = @import("expert_stats.zig");
const forward_refusal = @import("forward_refusal.zig");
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
const setting_source = @import("setting_source.zig");
const settings_resolve = @import("settings_resolve.zig");
const model_settings = @import("model_settings.zig");
const model_discovery = @import("model_discovery.zig");
const effort = @import("effort.zig");
const runtime_state = @import("runtime_state.zig");
const model = @import("model.zig");
const model_weights = @import("model_weights.zig");
const tp = @import("tp.zig");
const spec_decode_state = @import("spec/decode_state.zig");
const ssd_io_governor = @import("ssd_io_governor.zig");
const ssm_cache = @import("ssm_cache.zig");
const transient_peak = @import("transient_peak.zig");
const sampler_draw = @import("sampler_draw.zig");
const cache_stats = @import("cache_stats.zig");
const checkpoint_catalog = @import("checkpoint_catalog.zig");
const load_clock = @import("load_clock.zig");
const safetensors = @import("safetensors.zig");
const status = @import("status.zig");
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
const adaptive_config = @import("adaptive_config.zig");
const adaptive_serving = @import("adaptive_serving.zig");
const vision_common = @import("vision_common_types.zig");
const sleep_inhibit = @import("sleep_inhibit.zig");
const prefill_plan = @import("prefill_plan.zig");
const prefill_driver = @import("scheduler/prefill_driver.zig");
const request_media = @import("media_state.zig");
const chat = @import("chat.zig");
const disk_write_stats = @import("disk_write_stats.zig");
const spec_stats = @import("spec_stats.zig");
const metrics = @import("metrics.zig");
const generate = @import("generate.zig");
const mtp_group_planner = @import("mtp_group_planner.zig");
const mtp_policy = @import("mtp_policy.zig");
const mtp_round = @import("mtp_round.zig");
const reply_tags = @import("reply_tags.zig");
const tool_calls = @import("tool_calls.zig");
const control_plane = @import("scheduler/control_plane.zig");
const spec_types = @import("spec_types.zig");
const lookup_spec = @import("lookup_spec.zig");

pub const cells = .{
    err_name.last_tls,
    log.state_cell,
    device.state_cell,
    wired_pin.state_cell,
    fill_marks.state_cell,
    chip.state_cell,
    io_util.call_id_seq_cell,
    pipeline_manifest.state_cell,
    pipeline_manifest.active_pack_catalog_tls,
    mlx.op_count_cell,
    mlx.expected_refusal_tls,
    mlx.side_cache_enrolled_cell,
    plan_api.session_cell,
    arena_host.shared_tail_cell,
    kv_offload_types.slab_bytes_cell,
    arch_chat_vtable.table_cell,
    arch_vtable.table_cell,
    arch_flags.refusal_bufs_tls,
    arch_handle.state_cell,
    arch_cooler_pipelines.state_cell,
    billing_ledger.unseen_total_cell,
    billing_ledger.held_budget_total_cell,
    billing_policy.pricing_ablation_tls,
    billing_machine.state_cell,
    billing_ledger_plan.state_cell,
    expert_stream_prepare.active_fill_wait_hook_tls,
    expert_stream_slabs.state_cell,
    expert_stream.state_cell,
    expert_io.state_cell,
    expert_plan.state_cell,
    expert_stats.state_cell,
    forward_refusal.last_tls,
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
    setting_source.config_overrides_cell,
    settings_resolve.state_cell,
    model_settings.state_cell,
    model_discovery.stub_meta_cache_cell,
    effort.state_cell,
    runtime_state.state_cell,
    model.state_cell,
    model_weights.state_cell,
    tp.state_cell,
    tp.local_forward_tls,
    tp.jaccl.state_cell,
    spec_decode_state.tick_ubench_left_cell,
    ssd_io_governor.global_governor_cell,
    ssm_cache.member_gen_cell,
    transient_peak.state_cell,
    sampler_draw.ladder_cell,
    cache_stats.state_cell,
    checkpoint_catalog.state_cell,
    checkpoint_catalog.active_catalog_tls,
    load_clock.state_cell,
    safetensors.state_cell,
    status.state_cell,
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
    adaptive_config.active_profiles_cell,
    adaptive_serving.current_cell,
    vision_common.state_cell,
    sleep_inhibit.state_cell,
    prefill_plan.state_cell,
    prefill_driver.state_cell,
    request_media.state_cell,
    chat.state_cell,
    chat.refusal_tls,
    disk_write_stats.state_cell,
    spec_stats.state_cell,
    metrics.state_cell,
    generate.state_cell,
    mtp_group_planner.state_cell,
    mtp_policy.state_cell,
    mtp_round.state_cell,
    reply_tags.work_tls,
    tool_calls.tls_cell,
    control_plane.state_cell,
    spec_types.state_cell,
    lookup_spec.state_cell,
};

comptime {
    shared_cell.validateRegistry(cells);
    for (cells) |Cell| {
        _ = &Cell.keep;
    }
    err_name.exportLookup();
    _ = &err_name.keepLookup;
}

pub fn keep() void {
    shared_cell.keepAll(cells);
    err_name.keepLookup();
    arch_vtable.keepRegisterRaw();
    arch_chat_vtable.keepRegisterRaw();
}
