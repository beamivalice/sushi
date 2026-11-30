// Test root — imports each domain's modules under comptime `domain_options.domain` gating so editing
// one domain only recompiles that domain's test binary while other domain binaries hit zig-cache.
// Run with: zig build test

// src/exl3 and src/encoder reach these through `mlx_host` (lazily analyzed only when referenced).
pub const mlx = @import("mlx.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const kld = @import("kld.zig");
pub const imatrix = @import("imatrix.zig");
pub const model_handle = @import("model_handle.zig");
pub const trunk = @import("trunk.zig");
// pub: the encoder's converters read the engine's model, loader and calibration capture.
pub const dsv41_model = @import("dsv41/dsv41_model.zig");
pub const dsv41_config = @import("dsv41/dsv41_config.zig");
pub const dsv41_source = @import("dsv41/dsv41_source.zig");
pub const dsv41_scope = @import("dsv41/dsv41_scope.zig");
pub const dsv41_kld_capture = @import("dsv41/kld_capture.zig");
pub const hy4_config = @import("hy4flash/hy4_config.zig");
pub const hy4_census = @import("hy4flash/hy4_census.zig");
pub const expert_io = @import("expert_io.zig");
pub const model = @import("model.zig");

const std = @import("std");
const registry = @import("arch/registry.zig");
const domain_name = @import("domain_options").domain;

fn want(comptime name: []const u8) bool {
    return domain_name.len == 0 or std.mem.eql(u8, domain_name, name);
}

comptime {
    _ = @import("test_rest.zig");
    _ = @import("test_note.zig");
}

test {
    // An arch lists its own test files; one the build left out (or belonging to another domain) is never read.
    inline for (comptime std.meta.tags(registry.Tag)) |tag| {
        const arch_name = @tagName(tag);
        const in_domain =
            (std.mem.eql(u8, arch_name, "dsv41") and want("deepseek")) or
            (std.mem.eql(u8, arch_name, "qwen4") and want("qwen")) or
            (std.mem.eql(u8, arch_name, "glm5") and want("glm")) or
            (std.mem.eql(u8, arch_name, "mimo2") and want("mimo")) or
            (std.mem.eql(u8, arch_name, "hy4flash") and want("hy4"));
        if (comptime in_domain) {
            inline for (registry.Tests(tag).tests) |file| _ = file;
        }
    }

    if (comptime want("cooler")) {
        _ = @import("cooler_contract_test.zig");
        _ = @import("cooler_late_test.zig");
        _ = @import("cooler_load_test.zig");
        _ = @import("cooler_manifest_test.zig");
        _ = @import("cooler_pool_test.zig");
        _ = @import("cooler_prefill_bill_test.zig");
        _ = @import("cooler_load_fault_test.zig");
        if (comptime @hasField(registry.Tag, "hy4flash")) {
            _ = @import("hy4flash/hy4_late_test.zig");
        }
    }

    if (comptime want("cooler-requests")) {
        _ = @import("cooler_requests_test.zig");
        _ = @import("cooler_requests_fault_test.zig");
        _ = @import("cooler_restore_test.zig");
        _ = @import("cooler_held_requests_test.zig");
        _ = @import("cooler_held_restore_test.zig");
    }

    if (comptime want("kernels")) {
        _ = @import("attn_kernels.zig");
        _ = @import("dflash_conv.zig");
        _ = @import("dflash_qmv.zig");
        _ = @import("expert_bf16_kernels.zig");
        _ = @import("fp8_block.zig");
        _ = @import("hc_kernels.zig");
        _ = @import("linear.zig");
        _ = @import("metal.zig");
        _ = @import("metal_mlx.zig");
        _ = @import("mlx.zig");
        _ = @import("mlx_kernel_keys.zig");
        _ = @import("mlx_pages.zig");
        _ = @import("mlx_util.zig");
        _ = @import("moe_gqmv.zig");
        _ = @import("moe_router.zig");
        _ = @import("moe_stream_compute.zig");
        _ = @import("mtp_dense_rows.zig");
        _ = @import("mtp_qmv.zig");
        _ = @import("nax_gate.zig");
        _ = @import("sampler_draw.zig");
        _ = @import("verify_moe.zig");
        _ = @import("verify_qmm.zig");
        _ = @import("tensor/core.zig");
        _ = @import("tensor/kernel.zig");
        _ = @import("tensor/pipeline_cache.zig");
        _ = @import("tensor/pipeline_registry.zig");
        _ = @import("tensor/route.zig");
        _ = @import("tensor/stock.zig");
    }

    if (comptime want("generate")) {
        _ = @import("arm_trial.zig");
        _ = @import("degenerate.zig");
        _ = @import("dflash.zig");
        _ = @import("dflash_round.zig");
        _ = @import("drafter_round.zig");
        _ = @import("forward_diag.zig");
        _ = @import("generate.zig");
        _ = @import("hc_prefill.zig");
        _ = @import("kv_cache.zig");
        _ = @import("kv_quant.zig");
        _ = @import("mtp.zig");
        _ = @import("mtp_plan.zig");
        _ = @import("mtp_policy.zig");
        _ = @import("mtp_round.zig");
        _ = @import("mtp_tick.zig");
        _ = @import("prefill_plan.zig");
        _ = @import("restore_dump.zig");
        _ = @import("row_store.zig");
        _ = @import("sampler.zig");
        _ = @import("scheduler.zig");
        _ = @import("slot_admission.zig");
        _ = @import("slot_outcome.zig");
        _ = @import("ssm_cache.zig");
        _ = @import("trunk_helpers_test.zig");
        _ = @import("trunk_stq.zig");
        _ = @import("trunk_test.zig");
    }

    if (comptime want("load")) {
        _ = @import("arch_host_stub.zig");
        _ = @import("bills_live_test.zig");
        _ = @import("cooler_side.zig");
        _ = @import("cooler_warm.zig");
        _ = @import("engram.zig");
        _ = @import("exl3_flat_layout_test.zig");
        _ = @import("expert_io.zig");
        _ = @import("expert_store.zig");
        _ = @import("expert_stream.zig");
        _ = @import("hidden_capture.zig");
        _ = @import("imatrix.zig");
        _ = @import("kld.zig");
        _ = @import("layer_weights.zig");
        _ = @import("model_discovery.zig");
        _ = @import("model_load.zig");
        _ = @import("model_registry.zig");
        _ = @import("model_test.zig");
        _ = @import("owned_weights.zig");
        _ = @import("pack_index.zig");
        _ = @import("repack_stamp_test.zig");
        _ = @import("transient_peak.zig");
        _ = @import("vision_common.zig");
        _ = @import("arch/admission.zig");
        _ = @import("arch/arch_state.zig");
        _ = @import("arch/config.zig");
        _ = @import("arch/cooler_pipelines.zig");
        _ = @import("arch/drafter.zig");
        _ = @import("arch/handle.zig");
        _ = @import("arch/life.zig");
        _ = @import("arch/load.zig");
        _ = @import("arch/media.zig");
        _ = @import("arch/offline.zig");
        _ = @import("arch/prefix.zig");
        _ = @import("arch/registry_test.zig");
        _ = @import("arch/sched.zig");
        _ = @import("arch/spec.zig");
    }

    if (comptime want("server")) {
        _ = @import("anthropic.zig");
        _ = @import("bench.zig");
        _ = @import("byte_budget.zig");
        _ = @import("cli.zig");
        _ = @import("completions.zig");
        _ = @import("downloads.zig");
        _ = @import("generation_stream.zig");
        _ = @import("http_conn.zig");
        _ = @import("http_head.zig");
        _ = @import("launch.zig");
        _ = @import("main.zig");
        _ = @import("metrics.zig");
        _ = @import("model_settings.zig");
        _ = @import("models_api.zig");
        _ = @import("request_media.zig");
        _ = @import("request_policy.zig");
        _ = @import("responses.zig");
        _ = @import("responses_api.zig");
        _ = @import("server.zig");
        _ = @import("server_test.zig");
        _ = @import("settings_api.zig");
        _ = @import("sleep_inhibit.zig");
        _ = @import("status.zig");
        _ = @import("version.zig");
        _ = @import("vision_queue.zig");
    }

    if (comptime want("prefix-cache")) {
        _ = @import("disk_placement.zig");
        _ = @import("kv_disk_fs.zig");
        _ = @import("kv_disk_index_test.zig");
        _ = @import("kv_disk_persist_test.zig");
        _ = @import("kv_disk_restore_test.zig");
        _ = @import("live_points.zig");
        _ = @import("prefix_cache.zig");
        _ = @import("prefix_cache_admin.zig");
        _ = @import("prefix_cache_commit_test.zig");
        _ = @import("prefix_cache_evict_test.zig");
        _ = @import("prefix_cache_index_test.zig");
        _ = @import("prefix_vfs_tensors_test.zig");
        _ = @import("safetensors.zig");
        if (comptime @hasField(registry.Tag, "dsv41")) {
            _ = @import("dsv41/dsv41_prefix_cache_test.zig");
        }
        if (comptime @hasField(registry.Tag, "glm5")) {
            _ = @import("glm5/glm5_prefix_cache_test.zig");
        }
        if (comptime @hasField(registry.Tag, "qwen4")) {
            _ = @import("qwen4/qwen4_disk_qsa.zig");
            _ = @import("qwen4/qwen4_prefix_cache_test.zig");
        }
    }
}
