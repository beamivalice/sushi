//! Manifest-driven test domain, host bucket, EXL3 area, and test-plan scheduling.
//!
//! Unfiltered configures (`-Dtest-filter` unset) never scrape implementation `.zig` files:
//! each host bucket and MLX domain derives its file list solely from its own `src/tests*.zig`
//! root and `src/<arch>/arch_tests.zig` manifests, while compile-time `.filters` stay static
//! and runtime `SUSHI_TEST_SELECT` / `SUSHI_TEST_FILTER` handle exact prefix/substring selection
//! in `scripts/test_runner.zig`.
const std = @import("std");
const deps = @import("deps_check.zig");

/// Resource concurrency lane for `scripts/test_runner.zig`'s POSIX `flock` slot pool:
/// `.cpu` runs unthrottled (zero Metal/GPU usage), `.gpu` takes one GPU slot, and `.pso`
/// takes a PSO-compiler slot before a GPU slot (strict total order `pso < gpu`).
pub const Lane = enum { cpu, gpu, pso };

pub const TestProfile = enum { auto, @"32g", @"80g", @"200g", off };

pub const SlotCaps = struct { gpu: u32 = 0, pso: u32 = 0 };

pub const TestModel = enum { qwen4, mimo2, glm5, dsv41, hy4flash, step5, mistral5, exl3, enc };

/// Steps with `weight >= long_pole_min_weight` launch in Wave 1 at t=0 (before `lint_step` finishes), so their RSS
/// claim precedes fast/alone steps under `Maker.zig`'s shuffled graph and LIFO `memory_blocked_steps` stack.
/// Balanced across `<= 6` `.pso` and `<= 6` `.gpu` poles within the 72 GiB M5 Max tier so `--maxrss 80G` never starves either lane.
pub const long_pole_min_weight: u16 = 35;

/// The RSS a step that loads the Qwen cut declares: its measured peak is 10 GB.
pub const cut_run_gib: u64 = 12;
/// An alone step outside a cut domain: one test, its measured peak 1 GB.
pub const alone_run_gib: u64 = 2;
/// `test-host` run RSS (ungated so `zig build test-host` never pulls in `lint_step`).
pub const host_run_gib: u64 = 1;
pub const gib: u64 = 1 << 30;

/// An arch's `<arch>_bill.zig` is MLX-free and runs in the host tier; the bills test reaches each enabled arch's through the registry.
pub const arch_bill_suffix = "_bill";

/// Hy4-Flash's and Step-5's tiny GPU cells hold their bytes with f32 products off TF32.
const hy4_tf32_off: [2][]const u8 = .{ "MLX_ENABLE_TF32", "0" };
const step5_tf32_off: [2][]const u8 = .{ "MLX_ENABLE_TF32", "0" };

/// A single named test prefix in `src/<file>.zig`, used by `RunStep.tests` / `exclude_tests` to split a heavy test file.
pub const TestRef = struct { file: []const u8, name: []const u8 };

/// A test that runs in a dedicated process of its own (a step named `step`), left out of its file's sibling step:
/// what it proves holds only on a fresh process's Metal pipeline cache. New tests may instead carry `[alone]`
/// in their test name to get automatic subprocess isolation in `scripts/test_runner.zig`.
pub const AloneTest = struct {
    step: []const u8,
    domain: []const u8,
    file: []const u8,
    name: []const u8,
    holds_cut: ?bool = null,
    run_gib: ?u64 = null,
    lane: Lane = .pso,
    weight: ?u16 = null,
    env: ?[2][]const u8 = null,
};

pub const RunStep = struct {
    name: []const u8,
    files: []const []const u8 = &.{},
    rest: bool = false,
    tests: []const TestRef = &.{},
    exclude_tests: []const TestRef = &.{},
    group: ?[]const u8 = null,
    env: ?[2][]const u8 = null,
    again: bool = false,
    holds_cut: ?bool = null,
    run_gib: ?u64 = null,
    lane: ?Lane = null,
    weight: u16 = 10,
};

pub const TestDomain = struct {
    name: []const u8,
    root: []const u8,
    scoped_arch: ?[]const u8 = null,
    alias_group: ?[]const u8 = null,
    compile_gib: u64 = 6,
    run_gib: u64 = 4,
    cut: bool = false,
    metallib: bool = true,
    needs_version: bool = false,
    needs_webui: bool = false,
    needs_encoder: bool = false,
    env: ?[2][]const u8 = null,
    lane: Lane = .gpu,
    weight: u16 = 10,
    steps: []const RunStep = &.{},
};

pub const HostBucket = struct {
    name: []const u8,
    root: []const u8,
    has_arch_bills: bool = false,
    needs_version: bool = false,
    needs_webui: bool = false,
    needs_engine_deps: bool = true,
    compile_gib: u64 = 3,
};

pub const Exl3Bin = struct {
    area: []const u8,
    compile_gib: u64,
    run_gib: u64,
    cut: bool = false,
    metallib: bool = true,
    lane: Lane = .gpu,
    weight: u16 = 10,
    files: []const []const u8,
    steps: []const RunStep = &.{},
};

pub const PlannedStep = struct {
    name: []const u8,
    select: []const u8,
    env: ?[2][]const u8,
    holds_cut: ?bool = null,
    run_gib: ?u64 = null,
    group: ?[]const u8 = null,
    domain_group: ?[]const u8 = null,
    alias_group: ?[]const u8 = null,
    lane: Lane = .gpu,
    weight: u16 = 10,
};

pub const host_buckets = [_]HostBucket{
    .{ .name = "test-host-text", .root = "src/tests_host_text.zig", .needs_engine_deps = false, .compile_gib = 3 },
    .{ .name = "test-host-bills", .root = "src/tests_host_bills.zig", .has_arch_bills = true, .compile_gib = 6 },
    .{ .name = "test-host-core", .root = "src/tests_host_core.zig", .needs_version = true, .needs_webui = true, .compile_gib = 5 },
};

const cooler_load_fault_mlx_tests = [_]TestRef{
    .{ .file = "cooler_load_fault_test", .name = "cooler contract: a Cooler load failed at the first checked MLX call" },
};

const cooler_requests_fault_spec_tests = [_]TestRef{
    .{ .file = "cooler_requests_fault_test", .name = "cooler contract: speculative rows failed at any checked MLX call" },
    .{ .file = "cooler_requests_fault_test", .name = "cooler contract: a Cooler request failed at any of its checked MLX call" },
};

const kernels_affine_f16_tests = [_]TestRef{
    .{ .file = "tensor/route_test", .name = "engine affine FC full matrix matches MLX (f16," },
};
const kernels_affine_bf16_tests = [_]TestRef{
    .{ .file = "tensor/route_test", .name = "engine affine FC full matrix matches MLX (bf16," },
};
const kernels_affine_all_tests = kernels_affine_f16_tests ++ kernels_affine_bf16_tests;

pub const test_domains = [_]TestDomain{
    .{
        .name = "cooler",
        .root = "src/tests_cooler.zig",
        .cut = true,
        .compile_gib = 8,
        .lane = .pso,
        .steps = &.{
            .{ .name = "cooler-pool", .files = &.{"cooler_pool_test"}, .weight = 34 },
            .{ .name = "cooler-manifest", .files = &.{"cooler_manifest_test"}, .holds_cut = false, .run_gib = 4, .weight = 25 },
            .{ .name = "cooler-load-fault-mlx", .group = "cooler-load-fault", .files = &.{"cooler_load_fault_test"}, .tests = &cooler_load_fault_mlx_tests, .holds_cut = false, .run_gib = 5, .weight = 40 },
            .{ .name = "cooler-load-fault-pool", .group = "cooler-load-fault", .files = &.{"cooler_load_fault_test"}, .exclude_tests = &cooler_load_fault_mlx_tests, .holds_cut = false, .run_gib = 5, .weight = 34 },
            .{ .name = "cooler-load", .files = &.{ "cooler_contract_test", "cooler_load_test" }, .holds_cut = false, .run_gib = 4, .weight = 18 },
            .{ .name = "cooler-prefill-bill", .files = &.{"cooler_prefill_bill_test"}, .holds_cut = false, .run_gib = 2, .lane = .gpu, .weight = 2 },
        },
    },
    .{
        .name = "cooler-requests",
        .root = "src/tests_cooler_requests.zig",
        .alias_group = "test-cooler",
        .cut = true,
        .compile_gib = 8,
        .lane = .pso,
        .steps = &.{
            .{ .name = "cooler-held-requests", .files = &.{"cooler_held_requests_test"}, .weight = 24 },
            .{ .name = "cooler-held-restore", .files = &.{"cooler_held_restore_test"}, .weight = 30 },
            .{ .name = "cooler-requests-fault-spec", .group = "cooler-requests-fault", .files = &.{"cooler_requests_fault_test"}, .tests = &cooler_requests_fault_spec_tests, .holds_cut = false, .run_gib = 4, .weight = 14 },
            .{ .name = "cooler-requests-fault-rows", .group = "cooler-requests-fault", .files = &.{"cooler_requests_fault_test"}, .exclude_tests = &cooler_requests_fault_spec_tests, .holds_cut = false, .run_gib = 4, .weight = 10 },
            .{ .name = "cooler-requests", .files = &.{"cooler_requests_test"}, .holds_cut = false, .run_gib = 4, .weight = 20 },
            .{ .name = "cooler-restore", .files = &.{"cooler_restore_test"}, .holds_cut = false, .run_gib = 4, .weight = 16 },
        },
    },
    .{
        .name = "deepseek",
        .root = "src/tests_deepseek.zig",
        .scoped_arch = "dsv41",
        .compile_gib = 10,
        .run_gib = 9,
        .needs_encoder = true,
        .steps = &.{
            .{ .name = "test-dsv41-kv-offload", .files = &.{"dsv41/dsv41_offload_test"}, .holds_cut = false, .run_gib = 2, .lane = .gpu, .weight = 10 },
            .{ .name = "test-deepseek-generate", .group = "test-deepseek-generate", .files = &.{"dsv41/dsv41_generate_test"}, .run_gib = 3, .weight = 62 },
            .{ .name = "test-deepseek-generate-kld", .group = "test-deepseek-generate", .files = &.{"dsv41/kld_capture"}, .run_gib = 3, .weight = 33 },
            .{ .name = "test-deepseek-core-model", .group = "test-deepseek-core", .files = &.{ "dsv41/dsv41_model_test", "dsv41/dsv41_kernels_test", "dsv41/dsv41_vision" }, .run_gib = 9, .weight = 34 },
            .{ .name = "test-deepseek-core", .group = "test-deepseek-core", .rest = true, .run_gib = 3, .weight = 36 },
            .{ .name = "test-deepseek-stream", .files = &.{"dsv41/dsv41_stream"}, .run_gib = 3, .weight = 25 },
        },
    },
    .{
        .name = "qwen",
        .root = "src/tests_qwen.zig",
        .scoped_arch = "qwen4",
        .cut = true,
        .compile_gib = 7,
        .run_gib = 6,
        .steps = &.{
            .{ .name = "test-qwen-shared", .group = "test-qwen-core", .files = &.{ "qwen4/qwen4_shared", "qwen4/qwen4_hc", "qwen4/qwen4_hc_prefill_test", "qwen4/qwen4_trunk_stq_test" }, .holds_cut = false, .run_gib = 4, .weight = 34 },
            .{ .name = "test-qwen4-kv-offload", .files = &.{"qwen4/qwen4_offload_test"}, .holds_cut = false, .run_gib = 2, .lane = .gpu, .weight = 10 },
            .{ .name = "test-qwen-core", .group = "test-qwen-core", .rest = true, .weight = 38 },
            .{
                .name = "test-qwen-qsa",
                .files = &.{
                    "qwen4/qwen4_qsa",       "qwen4/qwen4_qsa_attn",  "qwen4/qwen4_qsa_gather", "qwen4/qwen4_qsa_select",
                    "qwen4/qwen4_qsa_state", "qwen4/qwen4_qsa_test",  "qwen4/qwen4_gdn",        "qwen4/gdn_decode",
                    "qwen4/qwen_vision",     "qwen4/qwen4_ssm_group",
                },
                .holds_cut = false,
                .run_gib = 4,
                .weight = 32,
            },
        },
    },
    .{
        .name = "glm",
        .root = "src/tests_glm.zig",
        .scoped_arch = "glm5",
        .compile_gib = 7,
        .run_gib = 3,
        .metallib = false,
        .steps = &.{
            .{ .name = "test-glm-capture", .files = &.{ "glm5/glm5_kld_capture", "glm5/glm5_regrow_test", "glm5/glm5_shared" }, .weight = 30 },
            .{ .name = "test-glm-attn", .group = "test-glm-core", .files = &.{ "glm5/glm5_attention", "glm5/glm5_dflash_ffn", "glm5/glm5_kda_prework", "glm5/glm5_kda_value_rows", "glm5/glm5_hc_prefill" }, .weight = 34 },
            .{ .name = "test-glm-core", .group = "test-glm-core", .rest = true, .weight = 42 },
        },
    },
    .{ .name = "mimo", .root = "src/tests_mimo.zig", .scoped_arch = "mimo2", .run_gib = 3, .metallib = false, .weight = 14 },
    .{
        .name = "hy4",
        .root = "src/tests_hy4.zig",
        .scoped_arch = "hy4flash",
        .compile_gib = 9,
        .run_gib = 3,
        .needs_encoder = true,
        .env = hy4_tf32_off,
        .steps = &.{
            .{ .name = "test-hy4-stq", .files = &.{ "hy4flash/hy4_stq_test", "hy4flash/hy4_layer_major", "hy4flash/hy4_oracle_test" }, .weight = 28 },
            .{ .name = "test-hy4-plan", .files = &.{ "hy4flash/hy4_plan_test", "hy4flash/hy4_plan_audit_test" }, .weight = 39 },
            .{ .name = "test-hy4-request", .files = &.{ "hy4flash/hy4_request_test", "hy4flash/hy4_ledger_test" }, .weight = 34 },
            .{ .name = "test-hy4-core", .rest = true, .weight = 20 },
        },
    },
    .{
        .name = "step5",
        .root = "src/tests_step5.zig",
        .scoped_arch = "step5",
        .compile_gib = 8,
        .run_gib = 3,
        .env = step5_tf32_off,
        .weight = 10,
        .steps = &.{
            .{ .name = "test-step5-kv-offload", .files = &.{"step5/step5_offload_test"}, .run_gib = 2, .lane = .gpu, .weight = 10 },
            .{ .name = "test-step5", .rest = true, .run_gib = 3, .weight = 10 },
        },
    },
    .{
        .name = "mistral5",
        .root = "src/tests_mistral5.zig",
        .scoped_arch = "mistral5",
        .compile_gib = 8,
        .run_gib = 3,
        .weight = 10,
        .steps = &.{
            .{ .name = "test-mistral5", .rest = true, .run_gib = 3, .weight = 10 },
        },
    },
    .{
        .name = "kernels",
        .root = "src/tests_kernels.zig",
        .run_gib = 4,
        .lane = .pso,
        .steps = &.{
            .{ .name = "test-kernels-stock", .files = &.{ "tensor/stock_test", "tensor/core_test" }, .run_gib = 4, .weight = 40 },
            .{ .name = "test-kernels-nax", .files = &.{ "affine_int8_nax", "fp8_int8_nax", "verify_moe", "verify_qmm", "nax_gate" }, .run_gib = 4, .weight = 35 },
            .{ .name = "test-kv-offload-gpu", .files = &.{"kv_offload_gpu_test"}, .run_gib = 2, .lane = .gpu, .weight = 10 },
            .{ .name = "test-kernels-core", .rest = true, .run_gib = 4, .weight = 30 },
            .{ .name = "test-kernels-affine-f16", .files = &.{"tensor/route_test"}, .tests = &kernels_affine_f16_tests, .run_gib = 2, .weight = 16 },
            .{ .name = "test-kernels-affine-bf16", .files = &.{"tensor/route_test"}, .tests = &kernels_affine_bf16_tests, .run_gib = 2, .weight = 25 },
            .{ .name = "test-kernels-route", .files = &.{"tensor/route_test"}, .exclude_tests = &kernels_affine_all_tests, .run_gib = 3, .weight = 22 },
        },
    },
    .{ .name = "generate", .root = "src/tests_generate.zig", .compile_gib = 10, .run_gib = 2, .weight = 14 },
    .{ .name = "load", .root = "src/tests.zig", .compile_gib = 10, .run_gib = 7, .weight = 24 },
    .{ .name = "server", .root = "src/tests_server.zig", .compile_gib = 12, .run_gib = 3, .weight = 32, .needs_version = true, .needs_webui = true },
    .{ .name = "prefix-cache", .root = "src/tests_prefix_cache.zig", .run_gib = 2, .weight = 24 },
};

pub const alone_tests = [_]AloneTest{
    .{ .step = "cooler-late-qwen-tinies", .domain = "cooler", .holds_cut = false, .run_gib = 2, .weight = 46, .file = "cooler_late_test", .name = "cooler contract: after a Cooler load's served warm, lengths, widest chunk, restore and bench compile no kernel, on the Qwen tinies" },
    .{ .step = "cooler-late-qwen-cut", .domain = "cooler", .weight = 16, .file = "cooler_late_test", .name = "cooler contract: after a Cooler load's served warm, lengths, widest chunk, restore and bench compile no kernel, on the Qwen cut" },
    .{ .step = "cooler-late-dsv41", .domain = "cooler", .holds_cut = false, .weight = 26, .file = "cooler_late_test", .name = "cooler contract: after a Cooler load's served warm, lengths, restore and bench compile no kernel, on DeepSeek" },
    .{ .step = "cooler-late-dsv41-group-dspark", .domain = "cooler-requests", .holds_cut = false, .weight = 14, .file = "cooler_requests_test", .name = "cooler contract: a warmed DeepSeek load runs grouped DSpark" },
    .{ .step = "cooler-late-hy4", .domain = "cooler", .holds_cut = false, .weight = 14, .file = "cooler_late_test", .name = "cooler contract: after a Cooler load's served warm, lengths, restore and bench compile no kernel, on Hy4" },
    .{ .step = "cooler-late-step5", .domain = "cooler", .holds_cut = false, .env = step5_tf32_off, .file = "cooler_late_test", .name = "cooler contract: after a Cooler load's served warm, lengths, restore and bench compile no kernel, on Step5" },
    .{ .step = "cooler-late-mistral5", .domain = "cooler", .holds_cut = false, .file = "cooler_late_test", .name = "cooler contract: after a Cooler load's served warm, lengths, restore and bench compile no kernel, on Mistral 5" },
    .{ .step = "cooler-late-lend", .domain = "cooler", .holds_cut = false, .weight = 14, .file = "cooler_late_test", .name = "cooler contract: after a Cooler load's warm, and after one" },
    .{ .step = "deepseek-late-new-row-count", .domain = "deepseek", .file = "dsv41/dsv41_kernels_test", .name = "dsv41 kernels: a new row count" },
    .{ .step = "deepseek-late-group-dspark-plans", .domain = "deepseek", .weight = 8, .file = "dsv41/dsv41_close_test", .name = "dsv41 plans: the pipelines made for grouped DSpark ticks" },
    .{ .step = "deepseek-late-stq", .domain = "deepseek", .weight = 12, .file = "dsv41/dsv41_generate_test", .name = "dsv41 engine: STQ load without drafter" },
    .{ .step = "deepseek-late-release-layout", .domain = "deepseek", .weight = 12, .file = "dsv41/dsv41_generate_test", .name = "dsv41 engine: the release's layout (FP8 trunk, MXFP4 experts) on Sushi Cooler with no drafter" },
    .{ .step = "deepseek-late-manifest", .domain = "deepseek", .weight = 2, .file = "dsv41/dsv41_pipelines", .name = "dsv41 pipelines: a load with no manifest writes one" },
    .{ .step = "hy4-late-bf16-served", .domain = "cooler", .holds_cut = false, .weight = 10, .env = hy4_tf32_off, .file = "hy4flash/hy4_late_test", .name = "hy4 late: after a Cooler load's served warm, a chunk's short last span and an image" },
    .{ .step = "hy4-late-stq-served", .domain = "cooler", .holds_cut = false, .weight = 16, .env = hy4_tf32_off, .file = "hy4flash/hy4_late_test", .name = "hy4 late: after a Cooler load's served warm, a chunk's short last span, an image splice" },
    .{ .step = "hy4-late-span-tail-warm", .domain = "cooler", .holds_cut = false, .weight = 4, .env = hy4_tf32_off, .file = "hy4flash/hy4_late_test", .name = "hy4 late: the kernel warm alone makes every pipeline" },
    .{ .step = "hy4-late-tower-bf16", .domain = "hy4", .weight = 14, .file = "hy4flash/hy4_vision_test", .name = "hy4 vision: a Cooler load's tower warms before the seal, so an image of any grid compiles nothing inside a request, at the release's widths, its matrices BF16" },
    .{ .step = "hy4-late-tower-affine", .domain = "hy4", .weight = 2, .file = "hy4flash/hy4_vision_test", .name = "hy4 vision: a Cooler load's tower warms before the seal, so an image of any grid compiles nothing inside a request, at the release's widths, its matrices affine 8" },
    .{ .step = "hy4-late-embed-gather", .domain = "hy4", .weight = 6, .file = "hy4flash/hy4_stq_test", .name = "hy4 stq: after warmKernels a GPU embedding gather" },
    .{ .step = "hy4-late-vision-image", .domain = "hy4", .weight = 2, .file = "hy4flash/hy4_vision_test", .name = "hy4 vision: after warmKernels an image prompt's prefill" },
    .{ .step = "step5-late-bf16-served", .domain = "cooler", .holds_cut = false, .run_gib = 5, .weight = 5, .env = step5_tf32_off, .file = "step5/step5_late_test", .name = "step5 late: after a Cooler load's served warm" },
    .{ .step = "qwen-late-gdn-captured-verify", .domain = "qwen", .holds_cut = false, .file = "qwen4/gdn_decode", .name = "gdn recur: on the engine before the seal a captured verify" },
    .{ .step = "qwen-late-gdn-final-state", .domain = "qwen", .holds_cut = false, .file = "qwen4/gdn_decode", .name = "gdn recur: on the engine before the seal a verify that keeps only" },
    .{ .step = "qwen-late-vision-tower", .domain = "qwen", .holds_cut = false, .weight = 2, .file = "qwen4/qwen_vision", .name = "qwen vision: a Cooler load's tower warms before the seal" },
    .{ .step = "qwen-late-qsa-split", .domain = "qwen", .holds_cut = false, .file = "qwen4/qwen4_qsa_select", .name = "qsa select on the engine before the seal makes the split" },
    .{ .step = "qwen-late-qsa-row-class", .domain = "qwen", .holds_cut = false, .file = "qwen4/qwen4_qsa_select", .name = "qsa select before the seal, at the one row class" },
    .{ .step = "kernels-late-f32-simd", .domain = "kernels", .file = "tensor/route_test", .name = "engine f32 matmul on the SIMD tiles:" },
    .{ .step = "kernels-late-bf16-nax", .domain = "kernels", .file = "tensor/route_test", .name = "engine bf16 matmul on the NAX tiles:" },
    .{ .step = "kernels-late-by-size", .domain = "kernels", .file = "tensor/route_test", .name = "engine kernels a request's lengths pick by size:" },
};

const exl3_experts_kernels_nax_tests = [_]TestRef{
    .{ .file = "expert_exl3_kernels_test", .name = "exl3 int8 nax parity matches f16 nax" },
    .{ .file = "expert_exl3_kernels_test", .name = "exl3 row32 i8 & bf16: parity across tail M=1..32" },
    .{ .file = "expert_exl3_kernels_test", .name = "exl3 row32 i8 & bf16: groups > 1 (4 and 8)" },
};

pub const exl3_test_bins = [_]Exl3Bin{
    .{
        .area = "experts",
        .compile_gib = 4,
        .run_gib = 6,
        .lane = .pso,
        .files = &.{ "expert_exl3_kernels_test", "expert_exl3", "rate_groups_test", "project_rows", "coop_rows2", "prefill_grid", "sorted_windows", "geometry_5120x2304_test" },
        .steps = &.{
            .{ .name = "test-exl3-experts-groups", .group = "test-exl3-experts-groups", .rest = true, .run_gib = 3, .weight = 20 },
            .{ .name = "test-exl3-experts-groups-rows", .group = "test-exl3-experts-groups", .files = &.{ "rate_groups_test", "project_rows" }, .run_gib = 6, .weight = 48 },
            .{ .name = "test-exl3-experts-kernels", .group = "test-exl3-experts-kernels", .files = &.{"expert_exl3_kernels_test"}, .exclude_tests = &exl3_experts_kernels_nax_tests, .run_gib = 4, .weight = 42 },
            .{ .name = "test-exl3-experts-kernels-nax", .group = "test-exl3-experts-kernels", .files = &.{"expert_exl3_kernels_test"}, .tests = &exl3_experts_kernels_nax_tests, .run_gib = 3, .weight = 24 },
        },
    },
    .{ .area = "trunk", .compile_gib = 2, .run_gib = 4, .cut = true, .weight = 26, .files = &.{ "linear", "trunk", "trunk_gemm" } },
    .{ .area = "format", .compile_gib = 2, .run_gib = 2, .metallib = false, .lane = .pso, .weight = 20, .files = &.{ "root", "policy", "kernel_source", "codebook_tables", "side_cache", "layout", "pack", "stq_bank" } },
};

pub fn resolveSlotCaps(
    profile: TestProfile,
    gpu_override: ?u32,
    pso_override: ?u32,
    targeted_single: bool,
) SlotCaps {
    const base: SlotCaps = switch (profile) {
        .auto => if (targeted_single) .{} else .{ .gpu = 12, .pso = 6 },
        .@"32g" => .{ .gpu = 4, .pso = 2 },
        .@"80g" => .{ .gpu = 12, .pso = 6 },
        .@"200g" => .{ .gpu = 20, .pso = 8 },
        .off => .{},
    };
    return .{
        .gpu = gpu_override orelse base.gpu,
        .pso = pso_override orelse base.pso,
    };
}

/// Passes resource-lane throttle args on argv (never in `test-plan.json`'s `env` array,
/// so `tests/lib/test_keys.py` step keys stay identical across profiles for `--continue`).
pub fn addLaneArgs(b: *std.Build, run: *std.Build.Step.Run, lane: Lane, caps: SlotCaps) void {
    if (caps.gpu == 0 and caps.pso == 0) return;
    run.addArg(b.fmt("--lane={t}", .{lane}));
    if (lane != .cpu) {
        if (caps.gpu > 0) run.addArg(b.fmt("--gpu-slots={d}", .{caps.gpu}));
        if (lane == .pso and caps.pso > 0) run.addArg(b.fmt("--pso-slots={d}", .{caps.pso}));
    }
}

pub fn domainScopedArch(global_archs: []const []const u8, scoped_arch: ?[]const u8) ?[]const u8 {
    if (global_archs.len != 0) return null;
    return scoped_arch;
}

/// An architecture folder under `src/` is canonically marked by `src/<folder>/arch.zig`
/// (matching `zig build arch-slice`), whereas shared folders (`kernels/`, `billing/`, `tp/`, etc.) have none.
pub fn isArchFolder(b: *std.Build, folder: []const u8) bool {
    if (folder.len == 0 or std.mem.indexOfScalar(u8, folder, '/') != null) return false;
    deps.buildRootHandle(b).access(b.graph.io, b.fmt("src/{s}/arch.zig", .{folder}), .{}) catch return false;
    return true;
}

pub fn archLeftOut(b: *std.Build, built_archs: []const []const u8, folder: []const u8) bool {
    if (built_archs.len == 0 or !isArchFolder(b, folder)) return false;
    for (built_archs) |a| if (std.mem.eql(u8, a, folder)) return false;
    return true;
}

pub fn testFolder(path: []const u8) []const u8 {
    return if (std.mem.lastIndexOfScalar(u8, path, '/')) |i| path[0..i] else "";
}

pub fn dotPrefix(b: *std.Build, path: []const u8) []const u8 {
    const dotted = std.mem.replaceOwned(u8, b.allocator, path, "/", ".") catch @panic("OOM");
    return b.fmt("{s}.", .{dotted});
}

/// Exact top-level test prefix (`<dotPrefix>test.`), preventing `model_load.` / `tp.` from matching
/// sibling subdirectory files (`model_load/settings.zig`, `tp/rpc.zig`, `tp/slice_plan.zig`).
pub fn testPrefix(b: *std.Build, path: []const u8) []const u8 {
    return b.fmt("{s}test.", .{dotPrefix(b, path)});
}

pub fn joinUserFilters(b: *std.Build, user: ?[]const []const u8) ?[]const u8 {
    const filters = user orelse return null;
    if (filters.len == 0) return null;
    var out: std.ArrayList(u8) = .empty;
    for (filters) |f| {
        if (f.len == 0) return null;
        out.print(b.allocator, "{s}\n", .{f}) catch @panic("OOM");
    }
    return out.items;
}

pub fn stepHolds(domain_steps: []const RunStep, step: RunStep, path: []const u8) bool {
    if (step.rest) {
        for (domain_steps) |other| {
            if (other.rest or other.again) continue;
            for (other.files) |f| if (std.mem.eql(u8, f, path)) return false;
        }
        return true;
    }
    if (step.files.len == 0) return true;
    for (step.files) |f| if (std.mem.eql(u8, f, path)) return true;
    return false;
}

/// The runner's reading of `SUSHI_TEST_SELECT` (scripts/test_runner.zig `isSelected`).
/// An empty `select` slice represents an unset `SUSHI_TEST_SELECT` (every test selected).
pub fn selects(select: []const u8, name: []const u8) bool {
    if (select.len == 0) return true;
    var kept = false;
    var it = std.mem.splitScalar(u8, select, '\n');
    while (it.next()) |line| {
        if (line.len == 0) continue;
        if (line[0] == '!') {
            if (std.mem.startsWith(u8, name, line[1..])) return false;
        } else if (line[0] == '*') {
            if (std.mem.indexOf(u8, name, line[1..]) != null) kept = true;
        } else if (std.mem.startsWith(u8, name, line)) kept = true;
    }
    return kept;
}

pub fn selectedByUser(user: []const []const u8, full: []const u8) bool {
    for (user) |f| if (std.mem.indexOf(u8, full, f) != null) return true;
    return false;
}

/// Appends `<folder>/<file>` for each `@import("<file>.zig"),` line of `pub const <decl> = .{ ... };` in an arch_tests.zig.
pub fn appendArchList(gpa: std.mem.Allocator, out: *std.ArrayList([]const u8), folder: []const u8, source: []const u8, decl: []const u8) !void {
    const open = try std.fmt.allocPrint(gpa, "pub const {s} = .{{", .{decl});
    var inside = false;
    var lines = std.mem.splitScalar(u8, source, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (!inside) {
            inside = std.mem.eql(u8, line, open);
            continue;
        }
        if (std.mem.eql(u8, line, "};")) return;
        if (line.len == 0 or std.mem.startsWith(u8, line, "//")) continue;
        const head = "@import(\"";
        const tail = ".zig\"),";
        if (!std.mem.startsWith(u8, line, head) or !std.mem.endsWith(u8, line, tail)) return error.UnreadableTestList;
        const file = line[head.len .. line.len - tail.len];
        if (std.mem.indexOfScalar(u8, file, '/') != null) return error.UnreadableTestList;
        try out.append(gpa, try std.fmt.allocPrint(gpa, "{s}/{s}", .{ folder, file }));
    }
    if (inside) return error.UnreadableTestList;
}

/// Parses `_ = @import("<path>.zig");` lines inside `test { ... }` of a `src/tests*.zig` root file
/// (including single-line `// arch:<name>` guarded imports).
pub fn parseTestRootImports(b: *std.Build, root_path: []const u8) []const []const u8 {
    b.dependOnFileContents(b.path(root_path));
    const source = deps.buildRootHandle(b).readFileAlloc(b.graph.io, root_path, b.allocator, .limited(1 << 20)) catch |e|
        std.debug.panic("{s}: {t}", .{ root_path, e });
    var paths: std.ArrayList([]const u8) = .empty;
    var in_test = false;
    var lines = std.mem.splitScalar(u8, source, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (!in_test) {
            if (std.mem.eql(u8, trimmed, "test {")) in_test = true;
            continue;
        }
        if (std.mem.eql(u8, trimmed, "}")) break;
        if (std.mem.startsWith(u8, trimmed, "//")) continue;
        const needle = "_ = @import(\"";
        const start = std.mem.indexOf(u8, line, needle) orelse continue;
        const after = line[start + needle.len ..];
        const end = std.mem.indexOf(u8, after, ".zig\");") orelse continue;
        paths.append(b.allocator, b.dupe(after[0..end])) catch @panic("OOM");
    }
    return paths.items;
}

fn containsStr(haystack: []const []const u8, needle: []const u8) bool {
    for (haystack) |item| if (std.mem.eql(u8, item, needle)) return true;
    return false;
}

/// Files owned by one host bucket (`src/`-relative without `.zig`), reading only the bucket root
/// and (for `has_arch_bills`) each present `src/<folder>/arch_tests.zig`.
pub fn hostBucketPaths(b: *std.Build, bucket: HostBucket, folders: []const []const u8, built_archs: []const []const u8) []const []const u8 {
    var paths: std.ArrayList([]const u8) = .empty;
    for (parseTestRootImports(b, bucket.root)) |p| {
        if (archLeftOut(b, built_archs, testFolder(p))) continue;
        paths.append(b.allocator, p) catch @panic("OOM");
    }
    if (bucket.has_arch_bills) {
        for (folders) |folder| {
            if (archLeftOut(b, built_archs, folder)) continue;
            const arch_zig = b.fmt("src/{s}/arch_tests.zig", .{folder});
            const arch_source = deps.buildRootHandle(b).readFileAlloc(b.graph.io, arch_zig, b.allocator, .limited(1 << 20)) catch |e| switch (e) {
                error.FileNotFound, error.NotDir => continue,
                else => std.debug.panic("{s}: {t}", .{ arch_zig, e }),
            };
            b.dependOnFileContents(b.path(arch_zig));
            appendArchList(b.allocator, &paths, folder, arch_source, "host_tests") catch |e|
                std.debug.panic("{s}: `pub const host_tests = .{{` takes one `@import(\"<file>.zig\"),` a line: {t}", .{ arch_zig, e });
        }
    }
    return paths.items;
}

pub fn allHostPaths(b: *std.Build, folders: []const []const u8) []const []const u8 {
    var paths: std.ArrayList([]const u8) = .empty;
    for (host_buckets) |bucket| {
        for (hostBucketPaths(b, bucket, folders, &.{})) |path| {
            if (containsStr(paths.items, path))
                std.debug.panic("host test file src/{s}.zig is listed in multiple host_buckets roots (including {s})", .{ path, bucket.root });
            paths.append(b.allocator, path) catch @panic("OOM");
        }
    }
    return paths.items;
}

/// Compile-time `.filters` and runtime `SUSHI_TEST_SELECT` for one host bucket.
pub const HostSelection = struct {
    filters: []const []const u8,
    select: []const u8,
};

pub fn buildHostSelection(b: *std.Build, bucket: HostBucket, paths: []const []const u8) HostSelection {
    var filters: std.ArrayList([]const u8) = .empty;
    var select_buf: std.ArrayList(u8) = .empty;
    for (paths) |p| {
        const tpfx = testPrefix(b, p);
        filters.append(b.allocator, tpfx) catch @panic("OOM");
        select_buf.print(b.allocator, "{s}\n", .{tpfx}) catch @panic("OOM");
    }
    if (bucket.has_arch_bills) {
        filters.append(b.allocator, arch_bill_suffix ++ ".test.") catch @panic("OOM");
        select_buf.print(b.allocator, "*{s}.test.\n", .{arch_bill_suffix}) catch @panic("OOM");
    }
    return .{ .filters = filters.items, .select = select_buf.items };
}

fn fileInModelScope(b: *std.Build, built_archs: []const []const u8, model: ?TestModel, path: []const u8) bool {
    const folder = testFolder(path);
    if (archLeftOut(b, built_archs, folder)) return false;
    const m = model orelse return true;
    return !isArchFolder(b, folder) or std.mem.eql(u8, folder, @tagName(m));
}

/// Collects every file explicitly listed in non-arch domain roots (`cooler`, `prefix-cache`, etc.)
/// so arch domains yield files claimed by cross-arch domains without scanning source trees.
pub fn nonArchDomainClaims(b: *std.Build) []const []const u8 {
    var claims: std.ArrayList([]const u8) = .empty;
    for (test_domains) |d| {
        if (d.scoped_arch != null) continue;
        for (parseTestRootImports(b, d.root)) |p| {
            claims.append(b.allocator, p) catch @panic("OOM");
        }
    }
    return claims.items;
}

/// Active test files (`src/`-relative without `.zig`) owned by `d` under `built_archs` and `model`.
pub fn domainFiles(
    b: *std.Build,
    d: TestDomain,
    host_paths: []const []const u8,
    non_arch_claims: []const []const u8,
    built_archs: []const []const u8,
    model: ?TestModel,
) []const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    if (d.scoped_arch) |arch| {
        if (archLeftOut(b, built_archs, arch)) return &.{};
        if (model) |m| if (!std.mem.eql(u8, arch, @tagName(m))) return &.{};
        const arch_zig = b.fmt("src/{s}/arch_tests.zig", .{arch});
        const arch_source = deps.buildRootHandle(b).readFileAlloc(b.graph.io, arch_zig, b.allocator, .limited(1 << 20)) catch |e| switch (e) {
            error.FileNotFound, error.NotDir => return &.{},
            else => std.debug.panic("{s}: {t}", .{ arch_zig, e }),
        };
        b.dependOnFileContents(b.path(arch_zig));
        var raw: std.ArrayList([]const u8) = .empty;
        appendArchList(b.allocator, &raw, arch, arch_source, "tests") catch |e|
            std.debug.panic("{s}: `pub const tests = .{{` takes one `@import(\"<file>.zig\"),` a line: {t}", .{ arch_zig, e });
        for (raw.items) |p| {
            if (std.mem.endsWith(u8, p, arch_bill_suffix)) continue;
            if (containsStr(host_paths, p)) continue;
            if (containsStr(non_arch_claims, p)) continue;
            out.append(b.allocator, p) catch @panic("OOM");
        }
    } else {
        for (parseTestRootImports(b, d.root)) |p| {
            if (!fileInModelScope(b, built_archs, model, p)) continue;
            if (containsStr(host_paths, p)) continue;
            // A dropped arch's file may have been removed; verify it exists only for non-root paths.
            if (testFolder(p).len > 0) {
                deps.buildRootHandle(b).access(b.graph.io, b.fmt("src/{s}.zig", .{p}), .{}) catch continue;
            }
            out.append(b.allocator, p) catch @panic("OOM");
        }
    }
    std.mem.sortUnstable([]const u8, out.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);
    return out.items;
}

/// Extracts the unescaped test name from a `test "<name>" {` (or single-line `test "<name>" {}`) source line.
pub fn parseTestHeaderName(allocator: std.mem.Allocator, line: []const u8) ?[]const u8 {
    const head = "test \"";
    const trimmed = std.mem.trim(u8, line, " \t\r");
    if (!std.mem.startsWith(u8, trimmed, head)) return null;
    var i: usize = head.len;
    while (i < trimmed.len) : (i += 1) {
        if (trimmed[i] == '\\') {
            i += 1;
            continue;
        }
        if (trimmed[i] == '"') break;
    }
    if (i >= trimmed.len) return null;
    const after = std.mem.trimStart(u8, trimmed[i + 1 ..], " \t");
    if (!std.mem.startsWith(u8, after, "{")) return null;
    const raw = trimmed[head.len..i];
    if (std.mem.indexOfScalar(u8, raw, '\\') == null) return raw;
    return std.zig.string_literal.parseAlloc(allocator, trimmed["test ".len .. i + 1]) catch raw;
}

/// Fast on-demand check used ONLY when `-Dtest-filter=` is explicitly passed by the user,
/// so `zig build test-plan -Dtest-filter=...` and `zig build test -Dtest-filter=...` prune
/// unrelated domains/steps without ever reading implementation files on unfiltered configures.
/// Registers `dependOnFileContents` on read files so adding/renaming a test invalidates the
/// filtered configure cache while keeping unfiltered configures completely dependency-free.
pub fn fileHasMatchingTest(b: *std.Build, rel_path: []const u8, prefix: []const u8, select: []const u8, user: []const []const u8) bool {
    const source = deps.buildRootHandle(b).readFileAlloc(b.graph.io, rel_path, b.allocator, .limited(16 << 20)) catch return false;
    b.dependOnFileContents(b.path(rel_path));
    var lines = std.mem.splitScalar(u8, source, '\n');
    while (lines.next()) |line| {
        const name = parseTestHeaderName(b.allocator, line) orelse continue;
        const full = b.fmt("{s}test.{s}", .{ prefix, name });
        if (selects(select, full) and selectedByUser(user, full)) return true;
    }
    return false;
}

pub fn filesMatchUserFilter(b: *std.Build, dir_prefix: []const u8, paths: []const []const u8, select: []const u8, user: []const []const u8) bool {
    for (paths) |p| {
        const pfx = dotPrefix(b, p);
        const rel = b.fmt("{s}/{s}.zig", .{ dir_prefix, p });
        if (fileHasMatchingTest(b, rel, pfx, select, user)) return true;
    }
    return false;
}

pub fn hostBucketMatchesUserFilter(
    b: *std.Build,
    bucket: HostBucket,
    paths: []const []const u8,
    select: []const u8,
    user: []const []const u8,
    folders: []const []const u8,
    built_archs: []const []const u8,
) bool {
    if (filesMatchUserFilter(b, "src", paths, select, user)) return true;
    if (!bucket.has_arch_bills) return false;
    for (folders) |folder| {
        if (archLeftOut(b, built_archs, folder)) continue;
        var dir = deps.buildRootHandle(b).openDir(b.graph.io, b.fmt("src/{s}", .{folder}), .{ .iterate = true }) catch continue;
        defer dir.close(b.graph.io);
        var it = dir.iterate();
        while (it.next(b.graph.io) catch null) |entry| {
            if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, arch_bill_suffix ++ ".zig")) continue;
            const stem = entry.name[0 .. entry.name.len - ".zig".len];
            const rel = b.fmt("src/{s}/{s}", .{ folder, entry.name });
            const pfx = b.fmt("{s}.{s}.", .{ folder, stem });
            if (fileHasMatchingTest(b, rel, pfx, select, user)) return true;
        }
    }
    return false;
}

pub fn dirMatchesUserFilter(b: *std.Build, rel_dir: []const u8, user: []const []const u8) bool {
    const io = b.graph.io;
    var dir = deps.buildRootHandle(b).openDir(io, rel_dir, .{ .iterate = true }) catch return false;
    defer dir.close(io);
    b.dependOnDirectoryContents(b.path(rel_dir));
    var walker = dir.walk(b.allocator) catch @panic("OOM");
    defer walker.deinit();
    while (walker.next(io) catch null) |entry| {
        if (entry.kind == .directory) {
            b.dependOnDirectoryContents(b.path(b.fmt("{s}/{s}", .{ rel_dir, entry.path })));
            continue;
        }
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.path, ".zig")) continue;
        const no_ext = entry.path[0 .. entry.path.len - ".zig".len];
        const pfx = dotPrefix(b, no_ext);
        const rel = b.fmt("{s}/{s}", .{ rel_dir, entry.path });
        if (fileHasMatchingTest(b, rel, pfx, "", user)) return true;
    }
    return false;
}

pub fn encoderMatchesUserFilter(b: *std.Build, user: []const []const u8) bool {
    return dirMatchesUserFilter(b, "src/encoder", user);
}

/// Plans all run steps for one MLX domain from its manifest file list (zero full-repo scanning).
pub fn planDomainSteps(
    b: *std.Build,
    d: TestDomain,
    files: []const []const u8,
    user: ?[]const []const u8,
    known: ?*TestRuns,
) []const PlannedStep {
    if (files.len == 0) return &.{};
    const raw_steps: []const RunStep = if (d.steps.len > 0)
        d.steps
    else
        &.{.{ .name = b.fmt("test-{s}", .{d.name}), .lane = d.lane, .weight = d.weight }};
    const domain_group: ?[]const u8 = if (d.steps.len > 0) b.fmt("test-{s}", .{d.name}) else null;
    var out: std.ArrayList(PlannedStep) = .empty;
    var rest_count: usize = 0;

    for (raw_steps) |s| {
        if (s.rest) rest_count += 1;
        var select_buf: std.ArrayList(u8) = .empty;
        var step_files: std.ArrayList([]const u8) = .empty;
        if (s.tests.len > 0) {
            for (s.tests) |t| {
                if (!containsStr(files, t.file)) continue;
                const pfx = dotPrefix(b, t.file);
                select_buf.print(b.allocator, "{s}test.{s}\n", .{ pfx, t.name }) catch @panic("OOM");
                if (!containsStr(step_files.items, t.file)) step_files.append(b.allocator, t.file) catch @panic("OOM");
            }
        } else {
            for (files) |f| {
                if (!stepHolds(raw_steps, s, f)) continue;
                const pfx = dotPrefix(b, f);
                select_buf.print(b.allocator, "{s}test.\n", .{pfx}) catch @panic("OOM");
                step_files.append(b.allocator, f) catch @panic("OOM");
                for (alone_tests) |t| if (std.mem.eql(u8, t.domain, d.name) and std.mem.eql(u8, t.file, f))
                    select_buf.print(b.allocator, "!{s}test.{s}\n", .{ pfx, t.name }) catch @panic("OOM");
                for (s.exclude_tests) |t| if (std.mem.eql(u8, t.file, f))
                    select_buf.print(b.allocator, "!{s}test.{s}\n", .{ pfx, t.name }) catch @panic("OOM");
            }
        }
        if (step_files.items.len == 0) continue;
        if (known) |r| r.registerKnown(s.name, .{ s.group, domain_group, d.alias_group });
        if (s.again and user != null) continue;
        if (user) |u| {
            if (!filesMatchUserFilter(b, "src", step_files.items, select_buf.items, u)) continue;
        }
        out.append(b.allocator, .{
            .name = s.name,
            .select = select_buf.items,
            .env = s.env orelse d.env,
            .holds_cut = s.holds_cut,
            .run_gib = s.run_gib,
            .group = s.group,
            .domain_group = domain_group,
            .alias_group = d.alias_group,
            .lane = s.lane orelse d.lane,
            .weight = s.weight,
        }) catch @panic("OOM");
    }
    if (rest_count > 1) std.debug.panic("test-{s} has {d} .rest steps, at most one is allowed", .{ d.name, rest_count });

    for (alone_tests) |t| {
        if (!std.mem.eql(u8, t.domain, d.name)) continue;
        if (!containsStr(files, t.file)) continue;
        const pfx = dotPrefix(b, t.file);
        const sel = b.fmt("{s}test.{s}\n", .{ pfx, t.name });
        if (known) |r| r.registerKnown(t.step, .{ null, null, null });
        if (user) |u| {
            const rel = b.fmt("src/{s}.zig", .{t.file});
            if (!fileHasMatchingTest(b, rel, pfx, sel, u)) continue;
        }
        out.append(b.allocator, .{
            .name = t.step,
            .select = sel,
            .env = t.env orelse d.env,
            .holds_cut = t.holds_cut,
            .run_gib = t.run_gib orelse if (t.holds_cut orelse d.cut) null else alone_run_gib,
            .lane = t.lane,
            .weight = t.weight orelse if (t.holds_cut orelse d.cut) 12 else 1,
        }) catch @panic("OOM");
    }
    return out.items;
}

/// Plans all run steps for one EXL3 area binary from `area.files` (zero `src/exl3` scraping on unfiltered runs).
pub fn planExl3Steps(b: *std.Build, area: Exl3Bin, user: ?[]const []const u8, known: ?*TestRuns) []const PlannedStep {
    const bin_name = b.fmt("test-exl3-{s}", .{area.area});
    var planned: std.ArrayList(PlannedStep) = .empty;
    if (area.steps.len == 0) {
        if (known) |r| r.registerKnown(bin_name, .{ null, null, null });
        if (user) |u| {
            if (!filesMatchUserFilter(b, "src/exl3", area.files, "", u)) return &.{};
        }
        planned.append(b.allocator, .{
            .name = bin_name,
            .select = "",
            .env = null,
            .lane = area.lane,
            .weight = area.weight,
        }) catch @panic("OOM");
        return planned.items;
    }

    var rest_count: usize = 0;
    for (area.steps) |s| {
        if (s.again) std.debug.panic("{s}'s step {s}: exl3 run steps do not support .again", .{ bin_name, s.name });
        if (s.rest) rest_count += 1;
        var select_buf: std.ArrayList(u8) = .empty;
        var step_files: std.ArrayList([]const u8) = .empty;
        if (s.tests.len > 0) {
            for (s.tests) |t| {
                select_buf.print(b.allocator, "{s}.test.{s}\n", .{ t.file, t.name }) catch @panic("OOM");
                if (!containsStr(step_files.items, t.file)) step_files.append(b.allocator, t.file) catch @panic("OOM");
            }
        } else {
            for (area.files) |stem| {
                if (!stepHolds(area.steps, s, stem)) continue;
                select_buf.print(b.allocator, "{s}.test.\n", .{stem}) catch @panic("OOM");
                step_files.append(b.allocator, stem) catch @panic("OOM");
                for (s.exclude_tests) |t| if (std.mem.eql(u8, t.file, stem))
                    select_buf.print(b.allocator, "!{s}.test.{s}\n", .{ stem, t.name }) catch @panic("OOM");
            }
        }
        if (step_files.items.len == 0) continue;
        if (known) |r| r.registerKnown(s.name, .{ s.group, bin_name, null });
        if (user) |u| {
            if (!filesMatchUserFilter(b, "src/exl3", step_files.items, select_buf.items, u)) continue;
        }
        planned.append(b.allocator, .{
            .name = s.name,
            .select = select_buf.items,
            .env = s.env,
            .holds_cut = s.holds_cut,
            .run_gib = s.run_gib,
            .group = s.group,
            .domain_group = bin_name,
            .lane = s.lane orelse area.lane,
            .weight = s.weight,
        }) catch @panic("OOM");
    }
    if (rest_count > 1) std.debug.panic("{s} has {d} .rest steps, at most one is allowed", .{ bin_name, rest_count });
    return planned.items;
}

/// Pass local step-memoization flags to a test runner step without touching `test-plan.json`.
pub fn addMemoArgs(b: *std.Build, run: *std.Build.Step.Run, test_cache: bool, fixture_digest: ?[]const u8) void {
    if (!test_cache) {
        run.addArg("--env=SUSHI_TEST_CACHE=0");
    } else if (fixture_digest) |fd| {
        run.addArg(b.fmt("--env=SUSHI_TEST_FIXTURE_DIGEST={s}", .{fd}));
    }
}

/// SHA-256 over runtime fixture files (`tests/fixtures/**`, `src/**/fixtures/**`, `src/encoder/calib/**`).
/// Mirrors `tests/lib/test_keys.py`'s `is_runtime_fixture`. Returns `null` on I/O error so caching fails closed.
pub fn computeFixtureDigest(b: *std.Build) ?[]const u8 {
    const io = b.graph.io;
    const root = deps.buildRootHandle(b);
    var rel_paths: std.ArrayList([]const u8) = .empty;
    defer {
        for (rel_paths.items) |p| b.allocator.free(p);
        rel_paths.deinit(b.allocator);
    }

    collectFixtureFiles(io, b.allocator, root, "tests/fixtures", &rel_paths) catch return null;
    collectFixtureFiles(io, b.allocator, root, "src/encoder/calib", &rel_paths) catch return null;
    collectSrcFixtureDirs(io, b.allocator, root, "src", &rel_paths) catch return null;

    std.mem.sort([]const u8, rel_paths.items, {}, struct {
        fn lt(_: void, a: []const u8, c: []const u8) bool {
            return std.mem.order(u8, a, c) == .lt;
        }
    }.lt);

    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("sushi-test-fixtures-v1\n");
    var buf: [64 * 1024]u8 = undefined;
    for (rel_paths.items) |rel| {
        const file = root.openFile(io, rel, .{}) catch return null;
        defer file.close(io);
        h.update(rel);
        h.update(&.{0});
        var reader = file.reader(io, &buf);
        var total: u64 = 0;
        while (true) {
            reader.interface.fillMore() catch |err| switch (err) {
                error.EndOfStream => break,
                error.ReadFailed => return null,
            };
            const chunk = reader.interface.buffered();
            h.update(chunk);
            total += chunk.len;
            reader.interface.tossBuffered();
        }
        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, total, .little);
        h.update(&len_buf);
    }
    var sum: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    h.final(&sum);
    const hex = std.fmt.bytesToHex(sum, .lower);
    return b.allocator.dupe(u8, &hex) catch @panic("OOM");
}

fn collectSrcFixtureDirs(io: std.Io, gpa: std.mem.Allocator, root: std.Io.Dir, rel_dir: []const u8, out: *std.ArrayList([]const u8)) !void {
    var dir = root.openDir(io, rel_dir, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return,
        else => return err,
    };
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .directory and entry.kind != .sym_link) continue;
        const child_rel = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ rel_dir, entry.name });
        defer gpa.free(child_rel);
        if (std.mem.eql(u8, entry.name, "fixtures")) {
            try collectFixtureFiles(io, gpa, root, child_rel, out);
        } else if (entry.kind == .directory) {
            try collectSrcFixtureDirs(io, gpa, root, child_rel, out);
        }
    }
}

fn collectFixtureFiles(io: std.Io, gpa: std.mem.Allocator, root: std.Io.Dir, rel_dir: []const u8, out: *std.ArrayList([]const u8)) !void {
    var dir = root.openDir(io, rel_dir, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return,
        else => return err,
    };
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        const child_rel = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ rel_dir, entry.name });
        switch (entry.kind) {
            .directory => {
                defer gpa.free(child_rel);
                try collectFixtureFiles(io, gpa, root, child_rel, out);
            },
            .file => try out.append(gpa, child_rel),
            .sym_link => {
                if (root.statFile(io, child_rel, .{})) |st| {
                    if (st.kind == .directory) {
                        defer gpa.free(child_rel);
                        try collectFixtureFiles(io, gpa, root, child_rel, out);
                    } else if (st.kind == .file) {
                        try out.append(gpa, child_rel);
                    } else {
                        gpa.free(child_rel);
                    }
                } else |_| {
                    gpa.free(child_rel);
                }
            },
            else => gpa.free(child_rel),
        }
    }
}

/// The test run steps, each a process of one test binary, and their plan (`zig-out/test-plan.json`).
pub const TestRuns = struct {
    b: *std.Build,
    log: ?[]const u8,
    fixture_cut: bool,
    test_cache: bool = true,
    fixture_digest: ?[]const u8 = null,
    slot_caps: SlotCaps = .{},
    user_filter_env: ?[]const u8 = null,
    skip: []const []const u8,
    only: []const []const u8,
    plan: std.ArrayList(PlanRow) = .empty,
    plan_groups: std.ArrayList([3]?[]const u8) = .empty,
    known: std.ArrayList(KnownStep) = .empty,

    const PlanRow = struct { step: []const u8, binary: []const u8, metallib: bool, env: []const [2][]const u8 };
    pub const KnownStep = struct { name: []const u8, groups: [3]?[]const u8 };

    pub fn matchesStep(name: []const u8, groups: [3]?[]const u8, query: []const u8) bool {
        if (std.mem.eql(u8, name, query)) return true;
        for (groups) |g| if (g) |gn| if (std.mem.eql(u8, gn, query)) return true;
        return false;
    }

    pub fn registerKnown(self: *TestRuns, name: []const u8, groups: [3]?[]const u8) void {
        self.registerKnownAlloc(self.b.allocator, name, groups);
    }

    pub fn registerKnownAlloc(self: *TestRuns, allocator: std.mem.Allocator, name: []const u8, groups: [3]?[]const u8) void {
        self.known.append(allocator, .{ .name = name, .groups = groups }) catch @panic("OOM");
    }

    pub fn isKnownStep(self: *const TestRuns, query: []const u8) bool {
        for (self.plan.items, self.plan_groups.items) |row, grp| {
            if (matchesStep(row.step, grp, query)) return true;
        }
        for (self.known.items) |k| {
            if (matchesStep(k.name, k.groups, query)) return true;
        }
        return false;
    }

    pub fn isSelected(self: *const TestRuns, name: []const u8, groups: [3]?[]const u8) bool {
        for (self.skip) |s| if (matchesStep(name, groups, s)) return false;
        if (self.only.len > 0) {
            for (self.only) |s| if (matchesStep(name, groups, s)) return true;
            return false;
        }
        return true;
    }

    pub fn add(
        self: *TestRuns,
        compile: *std.Build.Step.Compile,
        name: []const u8,
        env: []const [2][]const u8,
        holds_cut: bool,
        run_gib: u64,
        uses_metallib: bool,
        lane: Lane,
        groups: [3]?[]const u8,
    ) ?*std.Build.Step.Run {
        const b = self.b;
        var all: std.ArrayList([2][]const u8) = .empty;
        all.append(b.allocator, .{ "SUSHI_TEST_STEP", name }) catch @panic("OOM");
        all.appendSlice(b.allocator, env) catch @panic("OOM");
        if (holds_cut) all.append(b.allocator, .{ "SUSHI_TEST_FIXTURE_CUT", if (self.fixture_cut) "1" else "0" }) catch @panic("OOM");
        self.plan.append(b.allocator, .{ .step = name, .binary = b.fmt("tests/{s}", .{compile.name}), .metallib = uses_metallib, .env = all.items }) catch @panic("OOM");
        self.plan_groups.append(b.allocator, groups) catch @panic("OOM");
        self.registerKnown(name, groups);
        if (!self.isSelected(name, groups)) return null;
        const run = b.addRunArtifact(compile);
        run.has_side_effects = true;
        run.setName(b.fmt("run {s}", .{name}));
        for (all.items) |kv| run.addArg(b.fmt("--env={s}={s}", .{ kv[0], kv[1] }));
        if (self.user_filter_env) |uf| run.addArg(b.fmt("--env=SUSHI_TEST_FILTER={s}", .{uf}));
        if (self.log) |path| run.addArg(b.fmt("--env=SUSHI_TEST_LOG={s}", .{path}));
        addMemoArgs(b, run, self.test_cache, self.fixture_digest);
        addLaneArgs(b, run, lane, self.slot_caps);
        run.step.max_rss = (if (self.fixture_cut and holds_cut) cut_run_gib else run_gib) * gib;
        return run;
    }

    pub fn finish(self: *TestRuns) void {
        const b = self.b;
        for (self.only) |s| for (self.skip) |k| if (std.mem.eql(u8, s, k))
            std.debug.panic("-Dtest-step={s} is also named by -Dtest-skip-step", .{s});
        for (self.skip) |s| {
            if (!self.isKnownStep(s)) std.debug.panic("-Dtest-skip-step={s} names no test run step", .{s});
        }
        for (self.only) |s| {
            if (!self.isKnownStep(s)) std.debug.panic("-Dtest-step={s} names no test run step", .{s});
        }
        const json = std.json.Stringify.valueAlloc(b.allocator, self.plan.items, .{}) catch @panic("OOM");
        const file = b.addWriteFiles().add("test-plan.json", json);
        const step = b.step("test-plan", "Write zig-out/test-plan.json: each test run step's name, binary and env");
        step.dependOn(&b.addInstallFileWithDir(file, .prefix, "test-plan.json").step);
    }
};

fn domainByName(name: []const u8) TestDomain {
    for (test_domains) |d| if (std.mem.eql(u8, d.name, name)) return d;
    std.debug.panic("unknown test domain: {s}", .{name});
}

test "an arch_tests.zig lists its host tests one import a line, and a stray line is refused" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var out: std.ArrayList([]const u8) = .empty;
    try appendArchList(arena.allocator(), &out, "zz",
        \\pub const tests = .{
        \\    @import("not_host.zig"),
        \\};
        \\pub const host_tests = .{
        \\    @import("a_rows.zig"),
        \\    // a note
        \\
        \\    @import("b_tokens.zig"),
        \\};
        \\pub const after = 1;
    , "host_tests");
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
    try std.testing.expectEqualStrings("zz/a_rows", out.items[0]);
    try std.testing.expectEqualStrings("zz/b_tokens", out.items[1]);
    try appendArchList(arena.allocator(), &out, "zz", "pub const tests = .{};\n", "host_tests");
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
    try std.testing.expectError(error.UnreadableTestList, appendArchList(arena.allocator(), &out, "zz",
        \\pub const host_tests = .{
        \\    @import("../up.zig"),
        \\};
    , "host_tests"));
    try std.testing.expectError(error.UnreadableTestList, appendArchList(arena.allocator(), &out, "zz",
        \\pub const host_tests = .{
        \\    @import("a.zig")
        \\};
    , "host_tests"));
}

test "split steps claim listed files while .rest claims the rest, and -Dtest-step matches step or group" {
    const steps = [_]RunStep{
        .{ .name = "test-ds-stream", .files = &.{"dsv41/dsv41_stream"} },
        .{ .name = "test-ds-core", .rest = true },
    };
    try std.testing.expect(stepHolds(&steps, steps[0], "dsv41/dsv41_stream"));
    try std.testing.expect(!stepHolds(&steps, steps[0], "dsv41/dsv41_model"));
    try std.testing.expect(!stepHolds(&steps, steps[1], "dsv41/dsv41_stream"));
    try std.testing.expect(stepHolds(&steps, steps[1], "dsv41/dsv41_model"));
    try std.testing.expect(stepHolds(&steps, steps[1], "dsv41/new_future_test"));
    try std.testing.expect(TestRuns.matchesStep("cooler-requests-fault-spec", .{ "cooler-requests-fault", "test-cooler-requests", "test-cooler" }, "cooler-requests-fault-spec"));
    try std.testing.expect(TestRuns.matchesStep("cooler-requests-fault-spec", .{ "cooler-requests-fault", "test-cooler-requests", "test-cooler" }, "cooler-requests-fault"));
    try std.testing.expect(TestRuns.matchesStep("cooler-requests-fault-spec", .{ "cooler-requests-fault", "test-cooler-requests", "test-cooler" }, "test-cooler-requests"));
    try std.testing.expect(TestRuns.matchesStep("cooler-requests-fault-spec", .{ "cooler-requests-fault", "test-cooler-requests", "test-cooler" }, "test-cooler"));
    try std.testing.expect(!TestRuns.matchesStep("cooler-requests-fault-spec", .{ "cooler-requests-fault", "test-cooler-requests", "test-cooler" }, "cooler-load"));

    const none = [3]?[]const u8{ null, null, null };
    const default_runs: TestRuns = .{ .b = undefined, .log = null, .fixture_cut = false, .skip = &.{}, .only = &.{} };
    try std.testing.expect(default_runs.isSelected("test-host", none));
    const skipped_host: TestRuns = .{ .b = undefined, .log = null, .fixture_cut = false, .skip = &.{"test-host"}, .only = &.{} };
    try std.testing.expect(!skipped_host.isSelected("test-host", none));
    try std.testing.expect(skipped_host.isSelected("test-qwen", none));
    const only_qwen: TestRuns = .{ .b = undefined, .log = null, .fixture_cut = false, .skip = &.{}, .only = &.{"test-qwen"} };
    try std.testing.expect(!only_qwen.isSelected("test-host-text", .{ "test-host", null, null }));
    try std.testing.expect(only_qwen.isSelected("test-qwen-core", .{ null, "test-qwen", null }));

    // Registered host-only or filter-pruned steps remain known to -Dtest-step / -Dtest-skip-step validation
    // while typos are still rejected.
    var known_runs: TestRuns = .{ .b = undefined, .log = null, .fixture_cut = false, .skip = &.{"test-qwen"}, .only = &.{"test-exl3-policy-host"} };
    defer known_runs.known.deinit(std.testing.allocator);
    known_runs.registerKnownAlloc(std.testing.allocator, "test-exl3-policy-host", .{ "test-host", null, null });
    known_runs.registerKnownAlloc(std.testing.allocator, "test-qwen-core", .{ "test-qwen-core", "test-qwen", null });
    try std.testing.expect(known_runs.isKnownStep("test-exl3-policy-host"));
    try std.testing.expect(known_runs.isKnownStep("test-host"));
    try std.testing.expect(known_runs.isKnownStep("test-qwen"));
    try std.testing.expect(!known_runs.isKnownStep("no-such-step"));
}

test "domainScopedArch scopes arch-owned domains only when global -Darchs is unset" {
    try std.testing.expectEqualStrings("dsv41", domainScopedArch(&.{}, "dsv41").?);
    try std.testing.expect(domainScopedArch(&.{}, null) == null);
    try std.testing.expect(domainScopedArch(&.{"qwen4"}, "dsv41") == null);
    try std.testing.expect(domainScopedArch(&.{ "qwen4", "dsv41" }, "dsv41") == null);
    for (test_domains) |d| {
        const expected: ?[]const u8 = if (std.mem.eql(u8, d.name, "deepseek"))
            "dsv41"
        else if (std.mem.eql(u8, d.name, "qwen"))
            "qwen4"
        else if (std.mem.eql(u8, d.name, "glm"))
            "glm5"
        else if (std.mem.eql(u8, d.name, "mimo"))
            "mimo2"
        else if (std.mem.eql(u8, d.name, "hy4"))
            "hy4flash"
        else if (std.mem.eql(u8, d.name, "step5"))
            "step5"
        else if (std.mem.eql(u8, d.name, "mistral5"))
            "mistral5"
        else
            null;
        if (expected) |want| {
            try std.testing.expectEqualStrings(want, d.scoped_arch.?);
        } else {
            try std.testing.expect(d.scoped_arch == null);
        }
    }
}

test "selects handles prefixes, wildcards, and exclusions" {
    const sel = "alpha.test.\n*_bill.test.\n!alpha.test.skip me\n";
    try std.testing.expect(selects(sel, "alpha.test.keep"));
    try std.testing.expect(!selects(sel, "alpha.test.skip me"));
    try std.testing.expect(!selects(sel, "alpha.sub.test.keep"));
    try std.testing.expect(!selects(sel, "beta.alpha.test.keep"));
    try std.testing.expect(selects(sel, "qwen4.qwen4_bill.test.check"));
    try std.testing.expect(!selects(sel, "qwen4.qwen4_bill_test.test.check"));
}

test "parseTestHeaderName handles escaped quotes, single-line blocks, comments, tabs, CRLF, and malformed lines safely" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    try std.testing.expectEqualStrings("simple", parseTestHeaderName(gpa, "test \"simple\" {").?);
    try std.testing.expectEqualStrings("one line", parseTestHeaderName(gpa, "test \"one line\" {}").?);
    try std.testing.expectEqualStrings("with note", parseTestHeaderName(gpa, "test \"with note\" { // comment").?);
    try std.testing.expectEqualStrings("indented", parseTestHeaderName(gpa, "\t  test \"indented\" {\r").?);
    try std.testing.expectEqualStrings("has \"quotes\" inside", parseTestHeaderName(gpa, "test \"has \\\"quotes\\\" inside\" {").?);
    try std.testing.expect(parseTestHeaderName(gpa, "test \" {") == null);
    try std.testing.expect(parseTestHeaderName(gpa, "test \"unterminated \\") == null);
    try std.testing.expect(parseTestHeaderName(gpa, "// test \"commented\" {") == null);
    try std.testing.expectEqualStrings("", parseTestHeaderName(gpa, "test \"\" {").?);
}

test "wave-1 long-pole steps balance pso/gpu lanes and fit within the 72 GiB M5 Max budget with -Dfixture-cut=true" {
    var wave1_gib: u64 = host_buckets.len * host_run_gib;
    var wave1_count: usize = 0;
    var wave1_pso: usize = 0;
    var wave1_gpu: usize = 0;
    for (test_domains) |d| {
        if (d.steps.len == 0) {
            if (d.weight >= long_pole_min_weight) {
                wave1_gib += if (d.cut) cut_run_gib else d.run_gib;
                wave1_count += 1;
                if (d.lane == .pso) wave1_pso += 1 else if (d.lane == .gpu) wave1_gpu += 1;
            }
        } else for (d.steps) |s| {
            if (s.weight >= long_pole_min_weight) {
                const holds_cut = s.holds_cut orelse d.cut;
                wave1_gib += if (holds_cut) cut_run_gib else (s.run_gib orelse d.run_gib);
                wave1_count += 1;
                const lane = s.lane orelse d.lane;
                if (lane == .pso) wave1_pso += 1 else if (lane == .gpu) wave1_gpu += 1;
            }
        }
    }
    for (alone_tests) |t| {
        const domain = domainByName(t.domain);
        const holds_cut = t.holds_cut orelse domain.cut;
        const w = t.weight orelse if (holds_cut) @as(u16, 12) else @as(u16, 1);
        if (w >= long_pole_min_weight) {
            const gib_req = if (holds_cut) cut_run_gib else (t.run_gib orelse alone_run_gib);
            wave1_gib += gib_req;
            wave1_count += 1;
            if (t.lane == .pso) wave1_pso += 1 else if (t.lane == .gpu) wave1_gpu += 1;
        }
    }
    for (exl3_test_bins) |a| {
        if (a.steps.len == 0) {
            if (a.weight >= long_pole_min_weight) {
                wave1_gib += if (a.cut) cut_run_gib else a.run_gib;
                wave1_count += 1;
                if (a.lane == .pso) wave1_pso += 1 else if (a.lane == .gpu) wave1_gpu += 1;
            }
        } else for (a.steps) |s| {
            if (s.weight >= long_pole_min_weight) {
                const holds_cut = s.holds_cut orelse a.cut;
                wave1_gib += if (holds_cut) cut_run_gib else (s.run_gib orelse a.run_gib);
                wave1_count += 1;
                const lane = s.lane orelse a.lane;
                if (lane == .pso) wave1_pso += 1 else if (lane == .gpu) wave1_gpu += 1;
            }
        }
    }
    try std.testing.expect(wave1_count >= 10);
    try std.testing.expect(wave1_gib <= 72);
    try std.testing.expect(wave1_pso >= 4 and wave1_pso <= 6);
    try std.testing.expect(wave1_gpu >= 4 and wave1_gpu <= 6);
    try std.testing.expect(wave1_pso + wave1_gpu <= 12);
}

test "resolveSlotCaps maps profiles, single-step auto bypass, and explicit overrides" {
    try std.testing.expectEqual(SlotCaps{ .gpu = 12, .pso = 6 }, resolveSlotCaps(.auto, null, null, false));
    try std.testing.expectEqual(SlotCaps{ .gpu = 0, .pso = 0 }, resolveSlotCaps(.auto, null, null, true));
    try std.testing.expectEqual(SlotCaps{ .gpu = 4, .pso = 2 }, resolveSlotCaps(.@"32g", null, null, false));
    try std.testing.expectEqual(SlotCaps{ .gpu = 12, .pso = 6 }, resolveSlotCaps(.@"80g", null, null, true));
    try std.testing.expectEqual(SlotCaps{ .gpu = 20, .pso = 8 }, resolveSlotCaps(.@"200g", null, null, false));
    try std.testing.expectEqual(SlotCaps{ .gpu = 20, .pso = 8 }, resolveSlotCaps(.@"200g", null, null, true));
    try std.testing.expectEqual(SlotCaps{ .gpu = 0, .pso = 0 }, resolveSlotCaps(.off, null, null, false));
    try std.testing.expectEqual(SlotCaps{ .gpu = 16, .pso = 8 }, resolveSlotCaps(.@"200g", 16, null, false));
    try std.testing.expectEqual(SlotCaps{ .gpu = 12, .pso = 0 }, resolveSlotCaps(.@"80g", null, 0, false));
    try std.testing.expectEqual(SlotCaps{ .gpu = 4, .pso = 2 }, resolveSlotCaps(.auto, 4, 2, true));
    try std.testing.expectEqual(SlotCaps{ .gpu = 4, .pso = 0 }, resolveSlotCaps(.auto, 4, null, true));
}

test "resource lanes classify pso and gpu steps accurately across domains, alone_tests, and exl3" {
    for (alone_tests) |t| try std.testing.expectEqual(Lane.pso, t.lane);
    for (test_domains) |d| {
        const expected_domain: Lane = if (std.mem.eql(u8, d.name, "cooler") or
            std.mem.eql(u8, d.name, "cooler-requests") or
            std.mem.eql(u8, d.name, "kernels")) .pso else .gpu;
        try std.testing.expectEqual(expected_domain, d.lane);
        for (d.steps) |s| {
            const lane = s.lane orelse d.lane;
            if (std.mem.eql(u8, s.name, "cooler-prefill-bill") or
                std.mem.eql(u8, s.name, "test-kv-offload-gpu"))
            {
                try std.testing.expectEqual(Lane.gpu, lane);
            } else {
                try std.testing.expectEqual(expected_domain, lane);
            }
        }
    }
    for (exl3_test_bins) |a| {
        if (std.mem.eql(u8, a.area, "trunk")) {
            try std.testing.expectEqual(Lane.gpu, a.lane);
        } else {
            try std.testing.expectEqual(Lane.pso, a.lane);
            if (std.mem.eql(u8, a.area, "format")) try std.testing.expect(a.weight >= 20);
        }
    }
}
