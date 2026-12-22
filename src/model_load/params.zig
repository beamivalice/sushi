//! Model-load parameter and resolver typedefs shared between host launch code and the
//! engine's `model_load` / `scheduler` implementation without pulling weight-loading or
//! Cooler lifecycle code into `host.o`.
const std = @import("std");
const model_mod = @import("../model.zig");
const model_registry_mod = @import("../model_registry.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");
const chat_mod = @import("../chat.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const trunk = @import("../trunk.zig");
const metrics_mod = @import("../metrics.zig");
const disk_placement = @import("../disk_placement.zig");
const streaming_budget_mod = @import("../billing/budget.zig");
const services_mod = @import("../scheduler/services.zig");
const control_plane = @import("../scheduler/control_plane.zig");

const ModelConfig = model_mod.ModelConfig;
const ModelRegistry = model_registry_mod.ModelRegistry;
const LoadedModel = model_registry_mod.LoadedModel;
const Tokenizer = tokenizer_mod.Tokenizer;
const ChatConfig = chat_mod.ChatConfig;
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const BudgetRevise = control_plane.BudgetRevise;

pub const DiskResolver = *const fn (*ModelConfig, []const u8, u64, bool) ?disk_placement.DefaultDiskBudget;

/// Model-load plan executed on the scheduler's inference thread.
///
/// CPU-only state (parsed config, tokenizer, chat config) is loaded by the caller and passed in
/// by reference; weight tensors, Trunk, vision encoder, drafter, JIT compile, and warmup all run
/// on the inference thread before `init()` returns.
pub const LoadParams = struct {
    registry: *ModelRegistry,
    entry: *LoadedModel,
    config: *ModelConfig,
    tok: *Tokenizer,
    chat_config: *ChatConfig,
    model_dir: []const u8,
    catalog: ?*const CheckpointCatalog = null,
    mtp: ?bool = null,
    mtp_head_kv_quant: bool = false,
    mtp_depth: u32 = 0,
    load_vision: bool = false,
    warmup_eager: bool = true,
    kv_quant: ?trunk.KVQuantConfig = null,
    prefix_cache_mem_resolver: ?*const fn (*model_mod.ModelConfig, u64, BudgetRevise, *u64) u64 = null,
    prefix_cache_disk_resolver: ?DiskResolver = null,
    memory_budget_tenths: u32 = 0,
    weight_budget_tenths: u32 = 0,
    ssd_budget_bytes: u64 = 0,
    expert_cache_fit_resolver: ?streaming_budget_mod.FitResolver = null,
    ssm_checkpoint_stride: u32 = 0,
    ssm_checkpoint_max: u32 = 16,
    tokenize_cache_entries: u32 = 4,
    no_initial_load: bool = false,
    metrics: ?*metrics_mod.Metrics = null,
    ctx_size: u32 = 0,
    services: services_mod.Services = .{},
    /// When true, `Scheduler.init` fills null engine-side resolvers (`prefix_cache_*_resolver`,
    /// `expert_cache_fit_resolver`) and default server `services` inside `engine.o`, avoiding
    /// cross-unit Zig function pointers and keeping billing/media bodies out of `host.o`.
    use_server_defaults: bool = false,
};

pub const CpuState = struct {
    config: *ModelConfig,
    tok: *Tokenizer,
    chat_config: *ChatConfig,
};

/// Frees the three CPU-state pointers.
pub fn freeCpuState(allocator: std.mem.Allocator, s: *CpuState) void {
    s.config.deinit(allocator);
    allocator.destroy(s.config);
    s.tok.deinit();
    allocator.destroy(s.tok);
    s.chat_config.deinit();
    allocator.destroy(s.chat_config);
}

/// The scheduler's borrowed-view seed for a headless boot (`no_initial_load`):
/// never installed on an entry and never loaded.
pub fn headlessStubCpuState(allocator: std.mem.Allocator) !CpuState {
    return stubCpuState(allocator, .{
        .model_type = "headless",
        .weight_prefix = "model",
        .num_hidden_layers = 1,
        .hidden_size = 1,
        .head_dim = 1,
        .num_attention_heads = 1,
        .num_key_value_heads = 1,
        .max_position_embeddings = 4096,
    });
}

fn stubCpuState(allocator: std.mem.Allocator, config_value: ModelConfig) !CpuState {
    const config = try allocator.create(ModelConfig);
    errdefer allocator.destroy(config);
    config.* = config_value;

    const tok = try allocator.create(Tokenizer);
    errdefer allocator.destroy(tok);
    var byte_map: [256]u21 = undefined;
    for (0..256) |b| byte_map[b] = @intCast(b);
    tok.* = .{
        .vocab = std.StringHashMap(u32).init(allocator),
        .id_to_token = std.AutoHashMap(u32, []const u8).init(allocator),
        .merge_ranks = @TypeOf(tok.merge_ranks).init(allocator),
        .allocator = allocator,
        .special_tokens = std.StringHashMap(u32).init(allocator),
        .byte_to_unicode = byte_map,
        .unicode_to_byte = std.AutoHashMap(u21, u8).init(allocator),
        .bos_id = null,
        .eos_id = null,
        .parsed_json = null,
    };
    errdefer tok.deinit();

    const cc = try allocator.create(ChatConfig);
    errdefer allocator.destroy(cc);
    cc.* = .{
        .chat_template = try allocator.dupe(u8, ""),
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = allocator,
    };

    return .{ .config = config, .tok = tok, .chat_config = cc };
}
