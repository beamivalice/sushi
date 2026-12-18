//! Fixtures and helpers the bill tests share: the served shapes as configs, tier/pin guards, and the pin fixture over all four archs.
const std = @import("std");
const arch_config = @import("../arch/config.zig");
const arch_registry = @import("module_root").arch_registry_test;
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
pub const PinCfg = model_mod.ModelConfig;
const bills_policy = @import("policy.zig");
const bills_mlx = @import("legacy_mlx.zig");
const bills_ledger = @import("ledger_plan.zig");
const launch_state = @import("../runtime_state.zig");
const prefix_cache_mod = @import("../prefix_cache.zig");
const testing = std.testing;

/// A stand-in for the deployed long-context pack: a GDN+MoE trunk with a QSA
/// indexer. Declares `qwen4_exp`: every long-context mechanism is gated on it.
pub fn longCtxTestConfig() model_mod.ModelConfig {
    var cfg = model_mod.ModelConfig{};
    cfg.model_type = "qwen4_exp"; // arch-scan-exempt: test fixture, not a gate
    cfg.num_hidden_layers = 40;
    cfg.num_attention_heads = 24;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 256;
    cfg.hidden_size = 2560;
    cfg.intermediate_size = 9216;
    cfg.intermediate_size_declared = true;
    cfg.quant_bits = 4;
    cfg.max_position_embeddings = 1048576;
    cfg.indexer_budget = 2048;
    cfg.indexer_n_heads = 4;
    cfg.indexer_head_dim = 128;
    cfg.indexer_compress_ratio = 4;
    return cfg;
}

pub fn qwen4RequestTestConfig() model_mod.ModelConfig {
    var cfg = model_mod.ModelConfig{};
    cfg.model_type = "qwen4_exp"; // arch-scan-exempt: test fixture, not a gate
    cfg.num_hidden_layers = 48;
    cfg.full_attention_interval = 4;
    cfg.num_attention_heads = 24;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 256;
    // No sliding-band layers: the field defaults to true, which routes a different chunk policy.
    cfg.has_sliding_window = false;
    cfg.hidden_size = 2560;
    cfg.moe_intermediate_size = 1024;
    cfg.num_experts_per_tok = 8;
    cfg.num_experts = 512;
    cfg.quant_bits = 4;
    cfg.max_position_embeddings = 1048576;
    cfg.indexer_budget = 2048;
    cfg.indexer_n_heads = 4;
    cfg.indexer_head_dim = 128;
    cfg.indexer_compress_ratio = 4;
    cfg.pinned_prefill_chunk = 1024; // what load-time sizing gives at 1M ctx
    return cfg;
}

/// The geometry the served pack actually ships (`Qwen3.8-Flash-Next-MLX-Serve-mixed-4-8bit`):
/// a narrower expert with a shared one beside it, and the GatedDeltaNet head counts
/// `qwen4RequestTestConfig` leaves at zero. Both chunk-scaled terms of the bill read them, so
/// the fixture's step is not the deployed one.
pub fn qwen4DeployedTestConfig() model_mod.ModelConfig {
    var cfg = qwen4RequestTestConfig();
    cfg.moe_intermediate_size = 640;
    cfg.num_experts_per_tok = 10;
    cfg.shared_expert_intermediate_size = 640;
    cfg.linear_num_key_heads = 16;
    cfg.linear_num_value_heads = 48;
    cfg.linear_key_head_dim = 128;
    cfg.linear_value_head_dim = 128;
    cfg.linear_conv_kernel_dim = 4;
    cfg.quant_group_size = 64;
    cfg.quant_mode = .affine;
    return cfg;
}

/// The served Flash-Next geometry at `--qwen-gdn 16`, as the M1 Max runs measured it.
pub fn qwen4MeasuredTestConfig() model_mod.ModelConfig {
    var cfg = qwen4DeployedTestConfig();
    cfg.gdn_state_f32 = false;
    return cfg;
}

/// The qwen4_exp shape of the live #353 report: Qwen3.8-Flash-Next mixed-4-8bit, `--ctx-size 1048576 --kv-quant 8`.
pub fn qwen4ExpOomConfig() model_mod.ModelConfig {
    var cfg = model_mod.ModelConfig{};
    cfg.model_type = "qwen4_exp"; // arch-scan-exempt: test fixture, not a gate
    cfg.num_hidden_layers = 48;
    cfg.full_attention_interval = 4; // 12 caching layers, 36 GatedDeltaNet
    cfg.num_attention_heads = 24;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 256;
    cfg.hidden_size = 2560;
    cfg.moe_intermediate_size = 640;
    cfg.num_experts = 512;
    cfg.num_experts_per_tok = 10;
    cfg.shared_expert_intermediate_size = 640;
    cfg.linear_num_key_heads = 16;
    cfg.linear_key_head_dim = 128;
    cfg.linear_num_value_heads = 48;
    cfg.linear_value_head_dim = 128;
    cfg.linear_conv_kernel_dim = 4;
    cfg.indexer_budget = 512;
    cfg.indexer_head_dim = 128;
    cfg.indexer_compress_ratio = 4;
    // Pinned: with nothing pinned `getEffectiveContextLength` reads live GPU memory and every
    // expectation below depends on the box.
    cfg.pinned_context = 1_048_576;
    return cfg;
}

/// The live 364k agent session: `qwen4ExpOomConfig` plus the deployed pack's indexer budget 2048,
/// four indexer heads, affine-4 weights and `--ctx-size 786432`; reproduces the incident's bills to the MB.
pub fn qwen4ExpLive364kConfig() model_mod.ModelConfig {
    var cfg = qwen4ExpOomConfig();
    cfg.pinned_context = 786_432;
    cfg.indexer_budget = 2048;
    cfg.indexer_n_heads = 4;
    cfg.quant_bits = 4;
    cfg.quant_mode = .affine;
    cfg.max_position_embeddings = 1_048_576;
    return cfg;
}

pub fn mimoV2BillConfig() model_mod.ModelConfig {
    var c = model_mod.ModelConfig{};
    c.model_type = "mimo_v2";
    c.num_hidden_layers = 4;
    c.hidden_size = 384;
    c.num_attention_heads = 4;
    c.has_sliding_window = true;
    c.has_explicit_layer_types = true;
    c.sliding_window = 128;
    c.layer_is_global[0] = true;
    c.layer_is_global[3] = true;
    c.head_dim = 192;
    c.v_head_dim = 128;
    c.num_key_value_heads = 3;
    c.global_head_dim = 192;
    c.global_v_head_dim = 128;
    c.num_global_key_value_heads = 2;
    // Pinned as a load pins it: unpinned, the reservation's headroom follows an auto-context
    // sized from live GPU memory and from the attention switches a test flips between bills.
    c.pinned_context = 1 << 20;
    return c;
}

/// The Flash geometry the band sheet scales with: 64 query heads, 39 of 48 layers sliding.
pub fn mimoV2FlashBillConfig() model_mod.ModelConfig {
    var cfg = mimoV2BillConfig();
    cfg.num_hidden_layers = 48;
    cfg.hidden_size = 4096;
    cfg.num_attention_heads = 64;
    cfg.num_key_value_heads = 8;
    cfg.num_global_key_value_heads = 4;
    cfg.layer_is_global[3] = false;
    for ([_]u32{ 0, 5, 11, 17, 23, 29, 35, 41, 47 }) |li| cfg.layer_is_global[li] = true;
    return cfg;
}

pub fn glmAssistantFixture() !model_mod.ModelConfig {
    return try model_parse.parseConfigFromJson(std.testing.allocator, arch_config.fixtureConfig("glm5") orelse arch_config.unbuilt_config);
}

pub const PinFx = struct {
    qwen: PinCfg,
    mimo: PinCfg,
    glm: PinCfg,
    dsv: PinCfg,
    no_nax: @import("sushi_device").Scope,

    // The NAX probe reads the device: the pins price the SIMD arm on every machine.
    pub fn init() !PinFx {
        const no_nax = @import("sushi_device").forceMatrix(false);
        errdefer no_nax.end();
        const a = std.testing.allocator;
        var qwen = try model_parse.parseConfigFromJson(a, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
        errdefer qwen.deinit(a);
        var mimo = try model_parse.parseConfigFromJson(a, arch_config.fixtureConfig("mimo2") orelse arch_config.unbuilt_config);
        errdefer mimo.deinit(a);
        var glm = try model_parse.parseConfigFromJson(a, arch_config.fixtureConfig("glm5") orelse arch_config.unbuilt_config);
        errdefer glm.deinit(a);
        var dsv = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
        if (comptime @hasField(arch_registry.Tag, "dsv41")) {
            dsv.setOwnConfig(try arch_registry.Mod(.dsv41).releaseOwn());
        }
        dsv.serve_defaults = arch_config.releaseServeDefaults("dsv41");
        dsv.max_position_embeddings = 1_048_576;
        // Pinned as a load pins them: unpinned, the bills read the live GPU.
        for ([_]*PinCfg{ &qwen, &mimo, &glm, &dsv }) |c| {
            c.pinned_context = 262_144;
            c.pinned_prefill_chunk = 2048;
        }
        return .{ .qwen = qwen, .mimo = mimo, .glm = glm, .dsv = dsv, .no_nax = no_nax };
    }

    pub fn deinit(self: *PinFx) void {
        self.no_nax.end();
        const a = std.testing.allocator;
        self.qwen.deinit(a);
        self.mimo.deinit(a);
        self.glm.deinit(a);
    }

    pub fn all(self: *PinFx) [4]*const PinCfg {
        return .{ &self.qwen, &self.mimo, &self.glm, &self.dsv };
    }
};

pub const LoadBillFixtures = struct {
    qwen: model_mod.ModelConfig,
    mimo: model_mod.ModelConfig,
    glm: model_mod.ModelConfig,

    pub fn init() !LoadBillFixtures {
        const a = std.testing.allocator;
        var qwen = try model_parse.parseConfigFromJson(a, @embedFile("../fixtures/model-configs/qwen4_exp.json"));
        errdefer qwen.deinit(a);
        var mimo = try model_parse.parseConfigFromJson(a, arch_config.fixtureConfig("mimo2") orelse arch_config.unbuilt_config);
        errdefer mimo.deinit(a);
        return .{ .qwen = qwen, .mimo = mimo, .glm = try model_parse.parseConfigFromJson(a, arch_config.fixtureConfig("glm5") orelse arch_config.unbuilt_config) };
    }

    pub fn deinit(self: *LoadBillFixtures) void {
        self.qwen.deinit(std.testing.allocator);
        self.mimo.deinit(std.testing.allocator);
        self.glm.deinit(std.testing.allocator);
    }
};

/// Pins the cache tiers a bill test is about. The defaults (no RAM tier, an SSD tier) bill differently:
/// SSD-first stages the writer's flush and a ringed arch bills its restore's coexistence.
pub const TierGuard = struct {
    disk_flag: ?@import("../prefix_policy.zig").DiskCacheAsk,
    mem_flag: ?@import("../prefix_policy.zig").RamCacheAsk,

    pub fn pin(ram: bool, disk: u64) TierGuard {
        const saved: TierGuard = .{
            .disk_flag = launch_state.shared().prefix_cache_disk_flag,
            .mem_flag = launch_state.shared().prefix_cache_mem_flag,
        };
        launch_state.shared().prefix_cache_mem_flag = if (ram)
            .{ .enabled = true, .bytes = launch_state.PREFIX_CACHE_MEM_DEFAULT, .source = .flag }
        else
            .{ .enabled = false, .bytes = 0, .source = .flag };
        launch_state.shared().prefix_cache_disk_flag = if (disk > 0)
            .{ .mode = .cap, .bytes = disk, .source = .flag }
        else
            .{ .mode = .off, .bytes = 0, .source = .flag };
        return saved;
    }

    pub fn restore(self: TierGuard) void {
        launch_state.shared().prefix_cache_disk_flag = self.disk_flag;
        launch_state.shared().prefix_cache_mem_flag = self.mem_flag;
    }
};

/// The generic admission bill for `qwen4ExpOomConfig`, minus the live-memory read a unit test cannot make.
pub fn oomBillFor(cfg: *const model_mod.ModelConfig, seq: u64, chunk: u64, terms: bills_mlx.PrefillRequestTerms) u64 {
    return bills_mlx.prefillMemoryNeeded(seq, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.kvBytesPerToken(), cfg.head_dim, cfg.prefillScoreHeadDim(), cfg.hidden_size, bills_policy.prefillFfnWidth(cfg), 8, chunk, cfg.prefillAttnKeys(seq), bills_mlx.prefillStreamBytesPerToken(cfg), bills_mlx.prefillDequantWeightBytes(cfg), terms) +
        bills_policy.qsaMaskBytes(cfg, @min(chunk, @max(seq, 1)), seq);
}

/// The widest width the adaptive chooser may take for a prompt on this config.
pub fn adaptCapFor(cfg: *const model_mod.ModelConfig, seq: u64) u32 {
    return bills_ledger.widthForRung(cfg, seq, bills_policy.PREFILL_CHUNK_LADDER[0]);
}

/// The live 768k scenario's checkout inputs, as the SSD-first lookup's up-front take reads them.
pub const CheckoutCase = struct {
    ssd_first: bool = true,
    move_enabled: bool = true,
    pending_disk: bool = false,
    entry_tokens: usize = 786_695,
    shared: usize = 786_695,
    has_slot: bool = true,

    /// The WarmPrefix the scheduler builds, with `will_donate` from restore-move's own predicate.
    pub fn warm(self: CheckoutCase, matched: u64, capacity: u64) bills_policy.WarmPrefix {
        return .{
            .matched_tokens = matched,
            .capacity_tokens = capacity,
            .will_donate = prefix_cache_mod.HotPrefixCache.upFrontTakeEligible(
                self.ssd_first,
                self.has_slot,
                self.move_enabled,
                self.pending_disk,
                self.entry_tokens,
                self.shared,
            ),
        };
    }
};

/// A test that parses an arch's config needs that arch in the build (`-Darchs`); without it the test skips.
pub fn archBuilt(comptime name: []const u8) bool {
    return @hasField(arch_registry.Tag, name);
}

pub const PinGot = struct {
    buf: [2048]u64 = undefined,
    n: usize = 0,

    pub fn add(self: *PinGot, v: anytype) void {
        self.buf[self.n] = switch (@typeInfo(@TypeOf(v))) {
            .bool => @intFromBool(v),
            .@"enum" => @backingInt(v),
            .optional => if (v) |x| @as(u64, @intCast(x)) else 0,
            else => @intCast(v),
        };
        self.n += 1;
    }

    pub fn slice(self: *const PinGot) []const u64 {
        return self.buf[0..self.n];
    }
};

pub fn pinEq(comptime name: []const u8, want: []const u64, got: []const u64) !void {
    std.testing.expectEqualSlices(u64, want, got) catch |err| {
        std.debug.print("pin {s} moved\n", .{name});
        return err;
    };
}

pub const pin_bits = [_]u64{ 8, 16 };

pub const pin_gib: u64 = 1 << 30;

pub fn pinWarms() [4]bills_policy.WarmPrefix {
    return .{
        .{},
        .{ .mtp_on = true },
        .{ .matched_tokens = 50_000, .capacity_tokens = 60_000, .will_donate = true },
        .{ .checkpoints = 4, .released = true, .thought = true, .mtp_on = true },
    };
}

const pin_archs = [_][]const u8{ "qwen4", "mimo2", "glm5", "dsv41" };

/// A pin lists one run of values per served pack, in `pin_archs` order, equal runs unless `lens` says otherwise. The runs
/// of an arch `-Darchs` leaves out are not checked; a build with none of them skips.
fn pinRows(comptime name: []const u8, want: []const u64, lens: ?[4]usize, cfgs: [4]*const PinCfg, comptime run: fn (*const PinCfg, *PinGot) void) !void {
    try testing.expect(lens != null or want.len % pin_archs.len == 0);
    var start: usize = 0;
    var checked: usize = 0;
    inline for (pin_archs, 0..) |arch, i| {
        const n = if (lens) |l| l[i] else want.len / pin_archs.len;
        if (archBuilt(arch)) {
            var got = PinGot{};
            run(cfgs[i], &got);
            try pinEq(name, want[start..][0..n], got.slice());
            checked += 1;
        }
        start += n;
    }
    try testing.expectEqual(want.len, start);
    if (checked == 0) return error.SkipZigTest;
}

pub fn pinConfigs(comptime name: []const u8, want: []const u64, comptime run: fn (*const PinCfg, *PinGot) void) !void {
    var fx = try PinFx.init();
    defer fx.deinit();
    try pinRows(name, want, null, fx.all(), run);
}

/// `pinConfigs` for a bill whose run adds a different number of values per pack.
pub fn pinConfigsRagged(comptime name: []const u8, want: []const u64, lens: [4]usize, comptime run: fn (*const PinCfg, *PinGot) void) !void {
    var fx = try PinFx.init();
    defer fx.deinit();
    try pinRows(name, want, lens, fx.all(), run);
}

pub fn pinLoadConfigs(comptime name: []const u8, want: []const u64, comptime run: fn (*const PinCfg, *PinGot) void) !void {
    var fx = try LoadBillFixtures.init();
    defer fx.deinit();
    var dsv = PinCfg{ .model_type = "deepseek_v41", .expert_streaming = true, .stream_mtp_head = true };
    if (comptime @hasField(arch_registry.Tag, "dsv41")) {
        dsv.setOwnConfig(try arch_registry.Mod(.dsv41).releaseOwn());
    }
    try pinRows(name, want, null, .{ &fx.qwen, &fx.mimo, &fx.glm, &dsv }, run);
}
