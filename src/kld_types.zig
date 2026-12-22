//! Shared KLD data types (`Command`, `Options`, `Out`, `Loaded`) split out of `src/kld.zig`
//! so `src/arch/vtable.zig`, `src/arch/offline.zig`, and architecture units never pull
//! `src/kld.zig` (which imports `model_load/*`, `cli_error.zig`, `kld_fixture.zig`, etc.).
const std = @import("std");
const model_mod = @import("model.zig");
const model_settings_mod = @import("model_settings.zig");
const model_weights = @import("model_weights.zig");
const chat_mod = @import("chat.zig");
const tokenizer_mod = @import("text/tokenizer.zig");
const trunk = @import("trunk.zig");
const loop_spec = @import("loop_spec.zig");
const wired_pin = @import("wired_pin.zig");
const flag_value = @import("flag_value.zig");

pub const Command = enum { capture, compare };

pub const Options = struct {
    command: Command = .capture,
    help: bool = false,
    model_dir: []const u8 = "",
    prompts: []const u8 = "",
    out_dir: []const u8 = "",
    fixture: []const u8 = "",
    json_out: []const u8 = "",
    label: []const u8 = "sushi",
    tokens: u32 = 64,
    top_k: u32 = 10,
    limit: u32 = 0,
    no_template: bool = false,
    ctx_size: u32 = 0,
    /// Dense, not the serving default: the teacher adds no quantization of its own.
    kv_quant_config: trunk.KVQuantConfig = trunk.KVQuantConfig.dense,
    /// `--kv-quant` was given: the launch refusals judge a width the user asked for, never the dense default.
    kv_quant_given: bool = false,
    /// `--qwen-gdn 16` stores the GDN state in bf16, so a student arm can be scored against the f32 teacher.
    qwen_gdn_f32: bool = true,
    /// DeepSeek only, compare only: the student drops this many routed experts a layer by the pack's usage list.
    drop_expert: u16 = 0,
    memory_budget_tenths: u32 = 0,
    memory_budget_bytes: u64 = 0,
    weight_budget_tenths: u32 = 0,
    weight_budget_bytes: u64 = 0,
    ssd_budget_bytes: u64 = 0,
    /// Host Engram memory-budget tier (tenths of GiB) for layer-major capture: the expert cache is pinned to `ssd_budget_bytes = floor`, so this carries the tier the host caches were sized against.
    engram_memory_budget_tenths: u32 = 0,
    /// Layer-major capture pins `ssd_budget_bytes = floor` and must ignore any saved `model-settings.json` budget keys.
    ignore_model_settings_budget: bool = false,
    /// A Flash-Next model reads its n-gram table from the BF16 shards of this checkpoint instead of its own table.
    ngram_bf16_dir: []const u8 = "",
    ssd_prefetch: ?model_mod.SsdPrefetchMode = null,
    engram: flag_value.TableCacheFlags = .{},
    pick_tolerance: f32 = 0,
    cache_bias: ?model_settings_mod.ExpertCacheBias = null,
    wired_mode: ?wired_pin.Mode = null,
    wired_margin_bytes: ?u64 = null,
    /// `--mtp` / `--no-mtp`; null = not given (the head stays off).
    mtp: ?bool = null,
    resident_calibration: bool = false,
    /// `SUSHI_HIDDEN_OUT`: capture appends each prompt forward's block boundaries here.
    hidden_out: []const u8 = "",
    /// `SUSHI_IMATRIX_OUT`: a native GLM capture also accumulates the experts' imatrix and writes it here.
    imatrix_out: []const u8 = "",
    /// Layer-major: the imatrix covers only the first N windows (0 = all); later windows still run for the boundaries.
    imatrix_windows: u32 = 0,
    /// Native GLM teacher capture: windows run in batches, layer by layer (resumable).
    layer_major: bool = false,
    /// Windows per layer-major batch; 0 = chosen from the budget.
    batch_windows: u32 = 0,
    /// Layer-major: while this file exists the capture idles after its current batch.
    pause_file: []const u8 = "",
    /// `--no-head-rows` (layer-major capture only): omit `calib/head-in.{bf16,f32}` (default: enabled).
    no_head_rows: bool = false,
    /// Force Sushi Cooler on supported architectures even in `builtin.is_test` builds (e.g. encoder capture).
    force_cooler: bool = false,
    /// Skip Cooler warmup probes in `builtin.is_test` builds (light throwaway loads in encoder tests).
    test_skip_warm: bool = false,
    /// Looped-reasoning launch flags (`--loop [<dir>|off]`, `--no-loop`, `--loop-depth`, `--loopcd-omega`,
    /// `--loopcd-ref`, `--loop-exit-cos`) shared with `sushi serve` (`cli_flags.LaunchArgs.loop`).
    loop: loop_spec.LoopSpec = .{},
    /// `--think` / `--no-think`: the thinking state both the rendered prompt and every scored forward carry.
    /// Null = not given, which is `false` — the state every existing teacher fixture was captured in, so an
    /// unflagged `kld` run stays bit-for-bit unchanged. `--think` turns it on so `--loopcd-omega > 0` fires.
    think: ?bool = null,
    /// `--no-logits` (capture only): skip writing `logits.f32` while still computing exact NLL, PPL, and entropy.
    no_logits: bool = false,
    /// Repeatable `--loop-sweep <spec>` specs (inline comma-separated arms or `@<file>`).
    loop_sweep_buf: [64][]const u8 = undefined,
    loop_sweep_len: usize = 0,

    pub fn loopSweepSpecs(self: *const Options) []const []const u8 {
        return self.loop_sweep_buf[0..self.loop_sweep_len];
    }
};

pub const Out = struct {
    silent: bool = false,

    pub fn print(self: *Out, comptime fmt: []const u8, args: anytype) void {
        if (self.silent) return;
        var buf: [32 * 1024]u8 = undefined;
        const line = std.fmt.bufPrint(&buf, fmt, args) catch return;
        writeAllFd(1, line) catch return;
    }

    fn writeAllFd(fd: std.posix.fd_t, bytes: []const u8) !void {
        var off: usize = 0;
        while (off < bytes.len) {
            const rc = std.c.write(fd, bytes.ptr + off, bytes.len - off);
            if (rc > 0) {
                off += @intCast(rc);
            } else if (rc < 0) {
                const e = std.posix.errno(rc);
                if (e == .INTR) continue;
                return error.WriteFailed;
            } else {
                return error.WriteFailed;
            }
        }
    }
};

pub const Loaded = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    config: model_mod.ModelConfig,
    tok: tokenizer_mod.Tokenizer,
    chat_config: chat_mod.ChatConfig,
    weights: model_weights.Weights,
    xfm: trunk.Trunk,

    pub fn deinit(self: *Loaded) void {
        const allocator = self.allocator;
        self.xfm.deinit();
        self.weights.deinit();
        self.chat_config.deinit();
        self.tok.deinit();
        @import("arch/offline.zig").afterUnload(&self.config);
        self.config.deinit(allocator);
        allocator.destroy(self);
    }
};
