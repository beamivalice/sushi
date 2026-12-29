//! Hy4.1-Flash's launch face (the `flags` slot of `arch.zig`): its words for `--think`, the KV widths its latent cache
//! stores (`sushi-int8` `sym_i8_gs16` default or BF16), and the DFly2.1 MTP depth cap (`draft = 7`, `verify_width = 8`).
const kv_quant = @import("../kv_quant_config.zig");
const model = @import("../model.zig");
const flags = @import("../arch/flags.zig");
const hy4_config = @import("hy4_config.zig");
const drafter_rows = @import("../drafter_rows.zig");
const depth_bounds = @import("../mtp_depth_bounds.zig");
const arch_serve = @import("../arch/handle.zig");
const io_util = @import("../io_util.zig");
const log = @import("../log.zig");

/// Whether `SUSHI_HY4_PACKED_PREFILL=1` is set in the process environment (stateless, safe across units).
pub fn packedPrefillEnvOn() bool {
    return io_util.diagEnvOn("SUSHI_HY4_PACKED_PREFILL");
}

pub fn cacheGeometry(config: *const model.ModelConfig) flags.CacheGeometry {
    const c = hy4_config.ofPtr(config) orelse return .{};
    const ram = @import("hy4_ledger.zig").engramCacheRamBytes(config);
    return .{ .rows = c.engram.rows, .width = c.engram.rowBytes(), .min_rows = hy4_config.engram_cache_rows_min, .max_rows = hy4_config.engram_cache_rows_max, .auto_rows = hy4_config.engramCacheRowsCapWithEnv(ram, .{}) };
}

pub fn engramKind(config: *const model.ModelConfig) flags.EngramKind {
    const c = hy4_config.ofPtr(config) orelse return .none;
    return if (c.engram.n > 0) .rows else .none;
}

pub const think_rank = 1;
pub const think_help = "Hy4.1 Flash off|low|medium|high|xhigh|max (default high);\n";

/// Whether the latent cache stores `kv`: `sym_i8` gs=16 (the default, `--kv-quant 8`) or BF16 (`off`/`16`).
pub fn storesKv(kv: kv_quant.KVQuantConfig) bool {
    return kv.scheme == .off or (kv.scheme == .sym_i8 and kv.bits == 8 and kv.group_size == kv_quant.KVQuantConfig.sym_i8_group_size);
}

/// The `kv_quant` spellings the settings page may keep for this arch: the ones `storesKv` takes.
pub const kv_quant_choices = [_][]const u8{ "off", "0", "16", "8" };

/// Default KV quantization for Hy4.1-flash: `sym_i8` gs=16 on `c[512]` + BF16 `k_pe[64]` (`704 B/tok/layer`).
pub const default_kv_quant: kv_quant.KVQuantConfig = kv_quant.KVQuantConfig.symI8();

/// A saved width the cache cannot store is ignored with this line; a launch flag naming one is refused with it.
pub fn kvQuantRequestRefusal(kv: kv_quant.KVQuantConfig) ?[]const u8 {
    if (storesKv(kv)) return null;
    return "Hy4.1-Flash's latent cache supports kv_quant 8 (sym_i8_gs16) or off (BF16).";
}

pub const max_verify_drafts: u32 = hy4_config.verify_rows_max - 1;

/// Maximum DFly2.1 draft count supported on this Hy4.1-Flash config, bounded by `dfly.draft` and verify width (`8`).
pub fn mtpDepthCap(config: *const model.ModelConfig) ?flags.MtpDepthCap {
    const c = hy4_config.ofPtr(config) orelse return null;
    if (c.dfly.draft == 0) return null;
    if (c.dfly.draft > max_verify_drafts) {
        return .{ .max_depth = max_verify_drafts, .label = "hy_v4_flash's verify window" };
    }
    return .{ .max_depth = c.dfly.draft, .label = "hy_v4_flash's DFly2.1 block" };
}

pub const serve = struct {
    pub fn loadLines(config: *const model.ModelConfig, _: arch_serve.LoadLog) void {
        const cap = mtpDepthCap(config) orelse return;
        if (config.drafterOn() and depth_bounds.shared().active.explicit()) {
            const range = drafter_rows.Range.of(depth_bounds.shared().active, cap.max_depth);
            log.info("[spec] DFly2.1 verifies {d}..{d} rows a round (--mtp-min-depth/--mtp-max-depth)\n", .{ range.min_rows, range.max_rows });
        }
    }
};
