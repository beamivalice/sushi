const std = @import("std");
const tune_types = @import("tune/tune_types.zig");
const host = @import("tensor_host");
const codecs_call = @import("codecs/call.zig");
const pair_search = codecs_call.pair_search;
const format = @import("sushi_trellis").format;
const calib = @import("core/calib.zig");
const qwen4 = @import("arch/qwen4_call.zig");
const driver = qwen4;
const pool = @import("core/pool.zig");
const encode = codecs_call.encode;
const codebook_tables = @import("sushi_trellis").codebook_tables;
const rate_plan = @import("pipeline/rate_plan.zig");
const gpu_factor = codecs_call.gpu_factor;
const source = @import("core/source.zig");
const dsv41 = @import("arch/dsv41_call.zig");
const hy4 = @import("arch/hy4_call.zig");
const mistral5 = @import("arch/mistral5_call.zig");
const stq_tensor = codecs_call.stq_tensor;
const expectError = @import("core/test_expect.zig").expectError;

pub const version = "sushi-encoder-1";
const capture_budget_bytes: u64 = 8 << 30;

pub const ArgError = error{
    MissingSubcommand,
    UnknownSubcommand,
    UnknownFlag,
    MissingFlagValue,
    BadFlagValue,
    MissingTuneSource,
    MissingTunePlan,
    MissingTuneWork,
    MissingModel,
    MissingAdapter,
    MissingOut,
    MissingM5Prompts,
    MissingM5Capture,
    CalibFileMissing,
    RatePlanFileMissing,
    TargetNoneWithBoundaries,
    CodebookTableMismatch,
    TrunkCodebookNeedsStq,
    TrunkKNeedsStq,
    TrunkCodebookUnsupported,
    TrunkCodebookTableUnsupported,
    Pair1WindowNot16,
    Pair1RateUnsupported,
    Pair1DrafterRateUnsupported,
    CalibWindowsMissing,
    CalibSourceConflict,
    FisherSourceConflict,
    FisherSourceRequired,
    FisherDirectoryRequired,
    MissingIn,
    MissingStq,
    MissingProbeInputs,
};

pub const Subcommand = enum {
    top,
    pack,
    quant,
    dequant,
    verify,
    fold,
    fold_loop,
    fold_dspark,
    pack_mistral5,
    pack_mistral5_stq,
    backfill_mistral5_tokens,
    probe_mistral5_stq,
    vision_mistral5,
    tune,
};

pub const PackOptions = struct {
    model: []const u8 = "",
    out: []const u8 = "",
    experts_n: u32 = 40,
    expert_codebook: format.Codebook = .pair1,
    expert_codebook_table: ?*const codebook_tables.Table = null,
    /// Null when the command line does not say: `--trunk stq` then takes SPEC1 `spec1-w15`.
    trunk_codebook: ?format.Codebook = null,
    trunk_codebook_table: ?*const codebook_tables.Table = null,
    /// The trunk codec after the defaults and the refusals (`trunkDecode`).
    trunk_decode: format.Decode = (qwen4.Stq{}).decode,
    /// With `--trunk stq`, the rate of the trunk banks (`--trunk-k`); `lm_head` stays K6.
    trunk_rate: format.Rate = (qwen4.Stq{}).rate,
    trunk_k_given: bool = false,
    /// The drafter's bank rate (`--drafter-k`): DeepSeek-V4.1's DSpark trunk; null: the trunk's.
    drafter_rate: ?format.Rate = null,
    /// DeepSeek-V4.1 only: the DSpark stages' routed-expert rate (`--drafter-experts-k`); null: the converter's own.
    drafter_experts_n: ?u32 = null,
    /// Hy4.1-Flash only: ViT linear projection codec (`--vision-codec fast8|bf16`, default `fast8`).
    vision_codec: ?hy4.VisionCodec = null,
    /// Hy4.1-Flash only: Engram table codec (`--engram-codec sym_i8|bf16`, default `sym_i8`).
    engram_codec: ?hy4.EngramCodec = null,
    hy4_range: ?struct { lo: u32, hi: u32 } = null,
    identity_hessian: bool = false,
    window: format.Window = .w16,
    window_given: bool = false,
    calib: []const u8 = "",
    calib_tokens: u32 = 65536,
    calib_ids: []const u8 = "",
    /// A DeepSeek-V4.1 or Hy4.1-Flash calibration capture's `calib/` directory.
    capture: []const u8 = "",
    calib_windows: []const u8 = "",
    rate_plan: []const u8 = "",
    trunk_from: []const u8 = "",
    trunk: driver.TrunkMode = .gptq,
    trunk_given: bool = false,
    fisher_dir: []const u8 = "",
    fisher_swiglu: bool = false,
    fisher_config: @import("core/fisher.zig").ScaleConfig = .{},
    target_boundaries: []const u8 = "",
    /// null when the command line does not say: `--target-boundaries` then implies the compensated target.
    target: ?Target = null,
    resuming: bool = false,
    /// Overlap trunk CPU prep and async shard I/O across layers (default true; opt out with `--single-buffer`).
    double_buffer: bool = true,
    embed_bits: ?u32 = null,
    trunk_bits: ?u32 = null,
    trunk_group: ?u32 = null,
    batch: u32 = 16,
    factor_precision: gpu_factor.Precision = .f64,
    pair1_i8_aware: pair_search.Pair1I8Aware = .blend,
    pin_pass: u32 = encode.default_pin_pass,
    layer_cooldown: u32 = 0,
    cpu_threads: ?u32 = null,
};

pub const QuantOptions = struct {
    stq: stq_tensor.Options = .{ .mode = .quantize },
    pair1_i8_aware: pair_search.Pair1I8Aware = .blend,
    include_buf: [16][]const u8 = undefined,
    include_len: usize = 0,
    exclude_buf: [16][]const u8 = undefined,
    exclude_len: usize = 0,
    rules_buf: [32]stq_tensor.Rule = undefined,
    rules_len: usize = 0,
};

pub const DequantOptions = struct {
    stq: stq_tensor.Options = .{ .mode = .dequantize },
};

pub const VerifyOptions = struct {
    stq: stq_tensor.Options = .{ .mode = .verify },
};

pub const FoldLoopOptions = struct {
    dsv41: dsv41.LoopFoldOptions = .{ .pack_dir = "" },
    /// Qwen4 (`qwen4_exp`/`qwen4_moe`) arm of `bento fold loop` (auto-detected from
    /// `<pack-dir>/config.json` `model_type` at dispatch; shares pack/loop/out args).
    qwen4: qwen4.LoopFoldOptions = .{ .pack_dir = "" },
    max_tokens_given: bool = false,
    expert_cache_given: bool = false,
};

pub const FoldDsparkOptions = struct {
    dsv41: dsv41.DsparkFoldOptions = .{ .pack_dir = "", .adapter_dir = "" },
};

pub const PackMistral5Options = struct {
    model: []const u8 = "",
    out: []const u8 = "",
    m5: mistral5.Options = .{},
};

pub const PackMistral5StqOptions = struct {
    model: []const u8 = "",
    out: []const u8 = "",
    capture: []const u8 = "",
    resuming: bool = false,
    m5: mistral5.Options = .{ .embed_codec = .fast6_g1, .output_codec = .fast6_g1 },
    rates: mistral5.PlanOptions = .{},
    layer_range: ?mistral5.LayerRange = null,
    pair1_i8_aware: pair_search.Pair1I8Aware = .blend,
};

pub const BackfillMistral5TokensOptions = struct {
    model: []const u8 = "",
    prompts: []const u8 = "",
    capture: []const u8 = "",
};

pub const VisionMistral5Options = struct {
    model: []const u8 = "",
    workers: usize = (mistral5.Options{}).workers,
};

pub const Command = union(enum) {
    help: Subcommand,
    pack: PackOptions,
    quant: QuantOptions,
    dequant: DequantOptions,
    verify: VerifyOptions,
    fold_loop: FoldLoopOptions,
    fold_dspark: FoldDsparkOptions,
    pack_mistral5: PackMistral5Options,
    pack_mistral5_stq: PackMistral5StqOptions,
    backfill_mistral5_tokens: BackfillMistral5TokensOptions,
    probe_mistral5_stq: mistral5.ProbeOptions,
    vision_mistral5: VisionMistral5Options,
    tune: tune_types.TuneConfig,

    pub fn subcommand(self: Command) Subcommand {
        return switch (self) {
            .help => |sub| sub,
            .pack => .pack,
            .quant => .quant,
            .dequant => .dequant,
            .verify => .verify,
            .fold_loop => .fold_loop,
            .fold_dspark => .fold_dspark,
            .pack_mistral5 => .pack_mistral5,
            .pack_mistral5_stq => .pack_mistral5_stq,
            .backfill_mistral5_tokens => .backfill_mistral5_tokens,
            .probe_mistral5_stq => .probe_mistral5_stq,
            .vision_mistral5 => .vision_mistral5,
            .tune => .tune,
        };
    }

    pub fn isHelp(self: Command) bool {
        return self == .help;
    }

    pub fn pair1I8Aware(self: Command) pair_search.Pair1I8Aware {
        return switch (self) {
            .pack => |p| p.pair1_i8_aware,
            .quant => |q| q.pair1_i8_aware,
            .pack_mistral5_stq => |m| m.pair1_i8_aware,
            else => .blend,
        };
    }
};

pub const Target = enum { none, compensated };

pub const Diag = struct { flag: []const u8 = "", subcommand: Subcommand = .top };

const Flag = enum { model, out, experts_k, expert_codebook, expert_codebook_table, trunk_codebook, trunk_codebook_table, trunk_k, drafter_k, drafter_experts_k, vision_codec, engram_codec, layer_range, window, calib, calib_tokens, calib_ids, calib_windows, capture, rate_plan, trunk, trunk_from, fisher_dir, fisher_power, fisher_max_ratio, target, target_boundaries, embed_bits, trunk_bits, trunk_group, batch, factor_precision, pair1_i8_aware, pin_pass, layer_cooldown, cpu_threads };

pub const value_flags = [_]struct { []const u8, Flag }{
    .{ "--model", .model },
    .{ "--out", .out },
    .{ "--experts-k", .experts_k },
    .{ "--expert-codebook", .expert_codebook },
    .{ "--expert-codebook-table", .expert_codebook_table },
    .{ "--trunk-codebook", .trunk_codebook },
    .{ "--trunk-codebook-table", .trunk_codebook_table },
    .{ "--trunk-k", .trunk_k },
    .{ "--drafter-k", .drafter_k },
    .{ "--drafter-experts-k", .drafter_experts_k },
    .{ "--vision-codec", .vision_codec },
    .{ "--engram-codec", .engram_codec },
    .{ "--layer-range", .layer_range },
    .{ "--window", .window },
    .{ "--pair1-window", .window },
    .{ "--calib", .calib },
    .{ "--calib-tokens", .calib_tokens },
    .{ "--calib-ids", .calib_ids },
    .{ "--capture", .capture },
    .{ "--calib-windows", .calib_windows },
    .{ "--rate-plan", .rate_plan },
    .{ "--trunk", .trunk },
    .{ "--trunk-from", .trunk_from },
    .{ "--fisher-dir", .fisher_dir },
    .{ "--fisher-power", .fisher_power },
    .{ "--fisher-max-ratio", .fisher_max_ratio },
    .{ "--target", .target },
    .{ "--target-boundaries", .target_boundaries },
    .{ "--embed-bits", .embed_bits },
    .{ "--trunk-bits", .trunk_bits },
    .{ "--trunk-group", .trunk_group },
    .{ "--batch", .batch },
    .{ "--factor-precision", .factor_precision },
    .{ "--pair1-i8-aware", .pair1_i8_aware },
    .{ "--pin-pass", .pin_pass },
    .{ "--layer-cooldown", .layer_cooldown },
    .{ "--cpu-threads", .cpu_threads },
};

pub const switch_flags = [_][]const u8{ "--resume", "--identity-hessian", "--fisher-swiglu", "--fisher-down-only", "--single-buffer", "--help", "-h" };

pub const min_calib_tokens: u32 = 2048;
pub const max_batch: u32 = 64;

pub const USAGE =
    \\bento — standalone zero-MLX Zig+Metal converter for Sushi packs
    \\
    \\usage:
    \\  bento <command> [options]
    \\
    \\commands:
    \\  pack         Convert a source checkpoint (DeepSeek-V4.1, Hy4.1-Flash, Qwen4) into a Sushi STQ pack
    \\  quant        Quantize 2D/3D .safetensors tensors to STQ (SPEC1 or PAIR1)
    \\  dequant      Reconstruct STQ .safetensors back to BF16, F16, or F32
    \\  verify       Measure per-tensor and weighted NMSE of STQ tensors against a source
    \\  fold         Fold a LoRA loop or DSpark adapter into STQ weights (loop, dspark)
    \\  tune         Tune a pack against a captured teacher plan
    \\  pack-mistral5-stq  Pack Mistral 5 PAIR1 experts (default 2.00 bpw)
    \\  probe-mistral5-stq  Estimate full-pack KLD from committed PAIR1 layers
    \\  pack-mistral5    Convert a Mistral 5 checkpoint
    \\  backfill-mistral5-tokens  Rebuild calibration token IDs on CPU
    \\  vision-mistral5  Quantize Mistral 5 vision matrices in place
    \\
    \\options:
    \\  -h, --help      Print this text (or `bento <command> --help` for command flags)
    \\  -V, --version   Print version information
    \\
;

pub const USAGE_TUNE =
    \\usage: bento tune --pack DIR --source DIR --plan DIR [--work DIR] [--out DIR]
    \\  --mode run|preflight|probe|write   Default run requires --work. Write needs only --pack, --work and --out.
    \\  --which auto|best|final|best-scored|eigen-swa   Auto chooses lowest-KL improvement, otherwise final.
    \\  --groups ebnhgr   e experts, b banks, n norms/sinks, h mixes, g group scales, r router (default ebn)
    \\  --epochs N --max-steps N (per epoch, 0 unlimited) --evals-per-epoch N --seed N
    \\  --lr F --trunk-lr F --norm-lr F --group-scale-lr F --router-lr F
    \\  --weight-decay F --lr-schedule cosine|constant --cotangent-target F --eigen-swa
    \\  --min-expert-tokens N --soft-coverage-tau F --coverage-stride N
    \\  --batch-tokens N --eval-batch-tokens N --val-windows N --head-chunk N
    \\  --checkpoint-every N --min-free-gb F (0 disables) --resident-codes-gb F (0 streams)
    \\  --dp-world N --dp-rank N --dp-master HOST:PORT --dp-timeout SECONDS
    \\  --probe-window N --json-out FILE --help
    \\
;

pub const USAGE_PACK =
    \\usage:
    \\  bento pack --model <dir> --out <dir> [options]
    \\
    \\  Converts a DeepSeek-V4.1, Hy4.1-Flash or Qwen4 source checkpoint (BF16,
    \\  FP8 block, or MXFP4) into a Sushi STQ pack: routed experts in PAIR1 or
    \\  SPEC1, and every other tensor in the format that model's packs serve. Any
    \\  other architecture or format is refused by name.
    \\
    \\options:
    \\  --model <dir>         source checkpoint directory
    \\  --out <dir>           new pack directory; refused when it already holds
    \\                        files, except with --resume
    \\  --experts-k <K>       routed-expert rate in bits per weight, 1.5 to 4 for v1,
    \\                        2 to 5 for W18 v3, up to 8 for spec1, in 0.125 steps (default
    \\                        2.5); with --rate-plan, the rate of every layer the
    \\                        plan does not name
    \\  --rate-plan <file>    per-expert gate/up and down rates per layer (JSON);
    \\                        a layer is written as rate groups
    \\  --expert-codebook <name>
    \\                        routed-expert codebook: pair1 (default) or spec1
    \\                        (stq-pair1 / stq-spec1 aliases accepted); pair1
    \\                        decodes two weights from one codeword
    \\  --expert-codebook-table <name>
    \\                        named codebook table: pair1-w16-v1 (default for
    \\                        pair1), pair1-w18-v3, spec1-w16, or spec1-w15
    \\  --trunk-codebook <name>
    \\                        with --trunk stq, the trunk and lm_head codec:
    \\                        spec1 (default, the only one the trunk serves)
    \\  --trunk-codebook-table <name>
    \\                        with --trunk stq, the trunk's table (default
    \\                        spec1-w15, the only one the trunk serves)
    \\  --trunk-k <4|5|6>     with --trunk stq, the rate of the trunk banks in bits
    \\                        per weight (default 4); lm_head is always K6
    \\  --drafter-k <4|5|6>   Drafter bits per weight for DeepSeek-V4.1 DSpark
    \\                        (defaults to trunk rate) or Hy4.1-Flash DFly
    \\                        (default 4, output projection fixed at 6)
    \\  --layer-range <lo-hi> Hy4.1-Flash, inclusive 0-41 (also lo..hi).
    \\                        Use a complete capture on each host. Assemble
    \\                        shards and --resume without a range to finalize.
    \\  --identity-hessian    Hy4.1-Flash only, skip required --capture for
    \\                        testing with identity Hessians
    \\  --drafter-experts-k <K>
    \\                        DeepSeek-V4.1 only: the rate of DSpark's routed
    \\                        experts on the same PAIR1 table (default 2)
    \\  --vision-codec <fast8|bf16>
    \\                        Hy4.1-Flash only: ViT linear projection codec (default fast8)
    \\  --engram-codec <sym_i8|bf16>
    \\                        Hy4.1-Flash only: Engram table codec (default sym_i8)
    \\  --window <n>          trellis search window, 12 to 16 (default 16)
    \\  --pair1-window <16|18|16+18|auto>  W18 uses K2.75..4 on v1, K2..5 on v3
    \\  --calib <file>        calibration text (default: a built-in 64k-token mix
    \\                        of prose and code)
    \\  --calib-tokens <n>    calibration tokens, at least 2048 (default 65536)
    \\  --calib-ids <file>    calibration token ids (little-endian u32), cut into
    \\                        the windows of --calib-windows (JSON lengths)
    \\  --calib-windows <file>
    \\  --capture <dir>       Hy4.1-Flash or DeepSeek-V4.1 layer-major
    \\                        calibration capture (rows, routes and trunk sums);
    \\                        DeepSeek experts default to PAIR1, trunk SPEC1 at
    \\                        --trunk-k (default 4), the head K6
    \\  --trunk <mode>        how the trunk's linears are rounded: gptq (default)
    \\                        rounds each by GPTQ on its inputs as the quantized
    \\                        model computes them, layer by layer, in the
    \\                        layout of --trunk-from, else at --trunk-bits and
    \\                        --trunk-group; stored takes them from --trunk-from
    \\                        as they are; rtn rounds each to nearest; stq rounds
    \\                        to SPEC1
    \\  --trunk-from <dir>    take every non-expert tensor from this pack (its
    \\                        config's quantization), routers reordered to the
    \\                        rate groups; its width is the pack's, so it
    \\                        refuses --trunk-bits and --trunk-group, and a pack
    \\                        written with a rate plan is refused (not with
    \\                        --trunk stq, which keeps its experts as stored)
    \\  --fisher-dir <dir>    per-layer output Fishers (fisher-LL.npz): routed
    \\                        experts take Fisher-weighted output scales
    \\  --fisher-swiglu       DeepSeek-V4.1 local gate/up Fisher from capture
    \\                        (with --fisher-dir, requires --fisher-down-only)
    \\  --fisher-power <f>    Fisher exponent in (0, 0.5] (default 0.25)
    \\  --fisher-max-ratio <f> clamp centered factor to [1/f, f] for f >= 1
    \\                        (default unclamped, 1 restores native scales)
    \\  --fisher-down-only    apply --fisher-dir only to down projections
    \\  --target <t>          none (default) or compensated: routed experts round
    \\                        toward the BF16 model's layer, its inputs computed
    \\                        in the run one boundary at a time
    \\  --target-boundaries <dir>
    \\                        the compensated target with the BF16 model's stored
    \\                        layer inputs over the same calibration
    \\                        (boundary-LL.u16) instead; refused beside
    \\                        --target none
    \\  --embed-bits <4|8>    DeepSeek-V4.1 affine embedding bits (default 4)
    \\  --trunk-bits <n>      trunk affine bits: 2, 3, 4, 5, 6 or 8 (default: the
    \\                        width the model's packs serve); --trunk gptq rounds
    \\                        2, 4 and 8 only
    \\  --trunk-group <n>     trunk affine group size: 32, 64 or 128 (default: the
    \\                        group the model's packs serve)
    \\  --batch <n>           experts quantized together per bank, 1 to 64 (default
    \\                        16); the pack bytes do not depend on it
    \\  --factor-precision <p>
    \\                        Hessian factor: 64 on the CPU in float64 (default), or 32
    \\                        on the GPU in float32 (faster, changes the pack bytes)
    \\  --pair1-i8-aware <mode> PAIR1 search objective: blend (default), pure, or off
    \\  --pin-pass <A>        positions on each side of the wrap that the search's
    \\                        first pass covers, a multiple of 16 from 16 to 128
    \\                        (default 64; 128 is the full pass); pair1 counts
    \\                        pairs, half as many; changes the pack bytes
    \\  --layer-cooldown <s>  seconds to rest, CPU and GPU idle, after each layer so
    \\                        the chassis cools (default 0, no rest); the pack
    \\                        bytes do not depend on it
    \\  --cpu-threads <n>     cap on the CPU threads the encoder's pools use, at
    \\                        least 1; above the core count it is the core count
    \\                        (default: all cores); the pack bytes do not
    \\                        depend on it
    \\  --resume              continue an interrupted conversion in --out
    \\  --single-buffer       DeepSeek-V4.1 only: disable inter-layer double-buffered
    \\                        trunk prep and async shard writes (lower RAM; the pack
    \\                        bytes do not depend on it)
    \\  -h, --help            print this text
    \\
;

pub const USAGE_QUANT =
    \\usage:
    \\  bento quant --in <file|dir> --out <file|dir> [options]
    \\
    \\  Architecture-agnostic STQ quantizer for any .safetensors file or sharded
    \\  directory. 2D/3D floating tensors matching the filter are padded to
    \\  multiples of 128 and quantized on Metal GPU; all other tensors pass
    \\  through untouched.
    \\
    \\options:
    \\  --in <file|dir>         source .safetensors file or directory
    \\  --out <file|dir>        output .safetensors file or directory
    \\  --k <K>                 bits per weight in 0.125 steps (default 4), spec1 1.5 to 8, pair1 1 to 5
    \\  --codebook <name>       spec1 (default) or pair1 (stq- prefix accepted)
    \\  --codebook-table <name> spec1-w16, spec1-w15, pair1-v2 (PAIR1 default), pair1-w16-v1, or pair1-w18-v3
    \\  --window <12..16>       trellis window (default 16)
    \\  --pair1-window <16|18|16+18|auto>   v2 defaults to auto (W18 from K3), v3 requires W18
    \\  --tile-order <order>    pair-major (default, 16 KiB aligned .trellis_pm) or pack (.trellis)
    \\  --pair1-i8-aware <mode> PAIR1 search objective: blend (default), pure, or off
    \\  --pin-pass <16..128>    search pin-pass width (default 64)
    \\  --hessians <file|dir>   optional .safetensors (or dir of per-shard files) of [in,in] / [E,in,in] Grams (default: fast H=I)
    \\  --k-rule <glob>=<spec>  per-tensor override: <K>[:<codebook>[:<table>]] or skip (repeatable, up to 32; last match wins)
    \\  --recipe <file>         JSON mixed-precision rules file (applied before --k-rule overrides)
    \\  --include <glob>        only quantize matching tensor names (repeatable, up to 16)
    \\  --exclude <glob>        skip matching tensor names (repeatable, up to 16)
    \\  --min-numel <n>         minimum tensor elements to quantize (default 16384)
    \\  --no-transpose          treat 2D/3D tensors as [in,out] instead of PyTorch [out,in]
    \\  --seed <n>              Hadamard sign seed (default 0)
    \\  -h, --help              print this text
    \\
;

pub const USAGE_DEQUANT =
    \\usage:
    \\  bento dequant --in <stq> --out <file|dir> [--dtype bf16|f16|f32]
    \\
    \\  Reconstructs STQ tensors from a .safetensors file or sharded directory
    \\  back to dense floating-point weights; non-STQ tensors pass through.
    \\
    \\options:
    \\  --in <file|dir>         STQ .safetensors file or directory
    \\  --out <file|dir>        output .safetensors file or directory
    \\  --dtype <bf16|f16|f32>  output floating-point dtype (default bf16)
    \\  -h, --help              print this text
    \\
;

pub const USAGE_VERIFY =
    \\usage:
    \\  bento verify --in <src> --stq <stq>
    \\
    \\  Measures per-tensor and element-weighted NMSE of an STQ .safetensors
    \\  file or directory against its unquantized source.
    \\
    \\options:
    \\  --in <file|dir>         source .safetensors file or directory
    \\  --stq <file|dir>        STQ .safetensors file or directory to check
    \\  -h, --help              print this text
    \\
;

pub const USAGE_FOLD =
    \\usage:
    \\  bento fold <subcommand> [options]
    \\
    \\subcommands:
    \\  loop         Fold a LoRA loop adapter into a DeepSeek-V4.1 or Qwen4 pack's trunk
    \\  dspark       Fold a DSpark adapter into a DeepSeek-V4.1 pack's drafter
    \\
    \\options:
    \\  -h, --help   Print this text (or `bento fold <subcommand> --help`)
    \\
;

pub const USAGE_FOLD_LOOP =
    \\usage:
    \\  bento fold loop --pack <dir> [options]
    \\
    \\  Folds a LoRA loop adapter into a DeepSeek-V4.1 or Qwen4 pack's core and
    \\  coda trunk banks via calibrated LDLQ (`folded_trunk.safetensors`).
    \\
    \\options:
    \\  --pack <dir>          target Sushi pack directory (or positional; --model alias)
    \\  --loop <dir>          loop adapter directory (default: `<pack>/loop`)
    \\  --base-model <dir>    source checkpoint directory for full-precision base weights
    \\  --calib <file>        calibration text file for Gram capture
    \\  --out <path>          output safetensors path (default: `<loop>/folded_trunk.safetensors`)
    \\  --rate <n>            SPEC1 rate n = 16*K (default 80, i.e. K5)
    \\  --max-tokens <N>      calibration token budget for Gram capture
    \\  --pin-pass <16..128>  trellis search pin-pass width (default 64)
    \\  --expert-cache-gb <G> expert cache budget in GiB for Gram capture (default 16)
    \\  -h, --help            print this text
    \\
;

pub const USAGE_FOLD_DSPARK =
    \\usage:
    \\  bento fold dspark --pack <dir> --adapter <dir> [options]
    \\
    \\  Folds a DSpark LoRA adapter into a DeepSeek-V4.1 pack's MTP drafter
    \\  (`folded_dspark.safetensors`).
    \\
    \\options:
    \\  --pack <dir>          target DeepSeek-V4.1 pack directory (or positional; --model alias)
    \\  --adapter <dir>       DSpark adapter directory
    \\  --loop <dir>          optional loop adapter directory
    \\  --base-model <dir>    source checkpoint directory for full-precision base weights
    \\  --grams <file>        optional precomputed Grams .safetensors (default: identity)
    \\  --out <path>          output safetensors path
    \\  --rate <n>            SPEC1 rate n = 16*K (default 80, i.e. K5)
    \\  --block-size <B>      override drafter block size (0 = inherit base pack)
    \\  --pin-pass <16..128>  trellis search pin-pass width (default 64)
    \\  -h, --help            print this text
    \\
;

pub fn usageFor(sub: Subcommand) []const u8 {
    return switch (sub) {
        .top => USAGE,
        .pack => USAGE_PACK,
        .quant => USAGE_QUANT,
        .dequant => USAGE_DEQUANT,
        .verify => USAGE_VERIFY,
        .fold => USAGE_FOLD,
        .fold_loop => USAGE_FOLD_LOOP,
        .fold_dspark => USAGE_FOLD_DSPARK,
        .tune => USAGE_TUNE,
        .backfill_mistral5_tokens => "bento backfill-mistral5-tokens --model <dir> --prompts <jsonl> --capture <calib-dir>\n",
        .probe_mistral5_stq =>
        \\bento probe-mistral5-stq --partial <dir> --base <lossless-pack> --ref <teacher-dir>
        \\  [--capture <Fisher-dir>] [--sushi <path>] [--baseline-kld <f64>]
        \\  [--ctx-size <u32>] [--out-json <path>] [--keep-tmp]
        \\Uses committed shards only. Defaults to sibling sushi or PATH, context 2048,
        \\and trunk KLD 0.0052 (FAST6-G1 Nano). Runs a GPU comparison in sushi.
        \\Status uses projected growth over baseline (WATCH above 1%, HIGH_DRIFT above 3%).
        \\
        ,
        .pack_mistral5_stq =>
        \\bento pack-mistral5-stq --model <source> --out <dir> --capture <calib-dir>
        \\  [--workers N] [--resume] [--embed-codec fast6_g1] [--output-codec fast6_g1]
        \\  [--trunk-codec fast6_g1] [--vision-codec fast8]
        \\  [--target-bpw <float>] [--rates <bpw,...>] [--floor-max-frac <float>]
        \\  [--w1-bonus <float>] [--scrub-floor auto|on|off]
        \\  [--layer-range <start>..<end>]
        \\Target averages W1 and W2 over live weights (2.00–4.00, default 2.00).
        \\Rates accepts 2–21 strictly increasing PAIR1 grid values (1.5–4.0 in 0.125 steps).
        \\Floor-max-frac caps the per-layer share of floor-rate experts (0–1, default 0.30).
        \\W1 bonus requests the gap above W2 (0–2.5 in 0.25 steps, default 0.5); W1/W2 splits
        \\snap to the PAIR1 grid while preserving each expert's mean rate. Use 0 for symmetric banks.
        \\Scrub floor defaults on for Flash 2.40 only. At >=50% or >=25% dead
        \\channels, require the highest or second-highest layer rate respectively.
        \\Layer range (1-based inclusive, e.g. 19..37 or 35) packs only those layer
        \\shards at exact shard indices and exits before writing params/index so
        \\shards can be merged into a primary run via --resume.
        \\Resume checks source, capture and rates before reusing completed shards.
        \\
        ,
        .pack_mistral5 =>
        \\bento pack-mistral5 --model <source> --out <empty-dir> [--workers N]
        \\  [--trunk-codec fast6_g1|fast8] [--output-codec fast8|bf16|fast6_g1] [--embed-codec fast8|fast6_g1] [--vision-codec fast8|bf16]
        \\Defaults are fast6_g1 for trunk, fast8 for output and vision, and 4 workers (1–128).
        \\
        ,
        .vision_mistral5 =>
        \\bento vision-mistral5 --model <pack-dir> [--workers N]
        \\Repack vision matrices to FAST8 in place. Workers default to 4 (1–128).
        \\
        ,
    };
}

fn subcommandLabel(sub: Subcommand) []const u8 {
    return switch (sub) {
        .top => "",
        .pack => "pack",
        .quant => "quant",
        .dequant => "dequant",
        .verify => "verify",
        .fold => "fold",
        .fold_loop => "fold loop",
        .fold_dspark => "fold dspark",
        .tune => "tune",
        .backfill_mistral5_tokens => "backfill-mistral5-tokens",
        .pack_mistral5 => "pack-mistral5",
        .pack_mistral5_stq => "pack-mistral5-stq",
        .probe_mistral5_stq => "probe-mistral5-stq",
        .vision_mistral5 => "vision-mistral5",
    };
}

/// Accepts bare `pair1`/`spec1` as well as `stq-pair1`/`stq-spec1` aliases;
/// refuses retired codebooks (`mcg`, `mul1`, `std1`, `exl3-*`, `stq-std1`, `alpha`).
fn parseCodec(text: []const u8) ?format.Codebook {
    const bare = if (std.mem.startsWith(u8, text, "stq-")) text["stq-".len..] else text;
    const cb = format.Codebook.fromName(bare) orelse return null;
    return switch (cb) {
        .spec1, .pair1 => cb,
        .std1, .mcg, .mul1, .alpha => null,
    };
}

fn parseExpertsN(text: []const u8) ?u32 {
    const rate = stq_tensor.parseRateText(text) orelse return null;
    return if (encode.runnableRate(rate)) rate.n else null;
}

fn parseTable(text: []const u8, standalone: bool) ?*const codebook_tables.Table {
    const t = codebook_tables.lookup(text) orelse return null;
    return if (encode.tableSearchableAny(t) and (standalone or t.decodable())) t else null;
}

/// What `--trunk stq` can round and the engine serves: SPEC1 `spec1-w15`, the only table with a row at the head's K6.
const trunk_codec = format.Codebook.spec1;
const trunk_table_name = "spec1-w15";

fn trunkDecode(o: PackOptions) ArgError!format.Decode {
    const given = o.trunk_codebook != null or o.trunk_codebook_table != null;
    if (given and o.trunk != .stq) return error.TrunkCodebookNeedsStq;
    const cb = o.trunk_codebook orelse trunk_codec;
    if (cb != trunk_codec) return error.TrunkCodebookUnsupported;
    const table = o.trunk_codebook_table orelse codebook_tables.lookup(trunk_table_name).?;
    if (table.codebook != cb) return error.CodebookTableMismatch;
    if (!std.mem.eql(u8, table.name, trunk_table_name)) return error.TrunkCodebookTableUnsupported;
    return .{ .codebook = cb, .window = table.window, .table = codebook_tables.index(table) };
}

fn parseTrunkK(text: []const u8) ?format.Rate {
    if (std.mem.eql(u8, text, "4")) return .{ .n = 64 };
    if (std.mem.eql(u8, text, "5")) return .{ .n = 80 };
    if (std.mem.eql(u8, text, "6")) return .{ .n = 96 };
    return null;
}

fn parseTrunkBits(text: []const u8) ?u32 {
    const v = std.fmt.parseInt(u32, text, 10) catch return null;
    return switch (v) {
        2, 3, 4, 5, 6, 8 => v,
        else => null,
    };
}

fn parseTrunkGroup(text: []const u8) ?u32 {
    const v = std.fmt.parseInt(u32, text, 10) catch return null;
    return switch (v) {
        32, 64, 128 => v,
        else => null,
    };
}

fn parseFactorPrecision(text: []const u8) ?gpu_factor.Precision {
    if (std.mem.eql(u8, text, "64")) return .f64;
    if (std.mem.eql(u8, text, "32")) return .f32;
    return null;
}

fn tuneValue(comptime T: type, value: []const u8) ArgError!T {
    if (T == []const u8) return value;
    if (T == tune_types.GroupMask) return T.parse(value) catch error.BadFlagValue;
    if (T == tune_types.ExportWhich) {
        if (std.mem.eql(u8, value, "best-scored")) return .best_scored;
        if (std.mem.eql(u8, value, "best_scored")) return error.BadFlagValue;
        if (std.mem.eql(u8, value, "eigen-swa")) return .eigen_swa;
        if (std.mem.eql(u8, value, "eigen_swa")) return error.BadFlagValue;
    }
    if (T == ?f64) return try tuneValue(f64, value);
    return switch (@typeInfo(T)) {
        .@"enum" => std.meta.stringToEnum(T, value) orelse error.BadFlagValue,
        .int => std.fmt.parseInt(T, value, 10) catch error.BadFlagValue,
        .float => blk: {
            const f = std.fmt.parseFloat(T, value) catch return error.BadFlagValue;
            if (!std.math.isFinite(f) or f < 0) return error.BadFlagValue;
            break :blk f;
        },
        else => unreachable,
    };
}

fn parseTuneArgs(args: []const []const u8, diag: ?*Diag) ArgError!Command {
    if (diag) |d| d.subcommand = .tune;
    var cfg = tune_types.TuneConfig{};
    var i: usize = 0;
    flags: while (i < args.len) : (i += 1) {
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--help") or std.mem.eql(u8, flag, "-h")) {
            return .{ .help = .tune };
        }
        if (std.mem.eql(u8, flag, "--eigen-swa")) {
            cfg.eigen_swa = true;
            continue :flags;
        }
        if (diag) |d| d.flag = flag;
        // Each entry names the flag, destination field and whether zero is forbidden.
        inline for (.{
            .{ "--pack", "pack_dir", false },
            .{ "--source", "source_dir", false },
            .{ "--plan", "plan_dir", false },
            .{ "--work", "work_dir", false },
            .{ "--out", "out_dir", false },
            .{ "--json-out", "json_out", false },
            .{ "--dp-master", "dp_master", false },
            .{ "--mode", "mode", false },
            .{ "--which", "export_which", false },
            .{ "--groups", "groups", false },
            .{ "--lr-schedule", "lr_schedule", false },
            .{ "--dp-world", "dp_world", true },
            .{ "--dp-rank", "dp_rank", false },
            .{ "--dp-timeout", "dp_timeout_s", true },
            .{ "--epochs", "epochs", true },
            .{ "--max-steps", "max_steps", false },
            .{ "--evals-per-epoch", "evals_per_epoch", true },
            .{ "--lr", "lr", true },
            .{ "--trunk-lr", "trunk_lr", true },
            .{ "--norm-lr", "norm_lr", true },
            .{ "--group-scale-lr", "group_scale_lr", true },
            .{ "--router-lr", "router_lr", true },
            .{ "--weight-decay", "weight_decay", false },
            .{ "--soft-coverage-tau", "soft_coverage_tau", false },
            .{ "--min-expert-tokens", "min_expert_tokens", false },
            .{ "--coverage-stride", "coverage_stride", true },
            .{ "--cotangent-target", "cotangent_target", true },
            .{ "--batch-tokens", "batch_tokens", true },
            .{ "--eval-batch-tokens", "eval_batch_tokens", true },
            .{ "--val-windows", "val_windows", true },
            .{ "--head-chunk", "head_chunk", true },
            .{ "--checkpoint-every", "checkpoint_every", false },
            .{ "--seed", "seed", false },
            .{ "--min-free-gb", "min_free_gb", false },
            .{ "--resident-codes-gb", "resident_codes_gb", false },
            .{ "--probe-window", "probe_window", false },
        }) |spec| {
            if (std.mem.eql(u8, flag, spec[0])) {
                const dst = &@field(&cfg, spec[1]);
                dst.* = try tuneValue(@TypeOf(dst.*), try nextValue(args, &i, flag, diag));
                if (spec[2] and dst.* == 0) return error.BadFlagValue;
                if (comptime std.mem.eql(u8, spec[1], "dp_master")) _ = @import("tune/tune_dp.zig").masterSeparator(cfg.dp_master) catch return error.BadFlagValue;
                if (cfg.dp_timeout_s > 9e12 or (cfg.resident_codes_gb orelse 0) >= 0x1p34) return error.BadFlagValue;
                continue :flags;
            }
        }
        return error.UnknownFlag;
    }
    if (cfg.dp_rank >= cfg.dp_world) {
        if (diag) |d| d.flag = "--dp-rank";
        return error.BadFlagValue;
    }
    if (cfg.dp_world > 1 and cfg.dp_master.len == 0) {
        if (diag) |d| d.flag = "--dp-master";
        return error.BadFlagValue;
    }
    if (diag) |d| d.flag = "";
    if (cfg.pack_dir.len == 0) return error.MissingModel;
    if (cfg.mode == .write and cfg.out_dir.len == 0) return error.MissingOut;
    if (cfg.mode != .write and cfg.source_dir.len == 0) return error.MissingTuneSource;
    if (cfg.mode != .write and cfg.plan_dir.len == 0) return error.MissingTunePlan;
    if ((cfg.mode == .write or cfg.mode == .run) and cfg.work_dir.len == 0) return error.MissingTuneWork;
    return .{ .tune = cfg };
}

fn parseProbe(args: []const []const u8, diag: ?*Diag) ArgError!Command {
    if (diag) |d| d.subcommand = .probe_mistral5_stq;
    var p = mistral5.ProbeOptions{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const f = args[i];
        if (diag) |d| d.flag = f;
        if (std.mem.eql(u8, f, "--help") or std.mem.eql(u8, f, "-h")) return .{ .help = .probe_mistral5_stq };
        if (std.mem.eql(u8, f, "--keep-tmp")) {
            p.keep = true;
        } else if (std.mem.eql(u8, f, "--ctx-size")) {
            p.ctx = std.fmt.parseInt(u32, try nextValue(args, &i, f, diag), 10) catch return error.BadFlagValue;
            if (p.ctx == 0) return error.BadFlagValue;
        } else if (std.mem.eql(u8, f, "--baseline-kld")) {
            p.baseline = std.fmt.parseFloat(f64, try nextValue(args, &i, f, diag)) catch return error.BadFlagValue;
            if (!std.math.isFinite(p.baseline) or p.baseline < 0) return error.BadFlagValue;
        } else if (std.mem.eql(u8, f, "--partial")) {
            p.partial = try nextValue(args, &i, f, diag);
        } else if (std.mem.eql(u8, f, "--base")) {
            p.base_dir = try nextValue(args, &i, f, diag);
        } else if (std.mem.eql(u8, f, "--ref")) {
            p.ref = try nextValue(args, &i, f, diag);
        } else if (std.mem.eql(u8, f, "--capture")) {
            p.capture = try nextValue(args, &i, f, diag);
        } else if (std.mem.eql(u8, f, "--sushi")) {
            p.sushi = try nextValue(args, &i, f, diag);
        } else if (std.mem.eql(u8, f, "--out-json")) {
            p.out_json = try nextValue(args, &i, f, diag);
        } else return error.UnknownFlag;
    }
    if (diag) |d| d.flag = "";
    if (p.partial.len == 0 or p.base_dir.len == 0 or p.ref.len == 0) return error.MissingProbeInputs;
    return .{ .probe_mistral5_stq = p };
}

fn parseMistral5(args: []const []const u8, diag: ?*Diag, sub: Subcommand) ArgError!Command {
    if (diag) |d| d.subcommand = sub;
    var model: []const u8 = "";
    var out: []const u8 = "";
    var capture: []const u8 = "";
    var prompts: []const u8 = "";
    var resuming = false;
    var m5 = mistral5.Options{};
    var rates = mistral5.PlanOptions{};
    var layer_range: ?mistral5.LayerRange = null;
    const backfill = sub == .backfill_mistral5_tokens;
    const stq = sub == .pack_mistral5_stq;
    if (stq) {
        m5.embed_codec = .fast6_g1;
        m5.output_codec = .fast6_g1;
    }
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--help") or std.mem.eql(u8, flag, "-h")) return .{ .help = sub };
        if (diag) |d| d.flag = flag;
        if (std.mem.eql(u8, flag, "--model")) {
            model = try nextValue(args, &i, flag, diag);
        } else if (backfill) {
            if (std.mem.eql(u8, flag, "--prompts")) {
                prompts = try nextValue(args, &i, flag, diag);
            } else if (std.mem.eql(u8, flag, "--capture")) {
                capture = try nextValue(args, &i, flag, diag);
            } else return error.UnknownFlag;
        } else if (std.mem.eql(u8, flag, "--workers")) {
            m5.workers = std.fmt.parseInt(usize, try nextValue(args, &i, flag, diag), 10) catch return error.BadFlagValue;
            if (m5.workers == 0 or m5.workers > 128) return error.BadFlagValue;
        } else if (sub == .vision_mistral5) return error.UnknownFlag else if (stq and std.mem.eql(u8, flag, "--resume")) {
            resuming = true;
        } else if (stq and std.mem.eql(u8, flag, "--target-bpw")) {
            const target = std.fmt.parseFloat(f64, try nextValue(args, &i, flag, diag)) catch return error.BadFlagValue;
            if (!(target >= 2 and target <= 4) or @round(target * 100) / 100 != target) return error.BadFlagValue;
            rates.target_tenths = @round(target * 100) / 10;
        } else if (stq and std.mem.eql(u8, flag, "--rates")) {
            const raw = try nextValue(args, &i, flag, diag);
            const plan_mod = @import("arch/mistral5_stq_plan.zig");
            var buf: [plan_mod.grid.len]u8 = undefined;
            var n_rates: usize = 0;
            var it = std.mem.splitScalar(u8, raw, ',');
            while (it.next()) |tok| {
                if (tok.len == 0 or n_rates >= buf.len) return error.BadFlagValue;
                const bpw = std.fmt.parseFloat(f64, tok) catch return error.BadFlagValue;
                if (!(bpw >= 1.5 and bpw <= 4.0) or @round(bpw * 8) != bpw * 8) return error.BadFlagValue;
                buf[n_rates] = @intFromFloat(@round(bpw * 16));
                n_rates += 1;
            }
            rates.setRates(buf[0..n_rates]) catch return error.BadFlagValue;
        } else if (stq and std.mem.eql(u8, flag, "--floor-max-frac")) {
            const frac = std.fmt.parseFloat(f64, try nextValue(args, &i, flag, diag)) catch return error.BadFlagValue;
            if (!std.math.isFinite(frac) or std.math.signbit(frac) or frac < 0 or frac > 1) return error.BadFlagValue;
            rates.floor_max_frac = frac;
        } else if (stq and std.mem.eql(u8, flag, "--scrub-floor")) {
            rates.scrub_floor = std.meta.stringToEnum(mistral5.ScrubFloor, try nextValue(args, &i, flag, diag)) orelse return error.BadFlagValue;
        } else if (stq and std.mem.eql(u8, flag, "--w1-bonus")) {
            const bonus = std.fmt.parseFloat(f64, try nextValue(args, &i, flag, diag)) catch return error.BadFlagValue;
            if (!(bonus >= 0 and bonus <= 2.5) or @round(bonus * 4) != bonus * 4) return error.BadFlagValue;
            rates.w1_bonus_n = @intFromFloat(bonus * 16);
        } else if (stq and std.mem.eql(u8, flag, "--capture")) {
            capture = try nextValue(args, &i, flag, diag);
        } else if (stq and std.mem.eql(u8, flag, "--layer-range")) {
            const raw = try nextValue(args, &i, flag, diag);
            if (std.mem.indexOf(u8, raw, "..")) |dot| {
                const lo = std.fmt.parseInt(usize, raw[0..dot], 10) catch return error.BadFlagValue;
                const hi = std.fmt.parseInt(usize, raw[dot + 2 ..], 10) catch return error.BadFlagValue;
                if (lo == 0 or lo > hi) return error.BadFlagValue;
                layer_range = .{ .start = lo, .end = hi };
            } else {
                const one = std.fmt.parseInt(usize, raw, 10) catch return error.BadFlagValue;
                if (one == 0) return error.BadFlagValue;
                layer_range = .{ .start = one, .end = one };
            }
        } else if (std.mem.eql(u8, flag, "--embed-codec")) {
            m5.embed_codec = std.meta.stringToEnum(mistral5.DenseCodec, try nextValue(args, &i, flag, diag)) orelse return error.BadFlagValue;
        } else if (std.mem.eql(u8, flag, "--out")) {
            out = try nextValue(args, &i, flag, diag);
        } else if (std.mem.eql(u8, flag, "--trunk-codec")) {
            m5.trunk_codec = std.meta.stringToEnum(mistral5.DenseCodec, try nextValue(args, &i, flag, diag)) orelse return error.BadFlagValue;
        } else if (std.mem.eql(u8, flag, "--vision-codec") or std.mem.eql(u8, flag, "--output-codec")) {
            const codec = std.meta.stringToEnum(mistral5.OutputCodec, try nextValue(args, &i, flag, diag)) orelse return error.BadFlagValue;
            if (std.mem.eql(u8, flag, "--vision-codec")) {
                if (codec == .fast6_g1) return error.BadFlagValue;
                m5.vision_codec = codec;
            } else m5.output_codec = codec;
        } else return error.UnknownFlag;
        if (diag) |d| d.flag = "";
    }
    if (model.len == 0) return error.MissingModel;
    return switch (sub) {
        .backfill_mistral5_tokens => blk: {
            if (prompts.len == 0) return error.MissingM5Prompts;
            if (capture.len == 0) return error.MissingM5Capture;
            break :blk .{ .backfill_mistral5_tokens = .{ .model = model, .prompts = prompts, .capture = capture } };
        },
        .vision_mistral5 => .{ .vision_mistral5 = .{ .model = model, .workers = m5.workers } },
        .pack_mistral5 => blk: {
            if (out.len == 0) return error.MissingOut;
            break :blk .{ .pack_mistral5 = .{ .model = model, .out = out, .m5 = m5 } };
        },
        .pack_mistral5_stq => blk: {
            if (out.len == 0) return error.MissingOut;
            if (capture.len == 0) return error.MissingM5Capture;
            if (m5.embed_codec != .fast6_g1 or m5.output_codec != .fast6_g1 or m5.trunk_codec != .fast6_g1 or m5.vision_codec != .fast8) return error.BadFlagValue;
            if (rates.rates_len > 0) {
                const cfg = rates.config(false);
                const r = cfg.rateList();
                const target_units: u64 = @intFromFloat(@round(cfg.target_tenths * 10) * 16);
                const max_units = @as(u64, r[r.len - 1]) * 100;
                const eff_min = if (cfg.floor_max_frac == 0) r[1] else r[0];
                const min_units = @as(u64, eff_min) * 100;
                if (target_units > max_units or target_units < min_units or (target_units == @as(u64, r[0]) * 100 and cfg.floor_max_frac < 1.0)) {
                    if (diag) |d| d.flag = "--rates";
                    return error.BadFlagValue;
                }
            }
            break :blk .{ .pack_mistral5_stq = .{
                .model = model,
                .out = out,
                .capture = capture,
                .resuming = resuming,
                .m5 = m5,
                .rates = rates,
                .layer_range = layer_range,
                .pair1_i8_aware = .blend,
            } };
        },
        else => unreachable,
    };
}

/// `bento fold <loop|dspark> ...`
fn parseFoldArgs(args: []const []const u8, diag: ?*Diag) ArgError!Command {
    if (diag) |d| d.subcommand = .fold;
    if (args.len == 0) return error.MissingSubcommand;
    if (std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "-h")) return .{ .help = .fold };
    if (std.mem.eql(u8, args[0], "loop")) return parseFoldLoopArgs(args[1..], diag);
    if (std.mem.eql(u8, args[0], "dspark")) return parseFoldDsparkArgs(args[1..], diag);
    return error.UnknownSubcommand;
}

/// Shared value extractor for all `bento` verbs: refuses missing values, flag-like next tokens
/// (`--*` or `-h`, matching `flag_value.follows`), and empty strings (`""`).
fn nextValue(args: []const []const u8, i: *usize, flag: []const u8, diag: ?*Diag) ArgError![]const u8 {
    if (i.* + 1 >= args.len) {
        if (diag) |d| d.flag = flag;
        return error.MissingFlagValue;
    }
    const v = args[i.* + 1];
    if (std.mem.startsWith(u8, v, "--") or std.mem.eql(u8, v, "-h")) {
        if (diag) |d| d.flag = flag;
        return error.MissingFlagValue;
    }
    if (v.len == 0) {
        if (diag) |d| d.flag = flag;
        return error.BadFlagValue;
    }
    i.* += 1;
    return v;
}

/// `bento fold loop --pack <dir> [--loop <dir>] [--base-model <src-dir>] [--calib <path>] [--out <path>] [--rate <n>] [--max-tokens <N>] [--pin-pass <A>]`
fn parseFoldLoopArgs(args: []const []const u8, diag: ?*Diag) ArgError!Command {
    if (diag) |d| d.subcommand = .fold_loop;
    var o = FoldLoopOptions{};
    var pack_given = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) return .{ .help = .fold_loop };
        if (a.len == 0) {
            if (diag) |d| d.flag = a;
            return error.BadFlagValue;
        }
        if (!std.mem.startsWith(u8, a, "-")) {
            if (pack_given) {
                if (diag) |d| d.flag = a;
                return error.UnknownFlag;
            }
            o.dsv41.pack_dir = a;
            o.qwen4.pack_dir = a;
            pack_given = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--pack") or std.mem.eql(u8, a, "--model")) {
            if (pack_given) {
                if (diag) |d| d.flag = a;
                return error.UnknownFlag;
            }
            const v = try nextValue(args, &i, a, diag);
            o.dsv41.pack_dir = v;
            o.qwen4.pack_dir = v;
            pack_given = true;
        } else if (std.mem.eql(u8, a, "--loop")) {
            const v = try nextValue(args, &i, a, diag);
            o.dsv41.loop_dir = v;
            o.qwen4.loop_dir = v;
        } else if (std.mem.eql(u8, a, "--base-model")) {
            o.dsv41.base_model_dir = try nextValue(args, &i, a, diag);
        } else if (std.mem.eql(u8, a, "--calib")) {
            const v = try nextValue(args, &i, a, diag);
            o.dsv41.calib_path = v;
            o.qwen4.calib_path = v;
        } else if (std.mem.eql(u8, a, "--out")) {
            const v = try nextValue(args, &i, a, diag);
            o.dsv41.out_path = v;
            o.qwen4.out_path = v;
        } else if (std.mem.eql(u8, a, "--rate")) {
            const v = try nextValue(args, &i, a, diag);
            const rn = std.fmt.parseInt(u32, v, 10) catch {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            };
            if (!encode.runnableRate(.{ .n = rn }) or !encode.searchable(dsv41.trunk_dec, .{ .n = rn })) {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            }
            o.dsv41.rate = .{ .n = rn };
            o.qwen4.rate = .{ .n = rn };
        } else if (std.mem.eql(u8, a, "--max-tokens")) {
            const v = try nextValue(args, &i, a, diag);
            const mt = std.fmt.parseInt(u32, v, 10) catch {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            };
            if (mt == 0) {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            }
            o.dsv41.max_tokens = mt;
            o.max_tokens_given = true;
        } else if (std.mem.eql(u8, a, "--pin-pass")) {
            const v = try nextValue(args, &i, a, diag);
            const pp = std.fmt.parseInt(u32, v, 10) catch {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            };
            if (!encode.validPinPass(pp)) {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            }
            o.dsv41.pin_pass = pp;
            o.qwen4.pin_pass = pp;
        } else if (std.mem.eql(u8, a, "--expert-cache-gb")) {
            const v = try nextValue(args, &i, a, diag);
            const gb = std.fmt.parseInt(u64, v, 10) catch {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            };
            if (gb == 0 or gb > 256) {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            }
            o.dsv41.expert_cache_bytes = gb << 30;
            o.expert_cache_given = true;
        } else {
            if (diag) |d| d.flag = a;
            return error.UnknownFlag;
        }
    }
    if (o.dsv41.pack_dir.len == 0) return error.MissingModel;
    return .{ .fold_loop = o };
}

/// `bento fold dspark --pack <dir> --adapter <adapter-dir> [--loop <dir>] [--base-model <src-dir>] [--grams <grams.safetensors>] [--out <path>] [--rate <n>] [--block-size <B>] [--pin-pass <A>]`
fn parseFoldDsparkArgs(args: []const []const u8, diag: ?*Diag) ArgError!Command {
    if (diag) |d| d.subcommand = .fold_dspark;
    var o = FoldDsparkOptions{};
    var pack_given = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) return .{ .help = .fold_dspark };
        if (a.len == 0) {
            if (diag) |d| d.flag = a;
            return error.BadFlagValue;
        }
        if (!std.mem.startsWith(u8, a, "-")) {
            if (pack_given) {
                if (diag) |d| d.flag = a;
                return error.UnknownFlag;
            }
            o.dsv41.pack_dir = a;
            pack_given = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--pack") or std.mem.eql(u8, a, "--model")) {
            if (pack_given) {
                if (diag) |d| d.flag = a;
                return error.UnknownFlag;
            }
            o.dsv41.pack_dir = try nextValue(args, &i, a, diag);
            pack_given = true;
        } else if (std.mem.eql(u8, a, "--adapter")) {
            o.dsv41.adapter_dir = try nextValue(args, &i, a, diag);
        } else if (std.mem.eql(u8, a, "--loop")) {
            o.dsv41.loop_dir = try nextValue(args, &i, a, diag);
        } else if (std.mem.eql(u8, a, "--base-model")) {
            o.dsv41.base_model_dir = try nextValue(args, &i, a, diag);
        } else if (std.mem.eql(u8, a, "--grams")) {
            o.dsv41.grams_path = try nextValue(args, &i, a, diag);
        } else if (std.mem.eql(u8, a, "--out")) {
            o.dsv41.out_path = try nextValue(args, &i, a, diag);
        } else if (std.mem.eql(u8, a, "--rate")) {
            const v = try nextValue(args, &i, a, diag);
            const rn = std.fmt.parseInt(u32, v, 10) catch {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            };
            if (!encode.runnableRate(.{ .n = rn }) or !encode.searchable(dsv41.trunk_dec, .{ .n = rn })) {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            }
            o.dsv41.rate = .{ .n = rn };
        } else if (std.mem.eql(u8, a, "--block-size")) {
            const v = try nextValue(args, &i, a, diag);
            const bs = std.fmt.parseInt(u32, v, 10) catch {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            };
            if (bs > dsv41.max_dspark_block) {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            }
            o.dsv41.block_size = bs;
        } else if (std.mem.eql(u8, a, "--pin-pass")) {
            const v = try nextValue(args, &i, a, diag);
            const pp = std.fmt.parseInt(u32, v, 10) catch {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            };
            if (!encode.validPinPass(pp)) {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            }
            o.dsv41.pin_pass = pp;
        } else {
            if (diag) |d| d.flag = a;
            return error.UnknownFlag;
        }
    }
    if (o.dsv41.pack_dir.len == 0) return error.MissingModel;
    if (o.dsv41.adapter_dir.len == 0) return error.MissingAdapter;
    return .{ .fold_dspark = o };
}

fn parsePairModeEq(a: []const u8, diag: ?*Diag, dst: *pair_search.Pair1I8Aware) ArgError!bool {
    const flag = "--pair1-i8-aware";
    if (!std.mem.startsWith(u8, a, flag ++ "=")) return false;
    dst.* = std.meta.stringToEnum(pair_search.Pair1I8Aware, a[flag.len + 1 ..]) orelse {
        if (diag) |d| d.flag = flag;
        return error.BadFlagValue;
    };
    return true;
}

fn parsePairMode(args: []const []const u8, i: *usize, diag: ?*Diag, dst: *pair_search.Pair1I8Aware) ArgError!bool {
    const flag = "--pair1-i8-aware";
    const a = args[i.*];
    if (try parsePairModeEq(a, diag, dst)) return true;
    if (!std.mem.eql(u8, a, flag)) return false;
    const v = try nextValue(args, i, a, diag);
    dst.* = std.meta.stringToEnum(pair_search.Pair1I8Aware, v) orelse {
        if (diag) |d| d.flag = flag;
        return error.BadFlagValue;
    };
    return true;
}

/// `bento quant`: architecture-agnostic STQ tensor quantizer (SPEC1 or PAIR1).
fn parseWindow(flag: []const u8, value: []const u8) ?format.Window {
    const pair = std.mem.eql(u8, flag, "--pair1-window");
    if (pair and (std.mem.eql(u8, value, "16+18") or std.mem.eql(u8, value, "auto"))) return .w16_18;
    const w = std.fmt.parseInt(i64, value, 10) catch return null;
    if (w < 12 or (!pair and w > 16) or (pair and w != 16 and w != 18)) return null;
    return format.Window.fromBits(w);
}

fn parseQuantArgs(args: []const []const u8, diag: ?*Diag) ArgError!Command {
    if (diag) |d| d.subcommand = .quant;
    var o = QuantOptions{};
    var cb: format.Codebook = .spec1;
    var table: ?*const codebook_tables.Table = null;
    var win: format.Window = .w16;
    var win_given = false;
    var n: u32 = 64;

    var pair_flag = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (try parsePairMode(args, &i, diag, &o.pair1_i8_aware)) continue;
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) return .{ .help = .quant };
        if (std.mem.eql(u8, a, "--no-transpose")) {
            o.stq.transpose = false;
            continue;
        }
        if (std.mem.eql(u8, a, "--in")) {
            o.stq.in_path = try nextValue(args, &i, a, diag);
        } else if (std.mem.eql(u8, a, "--out")) {
            o.stq.out_path = try nextValue(args, &i, a, diag);
        } else if (std.mem.eql(u8, a, "--hessians")) {
            o.stq.hessians_path = try nextValue(args, &i, a, diag);
        } else if (std.mem.eql(u8, a, "--recipe")) {
            o.stq.recipe_path = try nextValue(args, &i, a, diag);
        } else if (std.mem.eql(u8, a, "--k-rule")) {
            const v = try nextValue(args, &i, a, diag);
            if (o.rules_len >= o.rules_buf.len) {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            }
            o.rules_buf[o.rules_len] = stq_tensor.parseRuleSpec(v) catch {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            };
            o.rules_len += 1;
        } else if (std.mem.eql(u8, a, "--k")) {
            const v = try nextValue(args, &i, a, diag);
            n = if (stq_tensor.parseRateText(v)) |rate| rate.n else {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            };
        } else if (std.mem.eql(u8, a, "--codebook")) {
            const v = try nextValue(args, &i, a, diag);
            cb = parseCodec(v) orelse {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            };
        } else if (std.mem.eql(u8, a, "--codebook-table")) {
            const v = try nextValue(args, &i, a, diag);
            table = parseTable(v, true) orelse {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            };
        } else if (std.mem.eql(u8, a, "--window") or std.mem.eql(u8, a, "--pair1-window")) {
            const v = try nextValue(args, &i, a, diag);
            pair_flag = std.mem.eql(u8, a, "--pair1-window");
            win = parseWindow(a, v) orelse {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            };
            win_given = true;
        } else if (std.mem.eql(u8, a, "--tile-order")) {
            const v = try nextValue(args, &i, a, diag);
            if (std.mem.eql(u8, v, "pair-major") or std.mem.eql(u8, v, "pair_major")) {
                o.stq.tile_order = .pair_major;
            } else if (std.mem.eql(u8, v, "pack")) {
                o.stq.tile_order = .pack;
            } else {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            }
        } else if (std.mem.eql(u8, a, "--pin-pass")) {
            const v = try nextValue(args, &i, a, diag);
            const pp = std.fmt.parseInt(u32, v, 10) catch {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            };
            if (!encode.validPinPass(pp)) {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            }
            o.stq.pin_pass = pp;
        } else if (std.mem.eql(u8, a, "--min-numel")) {
            const v = try nextValue(args, &i, a, diag);
            o.stq.min_numel = std.fmt.parseInt(usize, v, 10) catch {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            };
        } else if (std.mem.eql(u8, a, "--seed")) {
            const v = try nextValue(args, &i, a, diag);
            o.stq.seed = std.fmt.parseInt(u64, v, 10) catch {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            };
        } else if (std.mem.eql(u8, a, "--include")) {
            const v = try nextValue(args, &i, a, diag);
            if (o.include_len >= o.include_buf.len) {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            }
            o.include_buf[o.include_len] = v;
            o.include_len += 1;
        } else if (std.mem.eql(u8, a, "--exclude")) {
            const v = try nextValue(args, &i, a, diag);
            if (o.exclude_len >= o.exclude_buf.len) {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            }
            o.exclude_buf[o.exclude_len] = v;
            o.exclude_len += 1;
        } else {
            if (diag) |d| d.flag = a;
            return error.UnknownFlag;
        }
    }

    if (o.stq.in_path.len == 0) return error.MissingIn;
    if (o.stq.out_path.len == 0) return error.MissingOut;

    if (pair_flag and cb != .pair1) return error.BadFlagValue;
    o.stq.rate = .{ .n = n };
    o.stq.implicit_pair_table = cb == .pair1 and table == null;
    o.stq.implicit_pair_window = cb == .pair1 and !win_given;
    o.stq.dec = stq_tensor.resolveDecodeSpec(o.stq.rate, cb, if (table) |tb| tb.name else "", if (win_given) win else null) catch |err| return switch (err) {
        error.Pair1WindowNot16 => error.Pair1WindowNot16,
        error.Pair1RateUnsupported => error.Pair1RateUnsupported,
        error.CodebookTableMismatch => error.CodebookTableMismatch,
        else => error.BadFlagValue,
    };
    for (o.rules_buf[0..o.rules_len]) |r| {
        if (r.skip) continue;
        _ = stq_tensor.resolveRuleSpec(r, o.stq.rate, o.stq.ruleBase(r)) catch |err| {
            if (diag) |d| d.flag = "--k-rule";
            return switch (err) {
                error.Pair1WindowNot16 => error.Pair1WindowNot16,
                error.Pair1RateUnsupported => error.Pair1RateUnsupported,
                error.CodebookTableMismatch => error.CodebookTableMismatch,
                else => error.BadFlagValue,
            };
        };
    }
    return .{ .quant = o };
}

/// `bento dequant`: reconstruct STQ tensors back to BF16/F16/F32.
fn parseDequantArgs(args: []const []const u8, diag: ?*Diag) ArgError!Command {
    if (diag) |d| d.subcommand = .dequant;
    var o = DequantOptions{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) return .{ .help = .dequant };
        if (std.mem.eql(u8, a, "--in")) {
            o.stq.in_path = try nextValue(args, &i, a, diag);
        } else if (std.mem.eql(u8, a, "--out")) {
            o.stq.out_path = try nextValue(args, &i, a, diag);
        } else if (std.mem.eql(u8, a, "--dtype")) {
            const v = try nextValue(args, &i, a, diag);
            o.stq.out_dtype = std.meta.stringToEnum(stq_tensor.OutDtype, v) orelse {
                if (diag) |d| d.flag = a;
                return error.BadFlagValue;
            };
        } else {
            if (diag) |d| d.flag = a;
            return error.UnknownFlag;
        }
    }
    if (o.stq.in_path.len == 0) return error.MissingIn;
    if (o.stq.out_path.len == 0) return error.MissingOut;
    return .{ .dequant = o };
}

/// `bento verify`: measure per-tensor and weighted NMSE of STQ tensors against source.
fn parseVerifyArgs(args: []const []const u8, diag: ?*Diag) ArgError!Command {
    if (diag) |d| d.subcommand = .verify;
    var o = VerifyOptions{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) return .{ .help = .verify };
        if (std.mem.eql(u8, a, "--in")) {
            o.stq.in_path = try nextValue(args, &i, a, diag);
        } else if (std.mem.eql(u8, a, "--stq")) {
            o.stq.stq_path = try nextValue(args, &i, a, diag);
        } else {
            if (diag) |d| d.flag = a;
            return error.UnknownFlag;
        }
    }
    if (o.stq.in_path.len == 0) return error.MissingIn;
    if (o.stq.stq_path.len == 0) return error.MissingStq;
    return .{ .verify = o };
}

pub fn parseArgs(args: []const []const u8, diag: ?*Diag) ArgError!Command {
    if (diag) |d| d.subcommand = .top;
    if (args.len == 0) return error.MissingSubcommand;
    if (std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "-h")) return .{ .help = .top };
    if (std.mem.eql(u8, args[0], "tune")) return parseTuneArgs(args[1..], diag);
    if (std.mem.eql(u8, args[0], "quant")) return parseQuantArgs(args[1..], diag);
    if (std.mem.eql(u8, args[0], "dequant")) return parseDequantArgs(args[1..], diag);
    if (std.mem.eql(u8, args[0], "verify")) return parseVerifyArgs(args[1..], diag);
    if (std.mem.eql(u8, args[0], "fold")) return parseFoldArgs(args[1..], diag);
    if (std.mem.eql(u8, args[0], "probe-mistral5-stq")) return parseProbe(args[1..], diag);
    for ([_]Subcommand{ .pack_mistral5, .pack_mistral5_stq, .vision_mistral5, .backfill_mistral5_tokens }) |sub| {
        if (std.mem.eql(u8, args[0], subcommandLabel(sub))) return parseMistral5(args[1..], diag, sub);
    }
    if (!std.mem.eql(u8, args[0], "pack")) return error.UnknownSubcommand;
    if (diag) |d| d.subcommand = .pack;
    var o = PackOptions{};
    var pair_flag = false;
    var fisher_tuning = false;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (try parsePairModeEq(a, diag, &o.pair1_i8_aware)) continue;
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) return .{ .help = .pack };
        if (std.mem.eql(u8, a, "--resume")) {
            o.resuming = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--fisher-down-only")) {
            o.fisher_config.down_only = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--fisher-swiglu")) {
            o.fisher_swiglu = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--identity-hessian")) {
            o.identity_hessian = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--single-buffer")) {
            o.double_buffer = false;
            continue;
        }
        var flag: ?Flag = null;
        for (value_flags) |row| if (std.mem.eql(u8, a, row[0])) {
            flag = row[1];
        };
        const f = flag orelse {
            if (diag) |d| d.flag = a;
            return error.UnknownFlag;
        };
        const v = try nextValue(args, &i, a, diag);
        const bad = switch (f) {
            .model => blk: {
                o.model = v;
                break :blk false;
            },
            .out => blk: {
                o.out = v;
                break :blk false;
            },
            .experts_k => blk: {
                o.experts_n = parseExpertsN(v) orelse break :blk true;
                break :blk false;
            },
            .expert_codebook => blk: {
                o.expert_codebook = parseCodec(v) orelse break :blk true;
                break :blk false;
            },
            .expert_codebook_table => blk: {
                o.expert_codebook_table = parseTable(v, false) orelse break :blk true;
                break :blk false;
            },
            .trunk_codebook => blk: {
                o.trunk_codebook = parseCodec(v) orelse break :blk true;
                break :blk false;
            },
            .trunk_codebook_table => blk: {
                o.trunk_codebook_table = parseTable(v, false) orelse break :blk true;
                break :blk false;
            },
            .trunk_k => blk: {
                o.trunk_rate = parseTrunkK(v) orelse break :blk true;
                o.trunk_k_given = true;
                break :blk false;
            },
            .drafter_k => blk: {
                o.drafter_rate = parseTrunkK(v) orelse break :blk true;
                break :blk false;
            },
            .drafter_experts_k => blk: {
                o.drafter_experts_n = parseExpertsN(v) orelse break :blk true;
                break :blk false;
            },
            .vision_codec => blk: {
                o.vision_codec = std.meta.stringToEnum(hy4.VisionCodec, v) orelse break :blk true;
                break :blk false;
            },
            .layer_range => blk: {
                var parts = std.mem.splitSequence(u8, v, if (std.mem.indexOf(u8, v, "..") != null) ".." else "-");
                if (std.mem.indexOfNone(u8, v, "0123456789.-") != null) break :blk true;
                const lo = std.fmt.parseInt(u32, parts.first(), 10) catch break :blk true;
                const hi = std.fmt.parseInt(u32, parts.next() orelse break :blk true, 10) catch break :blk true;
                if (parts.next() != null or lo > hi or hi >= 42) break :blk true;
                o.hy4_range = .{ .lo = lo, .hi = hi };
                break :blk false;
            },
            .engram_codec => blk: {
                o.engram_codec = std.meta.stringToEnum(hy4.EngramCodec, v) orelse break :blk true;
                break :blk false;
            },
            .capture => blk: {
                o.capture = v;
                break :blk false;
            },
            .calib_ids => blk: {
                o.calib_ids = v;
                break :blk false;
            },
            .calib_windows => blk: {
                o.calib_windows = v;
                break :blk false;
            },
            .rate_plan => blk: {
                o.rate_plan = v;
                break :blk false;
            },
            .trunk_from => blk: {
                o.trunk_from = v;
                break :blk false;
            },
            .trunk => blk: {
                o.trunk = std.meta.stringToEnum(driver.TrunkMode, v) orelse break :blk true;
                o.trunk_given = true;
                break :blk false;
            },
            .fisher_power, .fisher_max_ratio => blk: {
                const x = std.fmt.parseFloat(f64, v) catch break :blk true;
                if (!std.math.isFinite(x)) break :blk true;
                if (f == .fisher_power) {
                    if (x <= 0 or x > 0.5) break :blk true;
                    o.fisher_config.power = x;
                } else {
                    if (x < 1) break :blk true;
                    o.fisher_config.max_ratio = x;
                }
                fisher_tuning = true;
                break :blk false;
            },
            .fisher_dir => blk: {
                o.fisher_dir = v;
                break :blk false;
            },
            .target_boundaries => blk: {
                o.target_boundaries = v;
                break :blk false;
            },
            .target => blk: {
                o.target = std.meta.stringToEnum(Target, v) orelse break :blk true;
                break :blk false;
            },
            .window => blk: {
                pair_flag = std.mem.eql(u8, a, "--pair1-window");
                o.window = parseWindow(a, v) orelse break :blk true;
                o.window_given = true;
                break :blk false;
            },
            .calib => blk: {
                o.calib = v;
                break :blk false;
            },
            .calib_tokens => blk: {
                o.calib_tokens = std.fmt.parseInt(u32, v, 10) catch break :blk true;
                if (o.calib_tokens < min_calib_tokens) break :blk true;
                break :blk false;
            },
            .embed_bits => blk: {
                if (v.len != 1 or (v[0] != '4' and v[0] != '8')) break :blk true;
                o.embed_bits = v[0] - '0';
                break :blk false;
            },
            .trunk_bits => blk: {
                o.trunk_bits = parseTrunkBits(v) orelse break :blk true;
                break :blk false;
            },
            .trunk_group => blk: {
                o.trunk_group = parseTrunkGroup(v) orelse break :blk true;
                break :blk false;
            },
            .factor_precision => blk: {
                o.factor_precision = parseFactorPrecision(v) orelse break :blk true;
                break :blk false;
            },
            .pair1_i8_aware => blk: {
                o.pair1_i8_aware = std.meta.stringToEnum(pair_search.Pair1I8Aware, v) orelse break :blk true;
                break :blk false;
            },
            .pin_pass => blk: {
                o.pin_pass = std.fmt.parseInt(u32, v, 10) catch break :blk true;
                break :blk !encode.validPinPass(o.pin_pass);
            },
            .layer_cooldown => blk: {
                o.layer_cooldown = std.fmt.parseInt(u32, v, 10) catch break :blk true;
                break :blk false;
            },
            .cpu_threads => blk: {
                const n = std.fmt.parseInt(u32, v, 10) catch break :blk true;
                if (n == 0) break :blk true;
                o.cpu_threads = n;
                break :blk false;
            },
            .batch => blk: {
                o.batch = std.fmt.parseInt(u32, v, 10) catch break :blk true;
                if (o.batch < 1 or o.batch > max_batch) break :blk true;
                break :blk false;
            },
        };
        if (bad) {
            if (diag) |d| d.flag = a;
            return error.BadFlagValue;
        }
    }
    if (o.model.len == 0) return error.MissingModel;
    if (o.out.len == 0) return error.MissingOut;
    if (pair_flag and o.expert_codebook != .pair1) return error.BadFlagValue;
    if (o.expert_codebook == .pair1) {
        const table = o.expert_codebook_table orelse codebook_tables.lookup("pair1-w16-v1").?;
        if (table.codebook != .pair1) return error.CodebookTableMismatch;
        if (!o.window_given) o.window = table.window;
        if (!table.admits(o.window)) return error.Pair1WindowNot16;
        o.expert_codebook_table = table;
        const dec = format.Decode{ .codebook = .pair1, .window = o.window, .table = codebook_tables.index(table) };
        if (!encode.pairSearchable(dec, .{ .n = o.experts_n })) return error.Pair1RateUnsupported;
        if (o.drafter_experts_n) |n| if (!encode.pairSearchable(dec, .{ .n = n })) return error.Pair1DrafterRateUnsupported;
    } else if (o.expert_codebook == .spec1) {
        if (o.window == .w18 or o.window == .w16_18) return error.BadFlagValue;
        if (!o.window_given) o.window = if (o.expert_codebook_table) |t| t.window else .w16;
        if (o.expert_codebook_table == null) {
            o.expert_codebook_table = codebook_tables.lookup(if (o.window == .w16) "spec1-w16" else "spec1-w15");
        }
    } else {
        return error.BadFlagValue;
    }
    if (o.expert_codebook != .pair1) {
        if (o.drafter_experts_n) |n| if (format.pair1Pair(.{ .n = n }) == null) return error.Pair1DrafterRateUnsupported;
    }
    if (o.expert_codebook_table) |t| {
        if (t.codebook != o.expert_codebook) return error.CodebookTableMismatch;
    } else if (encode.needsTable(o.expert_codebook)) return error.CodebookTableMismatch;
    o.trunk_decode = try trunkDecode(o);
    if (o.trunk_k_given and o.trunk != .stq) return error.TrunkKNeedsStq;
    if (o.fisher_swiglu and o.fisher_dir.len != 0 and !o.fisher_config.down_only) return error.FisherSourceConflict;
    if (fisher_tuning and !o.fisher_swiglu and o.fisher_dir.len == 0) return error.FisherSourceRequired;
    if (o.fisher_config.down_only and o.fisher_dir.len == 0) return error.FisherDirectoryRequired;
    if (o.target == .none and o.target_boundaries.len != 0) return error.TargetNoneWithBoundaries;
    if ((o.calib_ids.len == 0) != (o.calib_windows.len == 0)) return error.CalibWindowsMissing;
    if (o.calib_ids.len != 0 and o.calib.len != 0) return error.CalibSourceConflict;
    return .{ .pack = o };
}

fn writeStdout(bytes: []const u8) void {
    var done: usize = 0;
    while (done < bytes.len) {
        const n = std.c.write(1, bytes[done..].ptr, bytes.len - done);
        if (n <= 0) return;
        done += @intCast(n);
    }
}

fn printOut(comptime fmt: []const u8, args: anytype) void {
    var buf: [16384]u8 = undefined;
    comptime std.debug.assert(USAGE_PACK.len + 512 <= buf.len);
    const text = std.fmt.bufPrint(&buf, fmt, args) catch return;
    writeStdout(text);
}

fn progress(_: ?*anyopaque, line: []const u8) void {
    host.log.info("[bento] {s}\n", .{line});
}

const MissingFile = struct { err: ArgError, path: []const u8 };

fn missingFile(io: std.Io, cwd: std.Io.Dir, opts: PackOptions) ?MissingFile {
    for ([_]MissingFile{
        .{ .err = error.CalibFileMissing, .path = opts.calib },
        .{ .err = error.CalibFileMissing, .path = opts.calib_ids },
        .{ .err = error.CalibFileMissing, .path = opts.calib_windows },
        .{ .err = error.RatePlanFileMissing, .path = opts.rate_plan },
    }) |f| {
        if (f.path.len != 0) cwd.access(io, f.path, .{}) catch return f;
    }
    return null;
}

/// The sentence for an argument error. This module cannot import `src/cli_error.zig`, so it keeps its own.
fn argMessage(err: ArgError) []const u8 {
    return switch (err) {
        error.MissingSubcommand => "a command is required: `pack`, `quant`, `dequant`, `verify`, `fold`, `tune`, `pack-mistral5`, `pack-mistral5-stq`, `probe-mistral5-stq`, `vision-mistral5`, or `backfill-mistral5-tokens` (see `bento --help`)",
        error.UnknownSubcommand => "unknown command (see `bento --help`)",
        error.UnknownFlag => "unrecognized flag",
        error.MissingFlagValue => "the flag is missing its value",
        error.BadFlagValue => "the flag has a value it cannot take",
        error.MissingTuneSource => "--source is required",
        error.MissingTunePlan => "--plan is required",
        error.MissingTuneWork => "--work is required",
        error.MissingModel => "--model / --pack <directory> is required",
        error.MissingProbeInputs => "--partial, --base and --ref are required",
        error.MissingAdapter => "--adapter <adapter directory> is required",
        error.MissingM5Prompts => "--prompts <jsonl> is required",
        error.MissingM5Capture => "--capture <calib-dir> is required",
        error.MissingOut => "--out <output path> is required",
        error.MissingIn => "--in <source .safetensors file or folder> is required",
        error.MissingStq => "--stq <STQ .safetensors file or folder> is required",
        error.CalibFileMissing => "the calibration file does not exist",
        error.RatePlanFileMissing => "the --rate-plan file does not exist",
        error.TargetNoneWithBoundaries => "--target-boundaries needs a --target other than none",
        error.CodebookTableMismatch => "the codebook table is for another codebook, or the codebook needs a table",
        error.TrunkCodebookNeedsStq => "--trunk-codebook and --trunk-codebook-table need --trunk stq",
        error.TrunkKNeedsStq => "--trunk-k needs --trunk stq",
        error.TrunkCodebookUnsupported => "the STQ trunk rounds only with codebook spec1",
        error.TrunkCodebookTableUnsupported => "the STQ trunk rounds only with table spec1-w15",
        error.Pair1WindowNot16 => "PAIR1 requires a window supported by the table (v3 requires 18)",
        error.Pair1RateUnsupported => "PAIR1 has no row for this rate and window",
        error.Pair1DrafterRateUnsupported => "PAIR1 has no row for this --drafter-experts-k and window (v1 K1.5..4, v3 K2..5)",
        error.CalibWindowsMissing => "--calib-ids and --calib-windows go together",
        error.FisherSourceRequired => "--fisher-power and --fisher-max-ratio require --fisher-dir or --fisher-swiglu",
        error.FisherDirectoryRequired => "--fisher-down-only requires --fisher-dir",
        error.FisherSourceConflict => "combining --fisher-swiglu and --fisher-dir requires --fisher-down-only",
        error.CalibSourceConflict => "--calib-ids and --calib are two calibration sources: give one",
    };
}

fn argMessageFor(err: ArgError, sub: Subcommand) []const u8 {
    if (err == error.Pair1RateUnsupported) {
        return switch (sub) {
            .quant => "PAIR1 has no row for this --k and window (v2 K1..5 with auto, v1 K1.5..4, v3 K2..5)",
            .pack => "PAIR1 has no row for this --experts-k and window (v1 K1.5..4, v3 K2..5)",
            else => argMessage(err),
        };
    }
    return argMessage(err);
}

/// Returns true when `args` request CPU-only conversion, host-only tune modes, help or fail parsing,
/// so `bento` can exit cleanly without initializing Metal.
pub fn skipsMetalBoot(args: []const []const u8) bool {
    const cmd = parseArgs(args, null) catch return true;
    return switch (cmd) {
        .help, .backfill_mistral5_tokens, .probe_mistral5_stq, .pack_mistral5, .vision_mistral5 => true,
        .tune => |cfg| cfg.mode == .preflight or cfg.mode == .write,
        .pack, .quant, .dequant, .verify, .fold_loop, .fold_dspark, .pack_mistral5_stq => false,
    };
}

pub const RemoteBackends = struct {
    pub const qwen4 = @import("arch/qwen4_call.zig");
    pub const dsv41 = @import("arch/dsv41_call.zig");
    pub const hy4 = @import("arch/hy4_call.zig");
    pub const mistral5 = @import("arch/mistral5_call.zig");

    pub fn runTune(allocator: std.mem.Allocator, io: std.Io, cfg: *const tune_types.TuneConfig) !void {
        const abi = struct {
            extern fn sushi_bento_tune_run(
                alloc_ptr: *const anyopaque,
                io_ptr: *const anyopaque,
                cfg_ptr: *const anyopaque,
                err_ptr: *[*]const u8,
                err_len: *usize,
            ) callconv(.c) bool;
        };
        var err_ptr: [*]const u8 = "";
        var err_len: usize = 0;
        if (!abi.sushi_bento_tune_run(&allocator, &io, cfg, &err_ptr, &err_len)) {
            const name = err_ptr[0..err_len];
            if (std.mem.eql(u8, name, "TunePaused")) return error.TunePaused;
            return host.unit_call.err_name.toError(name);
        }
    }
};

pub fn cmdConvertWith(comptime Backends: type, allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var diag = Diag{};
    const cmd = parseArgs(args, &diag) catch |err| {
        const label = subcommandLabel(diag.subcommand);
        const msg = argMessageFor(err, diag.subcommand);
        if (diag.subcommand == .top or diag.subcommand == .fold) {
            if (label.len != 0) {
                printOut("bento {s}: {s}\n\n{s}", .{ label, msg, usageFor(diag.subcommand) });
            } else {
                printOut("bento: {s}\n\n{s}", .{ msg, USAGE });
            }
        } else if (diag.flag.len != 0) {
            printOut("bento {s}: {s}: {s}\nRun `bento {s} --help` for usage.\n", .{ label, diag.flag, msg, label });
        } else {
            printOut("bento {s}: {s}\nRun `bento {s} --help` for usage.\n", .{ label, msg, label });
        }
        std.process.exit(1);
    };
    const previous = pair_search.getI8Aware();
    pair_search.setI8Aware(cmd.pair1I8Aware());
    defer pair_search.setI8Aware(previous);
    const opts = switch (cmd) {
        .help => |sub| {
            printOut("{s}", .{usageFor(sub)});
            return;
        },
        .backfill_mistral5_tokens => |bf| {
            const dir = try std.Io.Dir.cwd().openDir(io, bf.capture, .{});
            defer dir.close(io);
            return Backends.mistral5.backfillTokens(allocator, io, bf.model, bf.prompts, dir);
        },
        .probe_mistral5_stq => |probe| return Backends.mistral5.probeRun(allocator, io, probe),
        .vision_mistral5 => |vis| {
            const root = std.Io.Dir.cwd();
            const model = try root.openDir(io, vis.model, .{});
            defer model.close(io);
            const s = try Backends.mistral5.repackVisionFast8(allocator, io, model, vis.workers);
            const saved = (@as(f64, @floatFromInt(s.bytes_before)) - @as(f64, @floatFromInt(s.bytes_after))) / 1e9;
            printOut("{d} shards rewritten, {d} vision matrices quantized, {d} -> {d} bytes ({d:.3} GB saved)\n", .{ s.shards_rewritten, s.vision_matrices_quantized, s.bytes_before, s.bytes_after, saved });
            return;
        },
        .pack_mistral5 => |pm| {
            const root = std.Io.Dir.cwd();
            const model = try root.openDir(io, pm.model, .{});
            defer model.close(io);
            const out = try root.createDirPathOpen(io, pm.out, .{ .open_options = .{ .iterate = true } });
            defer out.close(io);
            var it = out.iterate();
            if (try it.next(io) != null) return error.OutputNotEmpty;
            const s = try Backends.mistral5.convert(allocator, io, model, out, pm.m5);
            printOut("{d} shards, {d} experts, {d} FAST6-G1 and {d} FAST8 matrices, {d} -> {d} bytes\n", .{ s.shards, s.experts, s.fast6_matrices, s.fast8_matrices, s.input_bytes, s.output_bytes });
            return;
        },
        .pack_mistral5_stq => |ps| {
            const root = std.Io.Dir.cwd();
            const model = try root.openDir(io, ps.model, .{});
            defer model.close(io);
            const out = try root.createDirPathOpen(io, ps.out, .{ .open_options = .{ .iterate = true } });
            defer out.close(io);
            var it = out.iterate();
            if (!ps.resuming and try it.next(io) != null) return error.OutputNotEmpty;
            const cap = try root.openDir(io, ps.capture, .{});
            defer cap.close(io);
            const s = try Backends.mistral5.packRange(allocator, io, model, cap, out, ps.m5.workers, ps.resuming, ps.rates, ps.layer_range);
            printOut("{d} shards, {d} experts, {d} FAST6-G1 and {d} FAST8 matrices, {d} -> {d} bytes\n", .{ s.shards, s.experts, s.fast6_matrices, s.fast8_matrices, s.input_bytes, s.output_bytes });
            return;
        },
        .tune => |cfg| {
            Backends.runTune(allocator, io, &cfg) catch |err| {
                if (err == error.TunePaused) {
                    host.log.info("[tune] paused with state saved. Remove PAUSE or free memory and rerun to resume.\n", .{});
                    std.process.exit(75);
                }
                return err;
            };
            return;
        },
        .quant => |q| return convertQuant(allocator, io, q),
        .dequant => |d| return runStq(allocator, io, .dequant, d.stq),
        .verify => |v| return runStq(allocator, io, .verify, v.stq),
        .fold_loop => |fl| return convertFoldLoop(Backends, allocator, io, fl),
        .fold_dspark => |fd| return convertFoldDspark(Backends, allocator, io, fd),
        .pack => |p| p,
    };
    const cwd = std.Io.Dir.cwd();
    if (missingFile(io, cwd, opts)) |missing| {
        printOut("bento pack: {s}: {s}\n", .{ missing.path, argMessage(missing.err) });
        std.process.exit(1);
    }
    var model_dir = cwd.openDir(io, opts.model, .{ .iterate = true }) catch |err| {
        printOut("bento pack: cannot open --model {s}: {s}\n", .{ opts.model, if (err == error.FileNotFound) "no such folder" else @errorName(err) });
        std.process.exit(1);
    };
    defer model_dir.close(io);
    const arch = source.identifySourceDir(allocator, io, model_dir) catch |err| {
        printOut("bento pack: {s}: {s} is not a checkpoint this tool converts (DeepSeek-V4.1, Hy4.1-Flash, Qwen4)\n", .{ @errorName(err), opts.model });
        return err;
    };
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const abs_len = try model_dir.realPath(io, &path_buf);
    const model_abs = path_buf[0..abs_len];

    var plan: ?rate_plan.Plan = null;
    defer if (plan) |*p| p.deinit();
    if (opts.rate_plan.len != 0) {
        const cfg = try model_dir.readFileAlloc(io, "config.json", allocator, .limited(16 << 20));
        defer allocator.free(cfg);
        const shape = try rate_plan.planShape(allocator, cfg);
        const text = try cwd.readFileAlloc(io, opts.rate_plan, allocator, .limited(64 << 20));
        defer allocator.free(text);
        plan = rate_plan.parse(allocator, text, shape.experts, shape.layers) catch |err| {
            printOut("bento pack: {s} ({s})\n", .{ @errorName(err), opts.rate_plan });
            return err;
        };
    }
    var trunk_buf: [std.fs.max_path_bytes]u8 = undefined;
    var trunk_abs: ?[]const u8 = null;
    if (opts.trunk_from.len != 0) {
        var d = cwd.openDir(io, opts.trunk_from, .{}) catch |err| {
            printOut("bento pack: cannot open --trunk-from {s}: {s}\n", .{ opts.trunk_from, @errorName(err) });
            return err;
        };
        defer d.close(io);
        trunk_abs = trunk_buf[0..try d.realPath(io, &trunk_buf)];
    }

    if (archRefusal(opts, arch)) |text| {
        printOut("bento pack: {s}\n", .{text});
        std.process.exit(1);
    }
    if (arch == .deepseek_v41) return convertDsv41(Backends, allocator, io, opts, model_abs, if (plan) |*p| p else null);
    if (arch == .hy_v4_flash) return convertHy4(Backends, allocator, io, opts, model_abs, if (plan) |*p| p else null);
    if (opts.trunk == .stq) return convertStqTrunk(Backends, allocator, io, opts, model_abs, arch, trunk_abs);

    var windows: ?calib.Windows = null;
    defer if (windows) |*w| w.deinit();
    var src: ?source.SafetensorsSource = null;
    defer if (src) |*v| v.deinit();
    if (arch == .qwen4_exp) {
        var tokenizer = try host.tokenizer.loadTokenizerAny(io, allocator, model_abs);
        defer tokenizer.deinit();
        if (opts.calib_ids.len != 0) {
            windows = try calib.idsFileWindows(allocator, io, opts.calib_ids, opts.calib_windows);
        } else if (opts.calib.len != 0) {
            windows = try calib.fileWindows(allocator, io, &tokenizer, opts.calib, opts.calib_tokens);
        } else {
            const home = std.c.getenv("HOME") orelse return error.HomeNotSet;
            var cache_buf: [std.fs.max_path_bytes]u8 = undefined;
            const cache = try std.fmt.bufPrint(&cache_buf, "{s}/.sushi/cache", .{std.mem.span(home)});
            windows = try calib.defaultWindows(allocator, io, &tokenizer, cache, opts.calib_tokens, .{ .fetch = calib.curlFetch });
        }
        src = try source.SafetensorsSource.open(allocator, io, model_dir);
        progress(null, "calibration windows ready");
    }

    pool.setCpuCap(opts.cpu_threads);
    const summary = Backends.qwen4.run(allocator, io, .{
        .model_dir = model_abs,
        .out_dir = opts.out,
        .rate = .{ .n = opts.experts_n },
        .dec = .{ .codebook = opts.expert_codebook, .window = opts.window, .table = if (opts.expert_codebook_table) |t| codebook_tables.index(t) else null },
        .plan = if (plan) |*p| p else null,
        .trunk_from = trunk_abs,
        .fisher_config = opts.fisher_config,
        .fisher_dir = if (opts.fisher_dir.len != 0) opts.fisher_dir else null,
        .target_boundaries = if (opts.target_boundaries.len != 0) opts.target_boundaries else null,
        .target_in_run = opts.target == .compensated and opts.target_boundaries.len == 0,
        .trunk = opts.trunk,
        // The re-rounded trunk's reference keeps a measured Hessian for every expert any row reaches.
        .min_rows = if (opts.trunk == .gptq) 1 else 64,
        .trunk_bits = opts.trunk_bits,
        .trunk_group = opts.trunk_group,
        .batch = opts.batch,
        .factor_precision = opts.factor_precision,
        .pair1_i8_aware = opts.pair1_i8_aware,
        .pin_pass = opts.pin_pass,
        .calib_sha256 = if (windows) |*w| &w.sha256 else "none",
        .calib_tokens = if (windows) |*w| w.tokens() else 0,
        .resuming = opts.resuming,
        .layer_cooldown = opts.layer_cooldown,
        .version = version,
    }, if (windows) |*w| w else null, if (src) |*s| s else null, capture_budget_bytes, .{ .write = progress }) catch |err| {
        printConvertError(err, @tagName(arch));
        return err;
    };
    printOut("converted {d} layers ({d} reused){s} into {s}\n", .{ summary.layers_written + summary.layers_reused, summary.layers_reused, if (summary.mtp_written) " and the MTP head" else "", opts.out });
}

pub fn errorDetail(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.ResumeNothingToResume => "--resume requires an existing interrupted conversion in --out; drop --resume to start fresh",
        error.ResumePackComplete => "--out already holds a completed pack (config.json); choose a new --out directory",
        else => null,
    };
}

fn printConvertError(err: anyerror, context: []const u8) void {
    if (errorDetail(err)) |detail| {
        printOut("bento pack: {s} ({s}): {s}\n", .{ formatErrName(err), context, detail });
    } else {
        printOut("bento pack: {s} ({s})\n", .{ formatErrName(err), context });
    }
}

/// `--trunk stq`: the trunk of the `--trunk-from` pack rounded onto the trellis, its experts kept.
/// The refusal of a flag the source's arch does not honor, or null: every flag a convert takes is either used by
/// that arch's writer or refused by name before anything runs.
fn archRefusal(opts: PackOptions, arch: source.Arch) ?[]const u8 {
    if (opts.drafter_rate != null and arch != .deepseek_v41 and arch != .hy_v4_flash)
        return "DrafterKUnsupported (--drafter-k sets the drafter's rate of DeepSeek-V4.1 or Hy4.1-Flash)";
    if (opts.drafter_experts_n != null and arch != .deepseek_v41)
        return "DrafterExpertsKDsv41Only (--drafter-experts-k sets the DeepSeek-V4.1 DSpark experts' rate)";
    if (opts.hy4_range != null and arch != .hy_v4_flash) return driverFlagRefusal("--layer-range");
    if (opts.identity_hessian and arch != .hy_v4_flash) return driverFlagRefusal("--identity-hessian");
    if (opts.vision_codec != null and arch != .hy_v4_flash)
        return "VisionCodecHy4Only (--vision-codec sets the Hy4.1-Flash ViT codec)";
    if (opts.engram_codec != null and arch != .hy_v4_flash)
        return "EngramCodecHy4Only (--engram-codec sets the Hy4.1-Flash Engram codec)";
    if (opts.embed_bits != null and arch != .deepseek_v41)
        return "EmbedBitsDsv41Only (--embed-bits requires DeepSeek-V4.1)";
    if (opts.fisher_swiglu and arch != .deepseek_v41)
        return "FisherSwigluDsv41Only (--fisher-swiglu requires DeepSeek-V4.1)";
    if (!opts.double_buffer and arch != .deepseek_v41)
        return "SingleBufferDsv41Only (--single-buffer controls DeepSeek-V4.1 inter-layer double-buffering only)";
    if (opts.trunk_from.len != 0 and (arch == .deepseek_v41 or arch == .hy_v4_flash))
        return "TrunkFromUnsupported (--trunk-from takes a Qwen3.8-Flash-Next pack's trunk; DeepSeek-V4.1 and Hy4.1-Flash write their own from the source)";
    return unhonoredFlag(opts, arch);
}

/// A flag of the generic trunk driver, or of the calibration it builds, with whether `opts` gave it.
const DriverFlag = struct { name: []const u8, given: bool };

/// The refusal of a flag only the generic driver reads, given to a writer that never calls it; `--calib*` is built
/// for Qwen alone, and `--capture` is read by the DeepSeek-V4.1 and Hy4.1-Flash writers.
fn unhonoredFlag(opts: PackOptions, arch: source.Arch) ?[]const u8 {
    const own_writer = arch == .deepseek_v41 or arch == .hy_v4_flash;
    const flags = [_]DriverFlag{
        .{ .name = "--layer-cooldown", .given = opts.layer_cooldown != 0 },
        .{ .name = "--fisher-dir", .given = opts.fisher_dir.len != 0 and !own_writer },
        .{ .name = "--target-boundaries", .given = opts.target_boundaries.len != 0 },
        .{ .name = "--target", .given = opts.target != null },
        .{ .name = "--trunk-bits", .given = opts.trunk_bits != null },
        .{ .name = "--trunk-group", .given = opts.trunk_group != null },
        .{ .name = "--factor-precision", .given = opts.factor_precision != .f64 and !own_writer },
        .{ .name = "--trunk", .given = (opts.trunk_given or opts.trunk != .gptq) and !(opts.trunk == .stq and opts.trunk_k_given) },
    };
    if (own_writer) for (flags) |f| if (f.given) return driverFlagRefusal(f.name);
    const calib_flags = [_]DriverFlag{
        .{ .name = "--calib", .given = opts.calib.len != 0 },
        .{ .name = "--calib-tokens", .given = opts.calib_tokens != (PackOptions{}).calib_tokens },
        .{ .name = "--calib-ids", .given = opts.calib_ids.len != 0 },
        .{ .name = "--calib-windows", .given = opts.calib_windows.len != 0 },
    };
    if (arch != .qwen4_exp) for (calib_flags) |f| if (f.given) return driverFlagRefusal(f.name);
    if (arch == .qwen4_exp and opts.trunk == .stq) {
        // This route copies the source experts and only rounds the trunk.
        if (opts.expert_codebook_table) |table| {
            if (table.codebook == .pair1 and table.window == .w18) return "FlagUnsupported (--expert-codebook-table pair1-w18-v3 cannot change the experts copied by --trunk stq)";
        }
        const stq_unhonored = [_]DriverFlag{
            .{ .name = "--rate-plan", .given = opts.rate_plan.len != 0 },
            .{ .name = "--fisher-dir", .given = opts.fisher_dir.len != 0 },
            .{ .name = "--target", .given = opts.target != null },
            .{ .name = "--target-boundaries", .given = opts.target_boundaries.len != 0 },
            .{ .name = "--trunk-bits", .given = opts.trunk_bits != null },
            .{ .name = "--trunk-group", .given = opts.trunk_group != null },
            .{ .name = "--layer-cooldown", .given = opts.layer_cooldown != 0 },
            .{ .name = "--factor-precision", .given = opts.factor_precision != .f64 },
            .{ .name = "--batch", .given = opts.batch != (PackOptions{}).batch },
            .{ .name = "--calib", .given = opts.calib.len != 0 },
            .{ .name = "--calib-tokens", .given = opts.calib_tokens != (PackOptions{}).calib_tokens },
        };
        for (stq_unhonored) |f| if (f.given) return driverFlagRefusal(f.name);
    }
    if (opts.capture.len != 0 and !own_writer) return driverFlagRefusal("--capture");
    return null;
}

fn driverFlagRefusal(flag: []const u8) []const u8 {
    inline for (.{ "--layer-range", "--identity-hessian", "--layer-cooldown", "--fisher-dir", "--target-boundaries", "--target", "--trunk-bits", "--trunk-group", "--factor-precision", "--trunk", "--calib", "--calib-tokens", "--calib-ids", "--calib-windows", "--capture", "--rate-plan", "--batch", "--base-model", "--max-tokens", "--expert-cache-gb" }) |name| {
        if (std.mem.eql(u8, flag, name)) return "FlagUnsupported (" ++ name ++ " is not read by this source's arch writer; see docs/flags.md)";
    }
    unreachable;
}

fn foldLoopQwen4Refusal(opts: FoldLoopOptions) ?[]const u8 {
    if (opts.dsv41.base_model_dir != null) return driverFlagRefusal("--base-model");
    if (opts.max_tokens_given) return driverFlagRefusal("--max-tokens");
    if (opts.expert_cache_given) return driverFlagRefusal("--expert-cache-gb");
    return null;
}

fn convertStqTrunk(comptime Backends: type, allocator: std.mem.Allocator, io: std.Io, opts: PackOptions, model_abs: []const u8, arch: source.Arch, trunk_abs: ?[]const u8) !void {
    const fail = struct {
        fn with(err: anyerror, why: []const u8) anyerror {
            printConvertError(err, why);
            return err;
        }
    }.with;
    if (arch != .qwen4_exp) return fail(error.ArchitectureNotConvertible, "--trunk stq converts Qwen3.8-Flash-Next");
    const base_abs = trunk_abs orelse return fail(error.TrunkFromMissing, "--trunk stq rounds the trunk of the --trunk-from pack");
    if (opts.calib_ids.len == 0) return fail(error.CalibWindowsMissing, "--trunk stq reads --calib-ids and --calib-windows");
    var model_dir = try std.Io.Dir.cwd().openDir(io, model_abs, .{ .iterate = true });
    defer model_dir.close(io);
    var windows = try calib.idsFileWindows(allocator, io, opts.calib_ids, opts.calib_windows);
    defer windows.deinit();
    var src = try source.SafetensorsSource.open(allocator, io, model_dir);
    defer src.deinit();
    pool.setCpuCap(opts.cpu_threads);
    // Dev lever: round only the first N layers (a timing run); the pack is left without `config.json`.
    const only: ?u32 = if (std.c.getenv("SUSHI_ENCODER_STQ_LAYERS")) |raw| try std.fmt.parseInt(u32, std.mem.span(raw), 10) else null;
    const summary = Backends.qwen4.runTrunkStq(allocator, io, .{
        .model_dir = model_abs,
        .base_dir = base_abs,
        .out_dir = opts.out,
        .stq = .{ .rate = opts.trunk_rate, .pin_pass = opts.pin_pass, .decode = opts.trunk_decode },
        .calib_sha256 = &windows.sha256,
        .calib_tokens = windows.tokens(),
        .resuming = opts.resuming,
        .version = version,
        .only_layers = only,
    }, &windows, &src, capture_budget_bytes, .{ .write = progress }) catch |err| return fail(err, "qwen4_exp");
    printOut("rounded {d} layers ({d} resumed) and {d} banks into {s}\n", .{ summary.layers_written, summary.layers_resumed, summary.banks, opts.out });
}

fn formatErrName(err: anyerror) []const u8 {
    return if (comptime @hasDecl(host, "unit_call")) host.unit_call.err_name.format(err) else @errorName(err);
}

fn isQwen4Pack(io: std.Io, allocator: std.mem.Allocator, pack_dir: []const u8) bool {
    const path = std.fs.path.join(allocator, &.{ pack_dir, "config.json" }) catch return false;
    defer allocator.free(path);
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(1 << 20)) catch return false;
    defer allocator.free(raw);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const mt = parsed.value.object.get("model_type") orelse return false;
    if (mt != .string) return false;
    return std.mem.eql(u8, mt.string, "qwen4_exp") or std.mem.eql(u8, mt.string, "qwen4_exp_text") or
        std.mem.eql(u8, mt.string, "qwen4_moe") or std.mem.eql(u8, mt.string, "qwen4_moe_text");
}

fn convertFoldLoop(comptime Backends: type, allocator: std.mem.Allocator, io: std.Io, opts: FoldLoopOptions) !void {
    // Auto-detect: Qwen4 packs (`qwen4_exp`/`qwen4_moe` in config.json) fold via the
    // Qwen4 encoder; everything else runs the proven DeepSeek-V4.1 fold.
    if (isQwen4Pack(io, allocator, opts.dsv41.pack_dir)) {
        if (foldLoopQwen4Refusal(opts)) |text| {
            printOut("bento fold loop (qwen4): {s}\n", .{text});
            std.process.exit(1);
        }
        var q_opts = opts.qwen4;
        q_opts.version = version;
        const s = Backends.qwen4.runLoopFold(allocator, io, q_opts, .{ .write = progress }) catch |err| {
            printOut("bento fold loop (qwen4): {s}\n", .{formatErrName(err)});
            return err;
        };
        printOut("fold-loop done (qwen4): {d} core + {d} coda layers ({d} matrices folded [{d} stq + {d} affine + {d} bf16], rate_n={d}, {d:.1} MB, zero live LoRA tax)\n", .{
            s.core_layers,
            s.coda_layers,
            s.matrices_folded,
            s.stq_banks,
            s.affine_banks,
            s.bf16_banks,
            s.rate_n,
            @as(f64, @floatFromInt(s.out_bytes)) / (1024.0 * 1024.0),
        });
        return;
    }
    var fl_opts = opts.dsv41;
    fl_opts.version = version;
    const s = Backends.dsv41.runLoopFold(allocator, io, fl_opts, .{ .write = progress }) catch |err| {
        printOut("bento fold loop: {s}\n", .{formatErrName(err)});
        return err;
    };
    printOut("fold-loop done: {d} core + {d} coda layers ({d} matrices, rate_n={d}, {d} calib rows, {d:.1} MB)\n", .{
        s.core_layers,
        s.coda_layers,
        s.matrices_quantized,
        s.rate_n,
        s.calib_rows,
        @as(f64, @floatFromInt(s.out_bytes)) / (1024.0 * 1024.0),
    });
}

fn convertFoldDspark(comptime Backends: type, allocator: std.mem.Allocator, io: std.Io, opts: FoldDsparkOptions) !void {
    var fd_opts = opts.dsv41;
    fd_opts.version = version;
    const s = Backends.dsv41.runDsparkFold(allocator, io, fd_opts, .{ .write = progress }) catch |err| {
        printOut("bento fold dspark: {s}\n", .{formatErrName(err)});
        return err;
    };
    printOut("fold-dspark done: {d} stage(s) + main_proj ({d} matrices, {d} LoRA pairs, rate_n={d}, markov={s}, extras={d}, block_size={d}, grams={s}, {d:.1} MB)\n", .{
        s.n_mtp,
        s.matrices_quantized,
        s.lora_pairs_applied,
        s.rate_n,
        if (s.has_markov) "merged" else "stock",
        s.extras_tensors,
        s.block_size,
        if (s.used_grams) "calibrated" else "identity",
        @as(f64, @floatFromInt(s.out_bytes)) / (1024.0 * 1024.0),
    });
}

fn convertQuant(allocator: std.mem.Allocator, io: std.Io, opts: QuantOptions) !void {
    var stq_opts = opts.stq;
    stq_opts.include = opts.include_buf[0..opts.include_len];
    stq_opts.exclude = opts.exclude_buf[0..opts.exclude_len];
    stq_opts.rules = opts.rules_buf[0..opts.rules_len];
    return runStq(allocator, io, .quant, stq_opts);
}

fn runStq(allocator: std.mem.Allocator, io: std.Io, sub: Subcommand, stq_in: stq_tensor.Options) !void {
    var stq_opts = stq_in;
    stq_opts.version = version;
    const rep = struct {
        fn print(_: ?*anyopaque, line: []const u8) void {
            printOut("  {s}\n", .{line});
        }
    }.print;
    const s = stq_tensor.run(allocator, io, stq_opts, rep, null) catch |err| {
        printOut("bento {s}: {s}\n", .{ subcommandLabel(sub), formatErrName(err) });
        return err;
    };
    const ratio = @as(f64, @floatFromInt(s.bytes_before)) / @as(f64, @floatFromInt(@max(s.bytes_after, 1)));
    switch (stq_opts.mode) {
        .quantize => printOut("stq quantize done: {d} shard(s), {d} quantized ({d} with Hessian, {d} fast H=I), {d} passthrough, {d} -> {d} bytes ({d:.2}x), tile_order={s}\n", .{
            s.shards, s.quantized, s.hessian_used, s.quantized - s.hessian_used, s.passthrough, s.bytes_before, s.bytes_after, ratio, @tagName(stq_opts.tile_order),
        }),
        .dequantize => printOut("stq dequantize done: {d} shard(s), {d} reconstructed ({s}), {d} passthrough, {d} -> {d} bytes\n", .{
            s.shards, s.quantized, @tagName(stq_opts.out_dtype), s.passthrough, s.bytes_before, s.bytes_after,
        }),
        .verify => printOut("stq verify done: {d} shard(s), {d} tensors, weighted_nmse={d:.6}, max_abs_err={d:.5}, {d} -> {d} bytes ({d:.2}x)\n", .{
            s.shards, s.quantized, s.weighted_nmse, s.max_abs_err, s.bytes_before, s.bytes_after, ratio,
        }),
    }
}

const Dsv41Rates = struct { trunk: format.Rate, drafter: ?format.Rate, drafter_experts: format.Rate };

/// What the rate flags give a DeepSeek-V4.1 run; the converter's own rates where a flag is unset.
fn dsv41Rates(opts: PackOptions) Dsv41Rates {
    return .{
        .trunk = if (opts.trunk_k_given) opts.trunk_rate else dsv41.default_trunk_rate,
        .drafter = opts.drafter_rate,
        .drafter_experts = if (opts.drafter_experts_n) |n| .{ .n = n } else dsv41.default_stage_rate,
    };
}

fn convertDsv41(comptime Backends: type, allocator: std.mem.Allocator, io: std.Io, opts: PackOptions, model_abs: []const u8, plan: ?*const rate_plan.Plan) !void {
    if (opts.capture.len == 0) {
        printOut("bento pack: CaptureMissing (a deepseek_v41 checkpoint converts from --capture <calib dir>)\n", .{});
        return error.CaptureMissing;
    }
    if (opts.expert_codebook != .pair1) {
        printOut("bento pack: Dsv41ExpertsArePair1 (--expert-codebook pair1)\n", .{});
        return error.Dsv41ExpertsArePair1;
    }
    var cap_buf: [std.fs.max_path_bytes]u8 = undefined;
    var cap = std.Io.Dir.cwd().openDir(io, opts.capture, .{}) catch |err| {
        printOut("bento pack: cannot open --capture {s}: {s}\n", .{ opts.capture, @errorName(err) });
        return err;
    };
    const cap_abs = cap_buf[0..try cap.realPath(io, &cap_buf)];
    cap.close(io);
    // Dev lever: convert only these backbone layers (comma list), for a timing run.
    var only = std.ArrayList(u32).empty;
    defer only.deinit(allocator);
    if (std.c.getenv("SUSHI_ENCODER_DSV41_LAYERS")) |raw| {
        var it = std.mem.splitScalar(u8, std.mem.span(raw), ',');
        while (it.next()) |part| try only.append(allocator, try std.fmt.parseInt(u32, std.mem.trim(u8, part, " "), 10));
    }
    pool.setCpuCap(opts.cpu_threads);
    const rates = dsv41Rates(opts);
    const summary = Backends.dsv41.run(allocator, io, .{
        .model_dir = model_abs,
        .out_dir = opts.out,
        .capture_dir = cap_abs,
        .rate = .{ .n = opts.experts_n },
        .plan = plan,
        .pin_pass = opts.pin_pass,
        .factor_precision = opts.factor_precision,
        .pair1_i8_aware = opts.pair1_i8_aware,
        .batch = opts.batch,
        .resuming = opts.resuming,
        .double_buffer = opts.double_buffer,
        .fisher_config = opts.fisher_config,
        .fisher_dir = if (opts.fisher_dir.len != 0) opts.fisher_dir else null,
        .fisher_swiglu = opts.fisher_swiglu,
        .embed_bits = opts.embed_bits orelse dsv41.default_embed_bits,
        .version = version,
        .only_layers = if (only.items.len > 0) only.items else null,
        .trunk_rate = rates.trunk,
        .drafter_rate = rates.drafter,
        .drafter_experts_rate = rates.drafter_experts,
        .expert_window = opts.window,
        .expert_table = codebook_tables.index(opts.expert_codebook_table.?),
    }, .{ .write = progress }) catch |err| {
        printConvertError(err, "deepseek_v41");
        return err;
    };
    printOut("converted {d} layers ({d} reused) and {d} DSpark stages into {s}; identity Hessians: gate/up {d}, down {d}, trunk {d}\n", .{ summary.layers_written, summary.layers_reused, summary.stages_written, opts.out, summary.gate_up_identity, summary.down_identity, summary.trunk_identity });
}

fn validateHy4Capture(opts: PackOptions) !void {
    if (opts.capture.len == 0 and !opts.identity_hessian) return error.CaptureMissing;
    if (opts.capture.len != 0 and opts.identity_hessian) return error.CaptureConflict;
}

fn convertHy4(comptime Backends: type, allocator: std.mem.Allocator, io: std.Io, opts: PackOptions, model_abs: []const u8, plan: ?*const rate_plan.Plan) !void {
    validateHy4Capture(opts) catch |err| {
        printOut("bento pack: {s} (Hy4.1-Flash requires --capture <dir> or --identity-hessian, exclusively)\n", .{@errorName(err)});
        return err;
    };
    var cap_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cap_abs: []const u8 = if (opts.capture.len != 0) blk: {
        var cap = std.Io.Dir.cwd().openDir(io, opts.capture, .{}) catch |err| {
            printOut("bento pack: cannot open --capture {s}: {s}\n", .{ opts.capture, @errorName(err) });
            return err;
        };
        defer cap.close(io);
        break :blk cap_buf[0..try cap.realPath(io, &cap_buf)];
    } else "";
    var only = std.ArrayList(u32).empty;
    defer only.deinit(allocator);
    if (opts.hy4_range) |range| {
        for (range.lo..range.hi + 1) |l| try only.append(allocator, @intCast(l));
    } else if (std.c.getenv("SUSHI_ENCODER_HY4_LAYERS")) |raw| {
        const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (trimmed.len > 0) {
            var it = std.mem.splitScalar(u8, trimmed, ',');
            while (it.next()) |part| try only.append(allocator, try std.fmt.parseInt(u32, std.mem.trim(u8, part, " "), 10));
        }
    }
    pool.setCpuCap(opts.cpu_threads);
    const trunk_rate = if (opts.trunk_k_given) opts.trunk_rate else hy4.default_trunk_rate;
    const drafter_rate = opts.drafter_rate orelse hy4.default_drafter_rate;
    const expert_dec: format.Decode = .{
        .codebook = opts.expert_codebook,
        .window = opts.window,
        .table = if (opts.expert_codebook_table) |t| codebook_tables.index(t) else null,
    };
    const summary = Backends.hy4.run(allocator, io, .{
        .model_dir = model_abs,
        .out_dir = opts.out,
        .rate = .{ .n = opts.experts_n },
        .plan = plan,
        .expert_dec = expert_dec,
        .trunk_rate = trunk_rate,
        .drafter_rate = drafter_rate,
        .vision_codec = opts.vision_codec orelse .fast8,
        .engram_codec = opts.engram_codec orelse .sym_i8,
        .only_layers = if (only.items.len > 0) only.items else null,
        .codes = if (cap_abs.len != 0) .capture else .identity_hessian,
        .capture_dir = cap_abs,
        .fisher_dir = if (opts.fisher_dir.len != 0) opts.fisher_dir else null,
        .fisher_config = opts.fisher_config,
        .batch = opts.batch,
        .factor_precision = opts.factor_precision,
        .pin_pass = opts.pin_pass,
        .pair1_i8_aware = opts.pair1_i8_aware,
        .resuming = opts.resuming,
        .version = version,
    }, .{ .write = progress }) catch |err| {
        printConvertError(err, "hy_v4_flash");
        return err;
    };
    printOut("converted {d} Hy4.1 layers ({d} resumed, {d} groups), {d} trunk banks, {d} vision fast8 banks, {d} engram tables into {s}; identity Hessians: untapped {d}, short {d}\n", .{
        summary.expert_layers,
        summary.experts_resumed,
        summary.expert_groups,
        summary.trunk_banks,
        summary.vision_fast8_banks,
        summary.engram_tables,
        opts.out,
        summary.untapped_banks,
        summary.short_banks,
    });
}

fn expectParse(args: []const []const u8) !Command {
    return parseArgs(args, null);
}

fn expectPack(args: []const []const u8) !PackOptions {
    return switch (try parseArgs(args, null)) {
        .pack => |p| p,
        else => error.TestUnexpectedResult,
    };
}

test "convert cli: defaults and every flag parse" {
    const t = std.testing;
    const cmd = try expectParse(&.{ "pack", "--model", "m", "--out", "o" });
    try t.expectEqual(Subcommand.pack, cmd.subcommand());
    const o = cmd.pack;
    try t.expectEqual(@as(u32, 40), o.experts_n);
    try t.expectEqual(format.Codebook.pair1, o.expert_codebook);
    try t.expectEqual(format.Window.w16, o.window);
    try t.expectEqualStrings("pair1-w16-v1", o.expert_codebook_table.?.name);
    try t.expectEqual(@as(u32, 65536), o.calib_tokens);
    try t.expect(!o.resuming);
    try t.expect(o.double_buffer);
    try t.expect(!(try expectPack(&.{ "pack", "--model", "m", "--out", "o", "--single-buffer" })).double_buffer);
    try t.expect(o.trunk_bits == null and o.trunk_group == null);
    try t.expectEqual(driver.TrunkMode.gptq, o.trunk);
    try t.expectEqual(driver.TrunkMode.stored, (try expectPack(&.{ "pack", "--model", "m", "--out", "o", "--trunk", "stored" })).trunk);
    try t.expectEqual(driver.TrunkMode.rtn, (try expectPack(&.{ "pack", "--model", "m", "--out", "o", "--trunk", "rtn" })).trunk);
    try expectError(error.BadFlagValue, expectParse(&.{ "pack", "--model", "m", "--out", "o", "--trunk", "served" }));
    try t.expectEqual(@as(u32, 16), o.batch);
    try t.expectEqual(gpu_factor.Precision.f64, o.factor_precision);
    try t.expectEqual(@as(u32, 64), o.pin_pass);
    try t.expectEqual(@as(u32, 128), (try expectPack(&.{ "pack", "--model", "m", "--out", "o", "--pin-pass", "128" })).pin_pass);

    const all = try expectPack(&.{ "pack", "--model", "m", "--out", "o", "--experts-k", "1.5", "--expert-codebook", "spec1", "--window", "12", "--calib", "c.txt", "--calib-tokens", "4096", "--trunk-bits", "6", "--trunk-group", "128", "--batch", "4", "--factor-precision", "32", "--pin-pass", "96", "--resume" });
    try t.expectEqual(@as(u32, 24), all.experts_n);
    try t.expectEqual(format.Codebook.spec1, all.expert_codebook);
    try t.expectEqual(format.Window.w12, all.window);
    try t.expectEqualStrings("spec1-w15", all.expert_codebook_table.?.name);
    try t.expectEqualStrings("c.txt", all.calib);
    try t.expectEqual(@as(u32, 4096), all.calib_tokens);
    try t.expectEqual(@as(?u32, 6), all.trunk_bits);
    try t.expectEqual(@as(?u32, 128), all.trunk_group);
    try t.expect(all.resuming);
    try t.expectEqual(@as(u32, 4), all.batch);
    try t.expectEqual(gpu_factor.Precision.f32, all.factor_precision);
    try t.expectEqual(@as(u32, 96), all.pin_pass);
    try t.expectEqual(@as(u32, 16), (try expectPack(&.{ "pack", "--model", "m", "--out", "o", "--pin-pass", "16" })).pin_pass);
    try t.expectEqual(gpu_factor.Precision.f64, (try expectPack(&.{ "pack", "--model", "m", "--out", "o", "--factor-precision", "64" })).factor_precision);
    try t.expectEqual(@as(u32, 128), (try expectPack(&.{ "pack", "--model", "m", "--out", "o", "--expert-codebook", "spec1", "--experts-k", "8" })).experts_n);
    try t.expectEqual(@as(u32, 42), (try expectPack(&.{ "pack", "--model", "m", "--out", "o", "--experts-k", "2.625" })).experts_n);
    try t.expectEqual(format.Window.w16, (try expectPack(&.{ "pack", "--model", "m", "--out", "o", "--window", "16" })).window);

    const spec = try expectPack(&.{ "pack", "--model", "m", "--out", "o", "--expert-codebook-table", "spec1-w15", "--expert-codebook", "spec1", "--rate-plan", "p.json", "--trunk-from", "served", "--fisher-dir", "fd", "--target-boundaries", "tb", "--calib-ids", "t.u32", "--calib-windows", "w.json" });
    try t.expectEqual(format.Codebook.spec1, spec.expert_codebook);
    try t.expectEqual(format.Window.w15, spec.window);
    try t.expectEqualStrings("spec1-w15", spec.expert_codebook_table.?.name);
    try t.expectEqualStrings("p.json", spec.rate_plan);
    try t.expectEqualStrings("served", spec.trunk_from);
    try t.expectEqualStrings("fd", spec.fisher_dir);
    try t.expectEqualStrings("tb", spec.target_boundaries);
    try t.expect(spec.target == null);
    try t.expectEqual(Target.compensated, (try expectPack(&.{ "pack", "--model", "m", "--out", "o", "--target", "compensated" })).target);
    try t.expectEqualStrings("t.u32", spec.calib_ids);
    try t.expectEqualStrings("w.json", spec.calib_windows);
}

test "convert cli: a bad value, an unknown flag or a missing piece is refused before anything runs" {
    const t = std.testing;
    const base = [_][]const u8{ "pack", "--model", "m", "--out", "o" };
    const bad_values = [_][2][]const u8{
        .{ "--experts-k", "1.25" },            .{ "--experts-k", "8.125" },                    .{ "--experts-k", "2.51" },                   .{ "--experts-k", "x" },
        .{ "--experts-k", "nan" },             .{ "--expert-codebook", "stq-beta" },           .{ "--expert-codebook", "stq-s1" },           .{ "--expert-codebook", "stq-dd1" },
        .{ "--expert-codebook", "stq-pairs" }, .{ "--expert-codebook-table", "pair1-w16-v2" }, .{ "--expert-codebook-table", "spec1-nope" }, .{ "--expert-codebook-table", "std1" },
        .{ "--window", "11" },                 .{ "--window", "17" },                          .{ "--window", "x" },                         .{ "--calib-tokens", "2047" },
        .{ "--calib-tokens", "-1" },           .{ "--trunk-bits", "7" },                       .{ "--trunk-bits", "1" },                     .{ "--trunk-group", "48" },
        .{ "--batch", "0" },                   .{ "--batch", "65" },                           .{ "--batch", "x" },                          .{ "--factor-precision", "16" },
        .{ "--factor-precision", "x" },        .{ "--factor-precision", "032" },               .{ "--factor-precision", "" },                .{ "--pin-pass", "0" },
        .{ "--pin-pass", "8" },                .{ "--pin-pass", "24" },                        .{ "--pin-pass", "129" },                     .{ "--pin-pass", "144" },
        .{ "--pin-pass", "-16" },              .{ "--pin-pass", "x" },                         .{ "--target", "stored" },                    .{ "--target", "" },
    };
    for (bad_values) |pair| {
        var diag = Diag{};
        const args = base ++ [_][]const u8{ pair[0], pair[1] };
        try expectError(error.BadFlagValue, parseArgs(&args, &diag));
        try t.expectEqualStrings(pair[0], diag.flag);
        try t.expectEqual(Subcommand.pack, diag.subcommand);
    }
    var diag = Diag{};
    try expectError(error.UnknownFlag, parseArgs(&(base ++ [_][]const u8{"--attn-k"}), &diag));
    try t.expectEqualStrings("--attn-k", diag.flag);
    try expectError(error.MissingFlagValue, parseArgs(&(base ++ [_][]const u8{"--window"}), null));
    try expectError(error.MissingModel, parseArgs(&.{ "pack", "--out", "o" }, null));
    try expectError(error.MissingOut, parseArgs(&.{ "pack", "--model", "m" }, null));
    try expectError(error.CodebookTableMismatch, parseArgs(&(base ++ [_][]const u8{ "--expert-codebook-table", "spec1-w15" }), null));
    try expectError(error.CalibWindowsMissing, parseArgs(&(base ++ [_][]const u8{ "--calib-ids", "t.u32" }), null));
    try expectError(error.CalibSourceConflict, parseArgs(&(base ++ [_][]const u8{ "--calib-ids", "t.u32", "--calib-windows", "w.json", "--calib", "c.txt" }), null));
    for ([_][]const u8{ "gguf", "exl3", "stq", "vision-affine8", "convert" }) |bad_cmd| {
        try expectError(error.UnknownSubcommand, parseArgs(&.{bad_cmd}, null));
    }
    try expectError(error.MissingSubcommand, parseArgs(&.{}, null));
}

test "convert cli: pair1 runs at window 16 under pair1-w16-v1, and refuses another window or rate by name" {
    const t = std.testing;
    const base = [_][]const u8{ "pack", "--model", "m", "--out", "o", "--expert-codebook", "pair1" };
    const o = try expectPack(&(base ++ [_][]const u8{ "--experts-k", "1.75" }));
    try t.expectEqual(format.Codebook.pair1, o.expert_codebook);
    try t.expectEqual(format.Window.w16, o.window);
    try t.expectEqualStrings("pair1-w16-v1", o.expert_codebook_table.?.name);
    try t.expectEqual(@as(u32, 28), o.experts_n);
    _ = try expectPack(&(base ++ [_][]const u8{ "--window", "16", "--expert-codebook-table", "pair1-w16-v1", "--experts-k", "4" }));
    try expectError(error.Pair1WindowNot16, parseArgs(&(base ++ [_][]const u8{ "--window", "15" }), null));
    try expectError(error.Pair1RateUnsupported, parseArgs(&(base ++ [_][]const u8{ "--experts-k", "4.5" }), null));
    try expectError(error.Pair1RateUnsupported, parseArgs(&(base ++ [_][]const u8{ "--experts-k", "8" }), null));
    try expectError(error.CodebookTableMismatch, parseArgs(&(base ++ [_][]const u8{ "--expert-codebook-table", "spec1-w16" }), null));
    try expectError(error.CodebookTableMismatch, parseArgs(&.{ "pack", "--model", "m", "--out", "o", "--expert-codebook", "spec1", "--expert-codebook-table", "pair1-w16-v1" }, null));
}

test "convert cli: accepts bare and stq-prefixed pair1/spec1 and refuses retired codebooks" {
    const t = std.testing;
    const base = [_][]const u8{ "pack", "--model", "m", "--out", "o" };
    const spec_bare = try expectPack(&(base ++ [_][]const u8{ "--expert-codebook", "spec1" }));
    try t.expectEqual(format.Codebook.spec1, spec_bare.expert_codebook);
    try t.expectEqual(format.Window.w16, spec_bare.window);
    try t.expectEqualStrings("spec1-w16", spec_bare.expert_codebook_table.?.name);

    const spec_pref = try expectPack(&(base ++ [_][]const u8{ "--expert-codebook", "stq-spec1", "--expert-codebook-table", "spec1-w15" }));
    try t.expectEqual(format.Codebook.spec1, spec_pref.expert_codebook);
    try t.expectEqual(format.Window.w15, spec_pref.window);
    try t.expectEqualStrings("spec1-w15", spec_pref.expert_codebook_table.?.name);

    try t.expectEqual(format.Codebook.pair1, (try expectPack(&(base ++ [_][]const u8{ "--expert-codebook", "pair1" }))).expert_codebook);
    try t.expectEqual(format.Codebook.pair1, (try expectPack(&(base ++ [_][]const u8{ "--expert-codebook", "stq-pair1" }))).expert_codebook);

    for ([_][]const u8{ "mcg", "mul1", "std1", "alpha", "exl3-mcg", "exl3-mul1", "stq-std1", "stq-mcg", "stq-mul1", "exl3-std1", "exl3-spec1", "exl3-pair1", "exl3-alpha", "stq-alpha", "exl3-", "stq-" }) |bad| {
        var diag = Diag{};
        try expectError(error.BadFlagValue, parseArgs(&(base ++ [_][]const u8{ "--expert-codebook", bad }), &diag));
        try t.expectEqualStrings("--expert-codebook", diag.flag);
        try expectError(error.BadFlagValue, parseArgs(&(base ++ [_][]const u8{ "--trunk", "stq", "--trunk-codebook", bad }), null));
        try expectError(error.BadFlagValue, parseArgs(&.{ "quant", "--in", "a", "--out", "b", "--codebook", bad }, null));
    }
    for ([_][]const u8{ "--codebook", "--codebook-table" }) |old| {
        var diag = Diag{};
        try expectError(error.UnknownFlag, parseArgs(&(base ++ [_][]const u8{ old, "spec1" }), &diag));
        try t.expectEqualStrings(old, diag.flag);
    }
}

test "convert cli: the trunk codec defaults to spec1 spec1-w15, needs --trunk stq, and refuses what the trunk cannot serve" {
    const t = std.testing;
    const base = [_][]const u8{ "pack", "--model", "m", "--out", "o" };
    const d = try expectPack(&base);
    try t.expectEqual(format.Codebook.spec1, d.trunk_decode.codebook);
    try t.expectEqualStrings("spec1-w15", codebook_tables.tables[d.trunk_decode.table.?].name);
    const stq = base ++ [_][]const u8{ "--trunk", "stq" };
    const given = try expectPack(&(stq ++ [_][]const u8{ "--trunk-codebook", "spec1", "--trunk-codebook-table", "spec1-w15", "--expert-codebook", "pair1", "--experts-k", "2" }));
    try t.expectEqual(format.Codebook.spec1, given.trunk_decode.codebook);
    try t.expectEqual(format.Codebook.pair1, given.expert_codebook);
    try t.expectEqual(format.Window.w15, given.trunk_decode.window);

    try expectError(error.TrunkCodebookNeedsStq, parseArgs(&(base ++ [_][]const u8{ "--trunk-codebook", "spec1" }), null));
    try expectError(error.TrunkCodebookNeedsStq, parseArgs(&(base ++ [_][]const u8{ "--trunk-codebook-table", "spec1-w15" }), null));
    try expectError(error.TrunkCodebookNeedsStq, parseArgs(&(base ++ [_][]const u8{ "--trunk", "gptq", "--trunk-codebook", "spec1" }), null));
    try expectError(error.TrunkCodebookUnsupported, parseArgs(&(stq ++ [_][]const u8{ "--trunk-codebook", "pair1" }), null));
    try expectError(error.TrunkCodebookUnsupported, parseArgs(&(stq ++ [_][]const u8{ "--trunk-codebook", "stq-pair1" }), null));
    try expectError(error.CodebookTableMismatch, parseArgs(&(stq ++ [_][]const u8{ "--trunk-codebook-table", "pair1-w16-v1" }), null));
    try expectError(error.TrunkCodebookTableUnsupported, parseArgs(&(stq ++ [_][]const u8{ "--trunk-codebook-table", "spec1-w16" }), null));
    try expectError(error.BadFlagValue, parseArgs(&(stq ++ [_][]const u8{ "--trunk-codebook-table", "std1" }), null));
    try expectError(error.BadFlagValue, parseArgs(&(stq ++ [_][]const u8{ "--trunk-codebook-table", "spec1-nope" }), null));
}

test "convert cli: --trunk-k picks the STQ trunk's rate, 4 by default, and needs --trunk stq" {
    const t = std.testing;
    const base = [_][]const u8{ "pack", "--model", "m", "--out", "o" };
    const stq = base ++ [_][]const u8{ "--trunk", "stq" };
    try t.expectEqual(@as(u32, 64), (try expectPack(&stq)).trunk_rate.n);
    try t.expectEqual(@as(u32, 64), (try expectPack(&(stq ++ [_][]const u8{ "--trunk-k", "4" }))).trunk_rate.n);
    try t.expectEqual(@as(u32, 80), (try expectPack(&(stq ++ [_][]const u8{ "--trunk-k", "5" }))).trunk_rate.n);
    try t.expectEqual(@as(u32, 96), (try expectPack(&(stq ++ [_][]const u8{ "--trunk-k", "6" }))).trunk_rate.n);
    for ([_][]const u8{ "3", "7", "8", "6.0", "x" }) |bad| {
        var diag = Diag{};
        try expectError(error.BadFlagValue, parseArgs(&(stq ++ [_][]const u8{ "--trunk-k", bad }), &diag));
        try t.expectEqualStrings("--trunk-k", diag.flag);
    }
    try expectError(error.TrunkKNeedsStq, parseArgs(&(base ++ [_][]const u8{ "--trunk-k", "6" }), null));
    try expectError(error.TrunkKNeedsStq, parseArgs(&(base ++ [_][]const u8{ "--trunk", "gptq", "--trunk-k", "4" }), null));
}

test "convert cli: --drafter-k picks the drafter's bank rate, 4, 5 or 6, unset by default" {
    const t = std.testing;
    const base = [_][]const u8{ "pack", "--model", "m", "--out", "o" };
    try t.expect((try expectPack(&base)).drafter_rate == null);
    try t.expectEqual(@as(u32, 64), (try expectPack(&(base ++ [_][]const u8{ "--drafter-k", "4" }))).drafter_rate.?.n);
    try t.expectEqual(@as(u32, 80), (try expectPack(&(base ++ [_][]const u8{ "--drafter-k", "5" }))).drafter_rate.?.n);
    try t.expectEqual(@as(u32, 96), (try expectPack(&(base ++ [_][]const u8{ "--drafter-k", "6" }))).drafter_rate.?.n);
    for ([_][]const u8{ "3", "7", "x" }) |bad| {
        var diag = Diag{};
        try expectError(error.BadFlagValue, parseArgs(&(base ++ [_][]const u8{ "--drafter-k", bad }), &diag));
        try t.expectEqualStrings("--drafter-k", diag.flag);
    }
}

test "convert cli: --drafter-experts-k picks the drafter's routed-expert rate on the PAIR1 grid, unset by default" {
    const t = std.testing;
    const base = [_][]const u8{ "pack", "--model", "m", "--out", "o" };
    try t.expect((try expectPack(&base)).drafter_experts_n == null);
    try t.expectEqual(@as(u32, 40), (try expectPack(&(base ++ [_][]const u8{ "--drafter-experts-k", "2.5" }))).drafter_experts_n.?);
    try t.expectEqual(@as(u32, 32), (try expectPack(&(base ++ [_][]const u8{ "--drafter-experts-k", "2" }))).drafter_experts_n.?);
    for ([_][]const u8{ "1.25", "2.51", "x" }) |bad| {
        var diag = Diag{};
        try expectError(error.BadFlagValue, parseArgs(&(base ++ [_][]const u8{ "--drafter-experts-k", bad }), &diag));
        try t.expectEqualStrings("--drafter-experts-k", diag.flag);
    }
    try expectError(error.Pair1DrafterRateUnsupported, parseArgs(&(base ++ [_][]const u8{ "--drafter-experts-k", "4.5" }), null));
}

test "convert cli: the rate flags become the recipe's rates, and the recipe's own where unset" {
    const t = std.testing;
    const base = [_][]const u8{ "pack", "--model", "m", "--out", "o", "--trunk", "stq" };
    const unset = dsv41Rates(try expectPack(&base));
    try t.expectEqual(dsv41.default_trunk_rate.n, unset.trunk.n);
    try t.expect(unset.drafter == null);
    try t.expectEqual(dsv41.default_stage_rate.n, unset.drafter_experts.n);
    const set = dsv41Rates(try expectPack(&(base ++ [_][]const u8{ "--trunk-k", "5", "--drafter-k", "6", "--drafter-experts-k", "2.5" })));
    try t.expectEqual(@as(u32, 80), set.trunk.n);
    try t.expectEqual(@as(u32, 96), set.drafter.?.n);
    try t.expectEqual(@as(u32, 40), set.drafter_experts.n);
}

test "convert cli: per-command --help routes cleanly, lists every pack flag, and skips Metal boot" {
    const t = std.testing;
    const top_h = try expectParse(&.{"--help"});
    try t.expect(top_h.isHelp() and top_h.subcommand() == .top);
    const pack_h = try expectParse(&.{ "pack", "--help" });
    try t.expect(pack_h.isHelp() and pack_h.subcommand() == .pack);
    const pack_mid_h = try expectParse(&.{ "pack", "--model", "m", "-h" });
    try t.expect(pack_mid_h.isHelp() and pack_mid_h.subcommand() == .pack);
    try t.expectEqual(Subcommand.quant, (try expectParse(&.{ "quant", "--help" })).subcommand());
    try t.expectEqual(Subcommand.dequant, (try expectParse(&.{ "dequant", "--help" })).subcommand());
    try t.expectEqual(Subcommand.verify, (try expectParse(&.{ "verify", "--help" })).subcommand());
    try t.expectEqual(Subcommand.fold, (try expectParse(&.{ "fold", "--help" })).subcommand());
    try t.expectEqual(Subcommand.fold_loop, (try expectParse(&.{ "fold", "loop", "--help" })).subcommand());
    try t.expectEqual(Subcommand.fold_dspark, (try expectParse(&.{ "fold", "dspark", "--help" })).subcommand());

    for (value_flags) |row| try t.expect(std.mem.indexOf(u8, USAGE_PACK, row[0]) != null);
    for (switch_flags) |name| try t.expect(std.mem.indexOf(u8, USAGE_PACK, name) != null);

    try t.expect(skipsMetalBoot(&.{}));
    try t.expect(skipsMetalBoot(&.{"--help"}));
    try t.expect(skipsMetalBoot(&.{ "pack", "--help" }));
    try t.expect(skipsMetalBoot(&.{ "fold", "loop", "--help" }));
    try t.expect(skipsMetalBoot(&.{ "pack", "--unknown" }));
    try t.expect(!skipsMetalBoot(&.{ "pack", "--model", "m", "--out", "o" }));
    try t.expect(!skipsMetalBoot(&.{ "quant", "--in", "a", "--out", "b" }));
}

test "convert cli: --layer-cooldown and --cpu-threads default to off and parse whole positive counts" {
    const t = std.testing;
    const base = [_][]const u8{ "pack", "--model", "m", "--out", "o" };
    const d = try expectPack(&base);
    try t.expectEqual(@as(u32, 0), d.layer_cooldown);
    try t.expect(d.cpu_threads == null);
    try t.expectEqual(@as(u32, 15), (try expectPack(&(base ++ [_][]const u8{ "--layer-cooldown", "15" }))).layer_cooldown);
    try t.expectEqual(@as(u32, 0), (try expectPack(&(base ++ [_][]const u8{ "--layer-cooldown", "0" }))).layer_cooldown);
    try t.expectEqual(@as(?u32, 6), (try expectPack(&(base ++ [_][]const u8{ "--cpu-threads", "6" }))).cpu_threads);
    const bad_values = [_][2][]const u8{
        .{ "--layer-cooldown", "-1" }, .{ "--layer-cooldown", "x" }, .{ "--layer-cooldown", "1.5" }, .{ "--layer-cooldown", "" },
        .{ "--cpu-threads", "0" },     .{ "--cpu-threads", "-2" },   .{ "--cpu-threads", "x" },      .{ "--cpu-threads", "2.5" },
    };
    for (bad_values) |pair| {
        var diag = Diag{};
        try expectError(error.BadFlagValue, parseArgs(&(base ++ [_][]const u8{ pair[0], pair[1] }), &diag));
        try t.expectEqualStrings(pair[0], diag.flag);
    }
}

test "convert cli: stored boundaries beside an explicit --target none are refused, beside no --target or compensated they are not" {
    const t = std.testing;
    const base = [_][]const u8{ "pack", "--model", "m", "--out", "o", "--target-boundaries", "tb" };
    try expectError(error.TargetNoneWithBoundaries, parseArgs(&(base ++ [_][]const u8{ "--target", "none" }), null));
    try expectError(error.TargetNoneWithBoundaries, parseArgs(&.{ "pack", "--target", "none", "--model", "m", "--out", "o", "--target-boundaries", "tb" }, null));
    try t.expect((try expectPack(&base)).target == null);
    try t.expectEqual(Target.compensated, (try expectPack(&(base ++ [_][]const u8{ "--target", "compensated" }))).target.?);
    try t.expectEqual(Target.none, (try expectPack(&.{ "pack", "--model", "m", "--out", "o", "--target", "none" })).target.?);
}

test "convert cli: a missing rate plan file is named as one, not as a calibration file" {
    const t = std.testing;
    const io = t.io;
    var work = t.tmpDir(.{});
    defer work.cleanup();
    try work.dir.writeFile(io, .{ .sub_path = "calib.txt", .data = "x" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try work.dir.realPath(io, &buf)];
    const calib_path = try std.fmt.allocPrint(t.allocator, "{s}/calib.txt", .{dir});
    defer t.allocator.free(calib_path);
    const plan_path = try std.fmt.allocPrint(t.allocator, "{s}/plan.json", .{dir});
    defer t.allocator.free(plan_path);
    const cwd = std.Io.Dir.cwd();
    var opts = try expectPack(&.{ "pack", "--model", "m", "--out", "o", "--calib", calib_path, "--rate-plan", plan_path });
    const missing = missingFile(io, cwd, opts).?;
    try t.expectEqual(@as(ArgError, error.RatePlanFileMissing), missing.err);
    try t.expectEqualStrings(plan_path, missing.path);
    opts.calib = plan_path;
    try t.expectEqual(@as(ArgError, error.CalibFileMissing), missingFile(io, cwd, opts).?.err);
    try work.dir.writeFile(io, .{ .sub_path = "plan.json", .data = "{}" });
    opts.calib = calib_path;
    try t.expect(missingFile(io, cwd, opts) == null);
}

test "convert cli: quant, dequant, and verify parse their clean verbs and defaults" {
    const t = std.testing;
    const q_cmd = try expectParse(&.{ "quant", "--in", "w.safetensors", "--out", "w.stq.safetensors" });
    try t.expectEqual(Subcommand.quant, q_cmd.subcommand());
    const q = q_cmd.quant;
    try t.expectEqual(stq_tensor.Mode.quantize, q.stq.mode);
    try t.expectEqual(format.Codebook.spec1, q.stq.dec.codebook);
    try t.expectEqual(format.TileOrder.pair_major, q.stq.tile_order);
    try t.expectEqual(@as(u32, 64), q.stq.rate.n);
    try t.expectEqual(format.Window.w16, q.stq.dec.window);
    try t.expectEqualStrings("spec1-w16", codebook_tables.tables[q.stq.dec.table.?].name);
    try t.expect(q.stq.transpose);

    const q15 = (try expectParse(&.{ "quant", "--in", "a", "--out", "b", "--window", "15" })).quant;
    try t.expectEqual(format.Window.w15, q15.stq.dec.window);
    try t.expectEqualStrings("spec1-w15", codebook_tables.tables[q15.stq.dec.table.?].name);

    const qt15 = (try expectParse(&.{ "quant", "--in", "a", "--out", "b", "--codebook-table", "spec1-w15" })).quant;
    try t.expectEqual(format.Window.w15, qt15.stq.dec.window);
    try t.expectEqualStrings("spec1-w15", codebook_tables.tables[qt15.stq.dec.table.?].name);

    const q6 = (try expectParse(&.{ "quant", "--in", "a", "--out", "b", "--k", "6" })).quant;
    try t.expectEqual(@as(u32, 96), q6.stq.rate.n);
    try t.expectEqual(format.Window.w16, q6.stq.dec.window);
    try t.expectEqualStrings("spec1-w16", codebook_tables.tables[q6.stq.dec.table.?].name);

    const q8 = (try expectParse(&.{ "quant", "--in", "a", "--out", "b", "--k", "8" })).quant;
    try t.expectEqual(@as(u32, 128), q8.stq.rate.n);
    try t.expectEqual(format.Window.w16, q8.stq.dec.window);
    try t.expectEqualStrings("spec1-w16", codebook_tables.tables[q8.stq.dec.table.?].name);

    const p1 = (try expectParse(&.{ "quant", "--in", "a", "--out", "b", "--codebook", "pair1", "--k", "2", "--tile-order", "pack", "--no-transpose", "--include", "*.weight", "--exclude", "*norm*" })).quant;
    try t.expectEqual(format.Codebook.pair1, p1.stq.dec.codebook);
    try t.expectEqual(format.Window.w16, p1.stq.dec.window.effectiveForRate(p1.stq.rate));
    try t.expectEqual(format.TileOrder.pack, p1.stq.tile_order);
    try t.expect(!p1.stq.transpose);
    try t.expectEqual(@as(usize, 1), p1.include_len);
    try t.expectEqual(@as(usize, 1), p1.exclude_len);

    const dq_cmd = try expectParse(&.{ "dequant", "--in", "a", "--out", "b", "--dtype", "f16" });
    try t.expectEqual(Subcommand.dequant, dq_cmd.subcommand());
    try t.expectEqual(stq_tensor.Mode.dequantize, dq_cmd.dequant.stq.mode);
    try t.expectEqual(stq_tensor.OutDtype.f16, dq_cmd.dequant.stq.out_dtype);

    const ver_cmd = try expectParse(&.{ "verify", "--in", "a", "--stq", "b" });
    try t.expectEqual(Subcommand.verify, ver_cmd.subcommand());
    try t.expectEqual(stq_tensor.Mode.verify, ver_cmd.verify.stq.mode);

    try expectError(error.MissingIn, parseArgs(&.{ "quant", "--out", "b" }, null));
    try expectError(error.MissingOut, parseArgs(&.{ "quant", "--in", "a" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "quant", "--dequantize", "--in", "a", "--out", "b" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "quant", "--verify", "--in", "a", "--stq", "b" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "quant", "--in", "a", "--out", "b", "--dequantize" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "quant", "--in", "a", "--out", "b", "--verify" }, null));
    try expectError(error.MissingFlagValue, parseArgs(&.{ "quant", "--in", "a", "--out" }, null));
    try expectError(error.MissingIn, parseArgs(&.{ "dequant", "--out", "b" }, null));
    try expectError(error.MissingOut, parseArgs(&.{ "dequant", "--in", "a" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "dequant", "--in", "a", "--out", "b", "--k", "4" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "dequant", "--in", "a", "--out", "b", "--bogus" }, null));
    try expectError(error.MissingFlagValue, parseArgs(&.{ "dequant", "--in", "a", "--dtype" }, null));
    try expectError(error.MissingIn, parseArgs(&.{ "verify", "--stq", "b" }, null));
    try expectError(error.MissingStq, parseArgs(&.{ "verify", "--in", "a" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "verify", "--in", "a", "--stq", "b", "--out", "c" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "verify", "--in", "a", "--stq", "b", "--bogus" }, null));
    try expectError(error.MissingFlagValue, parseArgs(&.{ "verify", "--in", "a", "--stq" }, null));
    try expectError(error.Pair1WindowNot16, parseArgs(&.{ "quant", "--in", "a", "--out", "b", "--codebook", "pair1", "--k", "2", "--window", "15" }, null));
    try expectError(error.Pair1RateUnsupported, parseArgs(&.{ "quant", "--in", "a", "--out", "b", "--codebook", "pair1", "--k", "5.125" }, null));

    // Mixed-precision --k-rule and --recipe flags.
    const mix = (try expectParse(&.{
        "quant",    "--in",   "a",        "--out",             "b",        "--codebook",                    "pair1",    "--k",           "3",
        "--recipe", "r.json", "--k-rule", "*lm_head*=6:spec1", "--k-rule", "*self_attn*=5:spec1:spec1-w15", "--k-rule", "*router*=skip",
    })).quant;
    try t.expectEqualStrings("r.json", mix.stq.recipe_path);
    try t.expectEqual(@as(usize, 3), mix.rules_len);
    try t.expectEqual(@as(u32, 96), mix.rules_buf[0].rate.?.n);
    try t.expectEqual(format.Codebook.spec1, mix.rules_buf[0].codebook.?);
    try t.expect(mix.rules_buf[2].skip);

    try expectError(error.Pair1RateUnsupported, parseArgs(&.{ "quant", "--in", "a", "--out", "b", "--codebook", "pair1", "--k", "3", "--k-rule", "*lm_head*=6" }, null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "quant", "--in", "a", "--out", "b", "--k-rule", "badspec" }, null));
}

test "convert cli: --drafter-experts-k outside PAIR1's grid is refused even when --expert-codebook is omitted" {
    try expectError(error.Pair1DrafterRateUnsupported, parseArgs(&.{ "pack", "--model", "m", "--out", "o", "--drafter-experts-k", "4.5" }, null));
}

test "convert cli: a flag the source's arch does not honor, --trunk-from among them, is refused by name before anything runs" {
    const t = std.testing;
    var o: PackOptions = .{};
    o.trunk_from = "served";
    try t.expect(std.mem.startsWith(u8, archRefusal(o, .deepseek_v41).?, "TrunkFromUnsupported"));
    try t.expect(archRefusal(o, .qwen4_exp) == null);
    o = .{};
    o.drafter_experts_n = 40;
    try t.expect(std.mem.startsWith(u8, archRefusal(o, .qwen4_exp).?, "DrafterExpertsKDsv41Only"));
    try t.expect(archRefusal(o, .deepseek_v41) == null);
    try t.expect(archRefusal(.{}, .deepseek_v41) == null);
}

test "convert cli: a flag only the generic driver reads is refused on the DeepSeek-V4.1 writer" {
    const t = std.testing;
    const set = struct {
        fn cooldown(o: *PackOptions) void {
            o.layer_cooldown = 30;
        }
        fn calibFile(o: *PackOptions) void {
            o.calib = "c.txt";
        }
        fn calibTokens(o: *PackOptions) void {
            o.calib_tokens = 4096;
        }
        fn calibIds(o: *PackOptions) void {
            o.calib_ids = "t.u32";
            o.calib_windows = "w.json";
        }
        fn fisher(o: *PackOptions) void {
            o.fisher_dir = "f";
        }
        fn boundaries(o: *PackOptions) void {
            o.target_boundaries = "b";
        }
        fn target(o: *PackOptions) void {
            o.target = .compensated;
        }
        fn trunkMode(o: *PackOptions) void {
            o.trunk = .rtn;
        }
        fn bits(o: *PackOptions) void {
            o.trunk_bits = 6;
        }
        fn group(o: *PackOptions) void {
            o.trunk_group = 128;
        }
        fn precision(o: *PackOptions) void {
            o.factor_precision = .f32;
        }
    };
    const setters = [_]*const fn (*PackOptions) void{ set.cooldown, set.calibFile, set.calibTokens, set.calibIds, set.fisher, set.boundaries, set.target, set.trunkMode, set.bits, set.group, set.precision };
    for ([_]source.Arch{.deepseek_v41}) |arch| for (setters) |apply| {
        var o: PackOptions = .{};
        apply(&o);
        if (apply == set.precision or apply == set.fisher) {
            try t.expect(archRefusal(o, arch) == null);
        } else {
            try t.expect(std.mem.startsWith(u8, archRefusal(o, arch) orelse return error.TestUnexpectedResult, "FlagUnsupported"));
        }
    };
    // The generic driver reads them on a Qwen source.
    for (setters) |apply| {
        var o: PackOptions = .{};
        apply(&o);
        try t.expect(archRefusal(o, .qwen4_exp) == null);
    }
}

test "convert cli: --capture is refused on a source whose writer does not read it, and a calibration text where only Qwen builds one" {
    const t = std.testing;
    var o: PackOptions = .{};
    o.capture = "calib";
    for ([_]source.Arch{ .qwen4_exp, .mistral5 }) |arch|
        try t.expect(std.mem.startsWith(u8, archRefusal(o, arch) orelse return error.TestUnexpectedResult, "FlagUnsupported"));
    try t.expect(archRefusal(o, .deepseek_v41) == null);
    o = .{};
    o.drafter_rate = .{ .n = 64 };
    try t.expect(std.mem.startsWith(u8, archRefusal(o, .qwen4_exp).?, "DrafterKUnsupported"));
    o = .{};
    o.trunk = .stq;
    o.trunk_k_given = true;
    o.trunk_rate = .{ .n = 64 };
    try t.expect(archRefusal(o, .deepseek_v41) == null);
    o = .{};
    o.calib = "c.txt";
    for ([_]source.Arch{ .deepseek_v41, .mistral5 }) |arch|
        try t.expect(std.mem.startsWith(u8, archRefusal(o, arch) orelse return error.TestUnexpectedResult, "FlagUnsupported"));
}

test "convert cli: ResumeNothingToResume and ResumePackComplete carry actionable hints" {
    const t = std.testing;
    const nothing = errorDetail(error.ResumeNothingToResume) orelse return error.TestUnexpectedResult;
    try t.expect(std.mem.indexOf(u8, nothing, "--resume") != null);
    try t.expect(std.mem.indexOf(u8, nothing, "--out") != null);
    const done = errorDetail(error.ResumePackComplete) orelse return error.TestUnexpectedResult;
    try t.expect(std.mem.indexOf(u8, done, "config.json") != null);
    try t.expect(errorDetail(error.OutOfMemory) == null);
}

test "convert cli: fold loop parses pack, loop, base-model, calib, out, rate, and max-tokens" {
    const t = std.testing;
    const cmd = try parseArgs(&.{
        "fold",           "loop",     "--pack",
        "/tmp/pack",      "--loop",   "/tmp/loop",
        "--base-model",   "/tmp/src", "--calib",
        "/tmp/calib.txt", "--out",    "/tmp/f.st",
        "--rate",         "80",       "--max-tokens",
        "2048",
    }, null);
    try t.expectEqual(Subcommand.fold_loop, cmd.subcommand());
    const o = cmd.fold_loop;
    try t.expectEqualStrings("/tmp/pack", o.dsv41.pack_dir);
    try t.expectEqualStrings("/tmp/loop", o.dsv41.loop_dir.?);
    try t.expectEqualStrings("/tmp/src", o.dsv41.base_model_dir.?);
    try t.expectEqualStrings("/tmp/calib.txt", o.dsv41.calib_path.?);
    try t.expectEqualStrings("/tmp/f.st", o.dsv41.out_path.?);
    try t.expectEqual(@as(u32, 80), o.dsv41.rate.n);
    try t.expectEqual(@as(u32, 2048), o.dsv41.max_tokens);

    // Positional pack_dir still accepted.
    const pos = (try parseArgs(&.{ "fold", "loop", "/tmp/pack" }, null)).fold_loop;
    try t.expectEqualStrings("/tmp/pack", pos.dsv41.pack_dir);

    try expectError(error.MissingSubcommand, parseArgs(&.{"fold"}, null));
    try expectError(error.UnknownSubcommand, parseArgs(&.{ "fold", "nope" }, null));
    try expectError(error.MissingModel, parseArgs(&.{ "fold", "loop" }, null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "fold", "loop", "/tmp/pack", "--rate", "13" }, null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "fold", "loop", "/tmp/pack", "--rate", "16" }, null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "fold", "loop", "/tmp/pack", "--max-tokens", "0" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "fold", "loop", "/tmp/pack", "--bogus", "1" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "fold", "loop", "/tmp/pack", "--bogus" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "fold", "loop", "/tmp/pack", "extra" }, null));
    try expectError(error.MissingFlagValue, parseArgs(&.{ "fold", "loop", "/tmp/pack", "--rate" }, null));
    // Qwen4 arm mirrors the same pack/loop/out/rate args for auto-dispatch.
    try t.expectEqualStrings("/tmp/pack", o.qwen4.pack_dir);
    try t.expectEqualStrings("/tmp/loop", o.qwen4.loop_dir.?);
    try t.expectEqualStrings("/tmp/f.st", o.qwen4.out_path.?);
    try t.expectEqual(@as(u32, 80), o.qwen4.rate.n);
}

test "convert cli: fold dspark parses pack, adapter, loop, base-model, grams, out, and rate" {
    const t = std.testing;
    const cmd = try parseArgs(&.{
        "fold",       "dspark",       "--pack",
        "/tmp/pack",  "--adapter",    "/tmp/ad",
        "--loop",     "/tmp/loop",    "--base-model",
        "/tmp/src",   "--grams",      "/tmp/g.st",
        "--out",      "/tmp/fd.st",   "--rate",
        "80",         "--block-size", "15",
        "--pin-pass", "64",
    }, null);
    try t.expectEqual(Subcommand.fold_dspark, cmd.subcommand());
    const o = cmd.fold_dspark;
    try t.expectEqualStrings("/tmp/pack", o.dsv41.pack_dir);
    try t.expectEqualStrings("/tmp/ad", o.dsv41.adapter_dir);
    try t.expectEqualStrings("/tmp/loop", o.dsv41.loop_dir.?);
    try t.expectEqualStrings("/tmp/src", o.dsv41.base_model_dir.?);
    try t.expectEqualStrings("/tmp/g.st", o.dsv41.grams_path.?);
    try t.expectEqualStrings("/tmp/fd.st", o.dsv41.out_path.?);
    try t.expectEqual(@as(u32, 80), o.dsv41.rate.n);
    try t.expectEqual(@as(u32, 15), o.dsv41.block_size);
    try t.expectEqual(@as(u32, 64), o.dsv41.pin_pass);

    // Defaults: rate_n = 80, block_size = 0 (inherit base pack), optional flags null.
    const def_cmd = try parseArgs(&.{ "fold", "dspark", "/tmp/pack", "--adapter", "/tmp/ad" }, null);
    try t.expectEqual(Subcommand.fold_dspark, def_cmd.subcommand());
    const def = def_cmd.fold_dspark;
    try t.expectEqual(@as(u32, 80), def.dsv41.rate.n);
    try t.expectEqual(@as(u32, 0), def.dsv41.block_size);
    try t.expect(def.dsv41.loop_dir == null);
    try t.expect(def.dsv41.base_model_dir == null);
    try t.expect(def.dsv41.grams_path == null);
    try t.expect(def.dsv41.out_path == null);

    const b0 = (try parseArgs(&.{ "fold", "dspark", "/tmp/pack", "--adapter", "/tmp/ad", "--block-size", "0" }, null)).fold_dspark;
    try t.expectEqual(@as(u32, 0), b0.dsv41.block_size);
    const b12 = (try parseArgs(&.{ "fold", "dspark", "/tmp/pack", "--adapter", "/tmp/ad", "--block-size", "12" }, null)).fold_dspark;
    try t.expectEqual(@as(u32, 12), b12.dsv41.block_size);

    // Refusals: missing pack, missing adapter, bad rate, bad block-size, unknown flag.
    try expectError(error.MissingModel, parseArgs(&.{ "fold", "dspark" }, null));
    try expectError(error.MissingAdapter, parseArgs(&.{ "fold", "dspark", "/tmp/pack" }, null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "fold", "dspark", "/tmp/pack", "--adapter", "/tmp/ad", "--rate", "13" }, null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "fold", "dspark", "/tmp/pack", "--adapter", "/tmp/ad", "--rate", "16" }, null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "fold", "dspark", "/tmp/pack", "--adapter", "/tmp/ad", "--block-size", "16" }, null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "fold", "dspark", "/tmp/pack", "--adapter", "/tmp/ad", "--block-size", "17" }, null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "fold", "dspark", "/tmp/pack", "--adapter", "/tmp/ad", "--block-size", "abc" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "fold", "dspark", "/tmp/pack", "--adapter", "/tmp/ad", "--bogus", "1" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "fold", "dspark", "/tmp/pack", "--adapter", "/tmp/ad", "--bogus" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "fold", "dspark", "/tmp/pack", "extra", "--adapter", "/tmp/ad" }, null));
    try expectError(error.MissingFlagValue, parseArgs(&.{ "fold", "dspark", "/tmp/pack", "--adapter" }, null));
}

test "convert cli: empty string flag values are refused across all verbs" {
    const t = std.testing;
    // Pack optional path flags: empty string must be refused as BadFlagValue (not silently treated as unset).
    const pack_base = [_][]const u8{ "pack", "--model", "m", "--out", "o" };
    for ([_][]const u8{ "--calib", "--rate-plan", "--trunk-from", "--capture", "--fisher-dir", "--target-boundaries" }) |flag| {
        var diag = Diag{};
        try expectError(error.BadFlagValue, parseArgs(&(pack_base ++ [_][]const u8{ flag, "" }), &diag));
        try t.expectEqualStrings(flag, diag.flag);
    }
    try expectError(error.BadFlagValue, parseArgs(&(pack_base ++ [_][]const u8{ "--calib-ids", "", "--calib-windows", "" }), null));
    try expectError(error.BadFlagValue, parseArgs(&(pack_base ++ [_][]const u8{ "--target", "none", "--target-boundaries", "" }), null));

    // Quant optional path/glob flags: empty string must be refused.
    const quant_base = [_][]const u8{ "quant", "--in", "a", "--out", "b" };
    for ([_][]const u8{ "--hessians", "--recipe", "--include", "--exclude" }) |flag| {
        var diag = Diag{};
        try expectError(error.BadFlagValue, parseArgs(&(quant_base ++ [_][]const u8{ flag, "" }), &diag));
        try t.expectEqualStrings(flag, diag.flag);
    }

    // Dequant / verify empty values must be refused as BadFlagValue.
    try expectError(error.BadFlagValue, parseArgs(&.{ "dequant", "--in", "", "--out", "b" }, null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "verify", "--in", "a", "--stq", "" }, null));

    // Fold loop / fold dspark optional path flags: empty string must be refused at parse time.
    for ([_][]const u8{ "--loop", "--base-model", "--calib", "--out" }) |flag| {
        var diag = Diag{};
        try expectError(error.BadFlagValue, parseArgs(&.{ "fold", "loop", "--pack", "/tmp/p", flag, "" }, &diag));
        try t.expectEqualStrings(flag, diag.flag);
    }
    for ([_][]const u8{ "--loop", "--base-model", "--grams", "--out" }) |flag| {
        var diag = Diag{};
        try expectError(error.BadFlagValue, parseArgs(&.{ "fold", "dspark", "--pack", "/tmp/p", "--adapter", "/tmp/a", flag, "" }, &diag));
        try t.expectEqualStrings(flag, diag.flag);
    }
}

test "convert cli: missing flag value followed by another flag returns MissingFlagValue across all verbs" {
    const t = std.testing;
    var diag = Diag{};
    try expectError(error.MissingFlagValue, parseArgs(&.{ "pack", "--model", "m", "--out", "--resume" }, &diag));
    try t.expectEqualStrings("--out", diag.flag);

    diag = .{};
    try expectError(error.MissingFlagValue, parseArgs(&.{ "pack", "--out", "o", "--model", "--help" }, &diag));
    try t.expectEqualStrings("--model", diag.flag);
    try t.expect(skipsMetalBoot(&.{ "pack", "--out", "o", "--model", "--help" }));

    diag = .{};
    try expectError(error.MissingFlagValue, parseArgs(&.{ "quant", "--in", "a.st", "--out", "--no-transpose" }, &diag));
    try t.expectEqualStrings("--out", diag.flag);

    diag = .{};
    try expectError(error.MissingFlagValue, parseArgs(&.{ "dequant", "--in", "--out", "b.st" }, &diag));
    try t.expectEqualStrings("--in", diag.flag);

    diag = .{};
    try expectError(error.MissingFlagValue, parseArgs(&.{ "verify", "--in", "--stq", "b.st" }, &diag));
    try t.expectEqualStrings("--in", diag.flag);

    diag = .{};
    try expectError(error.MissingFlagValue, parseArgs(&.{ "fold", "loop", "--pack", "/tmp/p", "--out", "--rate", "80" }, &diag));
    try t.expectEqualStrings("--out", diag.flag);

    diag = .{};
    try expectError(error.MissingFlagValue, parseArgs(&.{ "fold", "dspark", "--pack", "/tmp/p", "--adapter", "--out", "/tmp/fd.st" }, &diag));
    try t.expectEqualStrings("--adapter", diag.flag);
}

test "convert cli: unhonoredFlag refuses calib-ids/windows on own-writer archs, explicit --trunk gptq, driver flags on qwen4 --trunk stq, and dsv41-only fold loop flags on qwen4" {
    const t = std.testing;
    // 1. `--trunk stq --trunk-k 6 --calib-ids ... --calib-windows ...` must be refused on deepseek_v41.
    const stq_calib = try expectPack(&.{
        "pack",     "--model", "m",         "--out", "o",           "--capture", "cap",
        "--trunk",  "stq",     "--trunk-k", "6",     "--calib-ids", "ids.u32",   "--calib-windows",
        "win.json",
    });
    for ([_]source.Arch{.deepseek_v41}) |arch| {
        const why = archRefusal(stq_calib, arch) orelse return error.TestUnexpectedResult;
        try t.expect(std.mem.startsWith(u8, why, "FlagUnsupported"));
    }

    // 2. Explicit `--trunk gptq` must be refused on own-writer archs (they always write STQ trunks, never GPTQ affine).
    const explicit_gptq = try expectPack(&.{ "pack", "--model", "m", "--out", "o", "--capture", "cap", "--trunk", "gptq" });
    for ([_]source.Arch{.deepseek_v41}) |arch| {
        const why = archRefusal(explicit_gptq, arch) orelse return error.TestUnexpectedResult;
        try t.expect(std.mem.startsWith(u8, why, "FlagUnsupported"));
    }

    // 3. On qwen4_exp `--trunk stq`, flags that `convertStqTrunk` never passes to `trunk_stq.run` must be refused.
    const qwen_stq_ignored = try expectPack(&.{
        "pack",        "--model", "m",               "--out",    "o",           "--trunk", "stq", "--trunk-from", "base",
        "--calib-ids", "ids.u32", "--calib-windows", "win.json", "--rate-plan", "p.json",
    });
    const why_qwen = archRefusal(qwen_stq_ignored, .qwen4_exp) orelse return error.TestUnexpectedResult;
    try t.expect(std.mem.startsWith(u8, why_qwen, "FlagUnsupported"));

    // 4. `fold loop` targeting Qwen4 refuses `--base-model` and `--max-tokens`.
    const fl_base = (try expectParse(&.{ "fold", "loop", "--pack", "/tmp/p", "--base-model", "/tmp/src" })).fold_loop;
    try t.expect(std.mem.startsWith(u8, foldLoopQwen4Refusal(fl_base) orelse return error.TestUnexpectedResult, "FlagUnsupported"));
    const fl_toks = (try expectParse(&.{ "fold", "loop", "--pack", "/tmp/p", "--max-tokens", "1024" })).fold_loop;
    try t.expect(std.mem.startsWith(u8, foldLoopQwen4Refusal(fl_toks) orelse return error.TestUnexpectedResult, "FlagUnsupported"));
    const fl_ok = (try expectParse(&.{ "fold", "loop", "--pack", "/tmp/p" })).fold_loop;
    try t.expect(foldLoopQwen4Refusal(fl_ok) == null);
}

test "convert cli: fold loop and fold dspark refuse empty positionals and conflicting positional plus --pack" {
    // Empty positional args must not be silently swallowed before a real path.
    try expectError(error.BadFlagValue, parseArgs(&.{ "fold", "loop", "", "/tmp/pack" }, null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "fold", "loop", "--pack", "", "/tmp/pack" }, null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "fold", "dspark", "", "/tmp/pack", "--adapter", "/tmp/ad" }, null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "fold", "dspark", "--pack", "", "/tmp/pack", "--adapter", "/tmp/ad" }, null));

    // Passing both a positional pack and --pack/--model must be refused symmetrically (in either order).
    try expectError(error.UnknownFlag, parseArgs(&.{ "fold", "loop", "/tmp/a", "--pack", "/tmp/b" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "fold", "loop", "--pack", "/tmp/b", "/tmp/a" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "fold", "dspark", "/tmp/a", "--pack", "/tmp/b", "--adapter", "/tmp/ad" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "fold", "dspark", "--pack", "/tmp/b", "/tmp/a", "--adapter", "/tmp/ad" }, null));
}

test "convert cli: bento quant Pair1RateUnsupported error names --k rather than pack-only --experts-k" {
    const t = std.testing;
    try expectError(error.UnknownFlag, parseArgs(&.{ "quant", "--in", "a", "--out", "b", "--experts-k", "2" }, null));
    var diag = Diag{};
    try expectError(error.Pair1RateUnsupported, parseArgs(&.{ "quant", "--in", "a", "--out", "b", "--codebook", "pair1", "--k", "5.125" }, &diag));
    try t.expect(std.mem.indexOf(u8, argMessage(error.Pair1RateUnsupported), "--experts-k") == null);
    try t.expect(std.mem.indexOf(u8, argMessageFor(error.Pair1RateUnsupported, .quant), "--k") != null);
    try t.expect(std.mem.indexOf(u8, argMessageFor(error.Pair1RateUnsupported, .quant), "--experts-k") == null);
    try t.expect(std.mem.indexOf(u8, argMessageFor(error.Pair1RateUnsupported, .pack), "--experts-k") != null);
}

test "bento pair1 i8 awareness for quant and pack" {
    const t = std.testing;
    const base_q = [_][]const u8{ "quant", "--in", "a", "--out", "b", "--codebook", "pair1" };
    const base_p = [_][]const u8{ "pack", "--model", "a", "--out", "b" };
    try t.expectEqual(.blend, (try parseArgs(&base_q, null)).pair1I8Aware());
    try t.expectEqual(.blend, (try parseArgs(&base_p, null)).pair1I8Aware());
    inline for (.{ .off, .pure, .blend }) |mode| {
        try t.expectEqual(mode, (try parseArgs(&(base_q ++ .{ "--pair1-i8-aware", @tagName(mode) }), null)).quant.pair1_i8_aware);
        try t.expectEqual(mode, (try parseArgs(&(base_q ++ .{"--pair1-i8-aware=" ++ @tagName(mode)}), null)).quant.pair1_i8_aware);
        try t.expectEqual(mode, (try parseArgs(&(base_p ++ .{ "--pair1-i8-aware", @tagName(mode) }), null)).pack.pair1_i8_aware);
        try t.expectEqual(mode, (try parseArgs(&(base_p ++ .{"--pair1-i8-aware=" ++ @tagName(mode)}), null)).pack.pair1_i8_aware);
    }
    var diag = Diag{};
    try expectError(error.BadFlagValue, parseArgs(&(base_q ++ .{"--pair1-i8-aware=no"}), &diag));
    try t.expectEqualStrings("--pair1-i8-aware", diag.flag);
    diag = .{};
    try expectError(error.BadFlagValue, parseArgs(&(base_p ++ .{"--pair1-i8-aware="}), &diag));
    try t.expectEqualStrings("--pair1-i8-aware", diag.flag);
    diag = .{};
    try expectError(error.MissingFlagValue, parseArgs(&(base_p ++ .{"--pair1-i8-aware"}), &diag));
    try t.expectEqualStrings("--pair1-i8-aware", diag.flag);
    diag = .{};
    try expectError(error.MissingFlagValue, parseArgs(&(base_q ++ .{"--pair1-i8-aware"}), &diag));
    try t.expectEqualStrings("--pair1-i8-aware", diag.flag);
}

test "pair1 window 18 CLI rate and codec limits" {
    const args = [_][]const u8{ "quant", "--in", "a", "--out", "b", "--pair1-window", "18" };
    const q = (try expectParse(&(args ++ [_][]const u8{ "--codebook", "pair1", "--k", "2.75" }))).quant;
    try std.testing.expectEqual(format.Window.w18, q.stq.dec.window);
    try std.testing.expectEqual(.blend, q.pair1_i8_aware);
    const pure = (try expectParse(&(args ++ [_][]const u8{ "--codebook", "pair1", "--k", "2.75", "--pair1-i8-aware=pure" }))).quant;
    try std.testing.expectEqual(.pure, pure.pair1_i8_aware);
    try std.testing.expectEqual(format.Window.w18, pure.stq.dec.window);
    try expectError(error.Pair1RateUnsupported, parseArgs(&(args ++ [_][]const u8{ "--codebook", "pair1", "--k", "2.625" }), null));
    try expectError(error.BadFlagValue, parseArgs(&args, null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "quant", "--in", "a", "--out", "b", "--codebook", "pair1", "--k", "2.75", "--window", "18" }, null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "pack", "--model", "m", "--out", "o", "--expert-codebook", "pair1", "--experts-k", "2.75", "--window", "18" }, null));
    try expectError(error.Pair1DrafterRateUnsupported, parseArgs(&.{ "pack", "--model", "m", "--out", "o", "--expert-codebook", "pair1", "--pair1-window", "18", "--experts-k", "2.75", "--drafter-experts-k", "2.5" }, null));
    _ = try expectPack(&.{ "pack", "--model", "m", "--out", "o", "--expert-codebook", "pair1", "--pair1-window", "16+18", "--experts-k", "2.75", "--drafter-experts-k", "2.5" });
}

test "pair1 window auto and 16+18 on either side of K3" {
    const t = std.testing;
    for ([_][]const u8{ "16+18", "auto" }) |value| {
        for ([_][]const u8{ "2.75", "3" }) |k| {
            const q = (try expectParse(&.{ "quant", "--in", "a", "--out", "b", "--codebook", "pair1", "--pair1-window", value, "--k", k })).quant;
            try t.expectEqual(format.Window.w16_18, q.stq.dec.window);
            const p = try expectPack(&.{ "pack", "--model", "m", "--out", "o", "--expert-codebook", "pair1", "--pair1-window", value, "--experts-k", k });
            try t.expectEqual(format.Window.w16_18, p.window);
        }
        try expectError(error.BadFlagValue, parseArgs(&.{ "quant", "--in", "a", "--out", "b", "--codebook", "spec1", "--pair1-window", value }, null));
        try expectError(error.BadFlagValue, parseArgs(&.{ "pack", "--model", "m", "--out", "o", "--expert-codebook", "spec1", "--pair1-window", value }, null));
    }
}

test "cli dsv41 fisher sources cannot overlap and local SwiGLU is DeepSeek only" {
    const base = [_][]const u8{ "pack", "--model", "m", "--out", "o" };
    const offline = try expectPack(&(base ++ [_][]const u8{ "--fisher-dir", "fish" }));
    try std.testing.expectEqualStrings("fish", offline.fisher_dir);
    try std.testing.expect(archRefusal(offline, .deepseek_v41) == null);
    try std.testing.expect(archRefusal(offline, .qwen4_exp) == null);
    const local = try expectPack(&(base ++ [_][]const u8{"--fisher-swiglu"}));
    try std.testing.expect(local.fisher_swiglu and !offline.fisher_swiglu);
    try std.testing.expect(archRefusal(local, .deepseek_v41) == null);
    for ([_]source.Arch{ .qwen4_exp, .mistral5 }) |arch| {
        try std.testing.expect(std.mem.startsWith(u8, archRefusal(local, arch) orelse return error.TestUnexpectedResult, "FisherSwigluDsv41Only"));
    }
    try expectError(error.FisherSourceConflict, parseArgs(&(base ++ [_][]const u8{ "--fisher-swiglu", "--fisher-dir", "fish" }), null));
    try expectError(error.FisherSourceConflict, parseArgs(&(base ++ [_][]const u8{ "--fisher-dir", "fish", "--fisher-swiglu" }), null));
    try expectError(error.BadFlagValue, parseArgs(&(base ++ [_][]const u8{ "--fisher-dir", "" }), null));
}

test "cli dsv41 fisher scale options validate sources and numeric boundaries" {
    const base = [_][]const u8{ "pack", "--model", "m", "--out", "o" };
    const offline = try expectPack(&(base ++ [_][]const u8{ "--fisher-dir", "f", "--fisher-power", "0.5", "--fisher-max-ratio", "1.5", "--fisher-down-only" }));
    try std.testing.expectEqual(@as(f64, 0.5), offline.fisher_config.power);
    try std.testing.expectEqual(@as(f64, 1.5), offline.fisher_config.max_ratio);
    try std.testing.expect(offline.fisher_config.down_only);
    const local = try expectPack(&(base ++ [_][]const u8{ "--fisher-max-ratio", "1", "--fisher-swiglu" }));
    try std.testing.expectEqual(@as(f64, 1), local.fisher_config.max_ratio);
    for ([_][]const u8{ "0", "-1", "0.501", "nan", "inf" }) |bad|
        try expectError(error.BadFlagValue, parseArgs(&(base ++ [_][]const u8{ "--fisher-swiglu", "--fisher-power", bad }), null));
    for ([_][]const u8{ "0", "0.99", "nan", "inf" }) |bad|
        try expectError(error.BadFlagValue, parseArgs(&(base ++ [_][]const u8{ "--fisher-swiglu", "--fisher-max-ratio", bad }), null));
    try expectError(error.FisherSourceRequired, parseArgs(&(base ++ [_][]const u8{ "--fisher-power", "0.25" }), null));
    try expectError(error.FisherDirectoryRequired, parseArgs(&(base ++ [_][]const u8{ "--fisher-down-only", "--fisher-swiglu" }), null));
}

test "cli dsv41 fisher combo accepts disjoint sources" {
    const base = [_][]const u8{ "pack", "--model", "m", "--out", "o" };
    const opts = try expectPack(&(base ++ [_][]const u8{ "--fisher-swiglu", "--fisher-dir", "fish", "--fisher-down-only", "--fisher-max-ratio", "1.5" }));
    try std.testing.expect(opts.fisher_swiglu and opts.fisher_config.down_only);
    try std.testing.expectEqualStrings("fish", opts.fisher_dir);
    try std.testing.expectEqual(1.5, opts.fisher_config.max_ratio);
    try std.testing.expect(archRefusal(opts, .deepseek_v41) == null);
}

test "cli dsv41 embed-bits accepts only 4 or 8 on DeepSeek" {
    const base = [_][]const u8{ "pack", "--model", "m", "--out", "o", "--embed-bits" };
    for ([_][]const u8{ "4", "8" }) |v| {
        const opts = try expectPack(&(base ++ [_][]const u8{v}));
        try std.testing.expectEqual(@as(u32, v[0] - '0'), opts.embed_bits.?);
        try std.testing.expect(archRefusal(opts, .deepseek_v41) == null);
        try std.testing.expect(archRefusal(opts, .qwen4_exp) != null);
    }
    for ([_][]const u8{ "0", "6", "16", "x" }) |v|
        try expectError(error.BadFlagValue, parseArgs(&(base ++ [_][]const u8{v}), null));
}

test "convert cli: Mistral 5 codecs and in-place worker bounds" {
    const t = std.testing;
    const o = (try expectParse(&.{ "pack-mistral5", "--model", "m", "--out", "o", "--vision-codec", "bf16", "--trunk-codec", "fast8", "--output-codec", "bf16" })).pack_mistral5;
    try t.expect(o.m5.vision_codec == .bf16 and o.m5.trunk_codec == .fast8 and o.m5.output_codec == .bf16);
    try t.expectEqual(2, (try expectParse(&.{ "vision-mistral5", "--model", "m", "--workers", "2" })).vision_mistral5.workers);
    try expectError(error.BadFlagValue, parseArgs(&.{ "vision-mistral5", "--model", "m", "--workers", "0" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "vision-mistral5", "--model", "m", "--out", "o" }, null));
    try expectError(error.MissingOut, parseArgs(&.{ "pack-mistral5", "--model", "m" }, null));
}

test "M5 PAIR1 CLI locks dense codecs and requires capture" {
    const o = (try expectParse(&.{ "pack-mistral5-stq", "--model", "m", "--out", "o", "--capture", "c", "--resume", "--embed-codec", "fast6_g1", "--output-codec", "fast6_g1" })).pack_mistral5_stq;
    try std.testing.expect(o.resuming and o.m5.embed_codec == .fast6_g1 and o.m5.output_codec == .fast6_g1);
    try std.testing.expectEqual(null, o.layer_range);
    const r = (try expectParse(&.{ "pack-mistral5-stq", "--model", "m", "--out", "o", "--capture", "c", "--layer-range", "19..37" })).pack_mistral5_stq.layer_range.?;
    try std.testing.expectEqual(@as(usize, 19), r.start);
    try std.testing.expectEqual(@as(usize, 37), r.end);
    const single = (try expectParse(&.{ "pack-mistral5-stq", "--model", "m", "--out", "o", "--capture", "c", "--layer-range", "35" })).pack_mistral5_stq.layer_range.?;
    try std.testing.expectEqual(@as(usize, 35), single.start);
    try std.testing.expectEqual(@as(usize, 35), single.end);
    for ([_][]const u8{ "0", "0..5", "10..5", "5..", "..5", "abc" }) |bad|
        try expectError(error.BadFlagValue, parseArgs(&.{ "pack-mistral5-stq", "--model", "m", "--out", "o", "--capture", "c", "--layer-range", bad }, null));
    try expectError(error.MissingM5Capture, parseArgs(&.{ "pack-mistral5-stq", "--model", "m", "--out", "o" }, null));
}

test "M5 PAIR1 CLI accepts fractional targets and validates the W1 gap" {
    const args = [_][]const u8{ "pack-mistral5-stq", "--model", "m", "--out", "o", "--capture", "c" };
    const defaults = (try expectParse(&args)).pack_mistral5_stq.rates;
    try std.testing.expectEqual(20, defaults.target_tenths);
    try std.testing.expectEqual(8, defaults.w1_bonus_n);
    const flash = args ++ [_][]const u8{ "--target-bpw", "2.4", "--scrub-floor" };
    try std.testing.expect(!(try expectParse(&(flash ++ [_][]const u8{"off"}))).pack_mistral5_stq.rates.config(true).scrub_floor);
    try std.testing.expect((try expectParse(&(flash ++ [_][]const u8{"on"}))).pack_mistral5_stq.rates.config(true).scrub_floor);
    try expectError(error.BadFlagValue, parseArgs(&(flash ++ [_][]const u8{"yes"}), null));
    const set = (try expectParse(&(args ++ [_][]const u8{ "--target-bpw", "2.75", "--w1-bonus", "0.25", "--rates", "2.25,2.5,3,3.5", "--floor-max-frac", "0.25" }))).pack_mistral5_stq.rates;
    try std.testing.expectEqual(27.5, set.target_tenths);
    try std.testing.expectEqual(4, set.w1_bonus_n);
    try std.testing.expectEqualSlices(u8, &.{ 36, 40, 48, 56 }, set.config(false).rateList());
    try std.testing.expectEqual(0.25, set.config(false).floor_max_frac);
    for ([_][]const u8{ "2.5", "3,2.5", "2.5,2.5", "1.0,2.0", "2.1,3.0", "2.5,4.5", "" }) |bad|
        try expectError(error.BadFlagValue, parseArgs(&(args ++ [_][]const u8{ "--rates", bad }), null));
    for ([_][]const u8{ "-0.1", "-0.0", "1.1", "nan" }) |bad|
        try expectError(error.BadFlagValue, parseArgs(&(args ++ [_][]const u8{ "--floor-max-frac", bad }), null));
    // Target must stay feasible inside custom --rates and --floor-max-frac bounds.
    try expectError(error.BadFlagValue, parseArgs(&(args ++ [_][]const u8{ "--target-bpw", "3.75", "--rates", "2.25,2.5,3,3.5" }), null));
    try expectError(error.BadFlagValue, parseArgs(&(args ++ [_][]const u8{ "--rates", "2.25,2.5,3,3.5" }), null));
    try expectError(error.BadFlagValue, parseArgs(&(args ++ [_][]const u8{ "--target-bpw", "2.4", "--rates", "2.25,2.5,3,3.5", "--floor-max-frac", "0" }), null));
    try expectError(error.BadFlagValue, parseArgs(&(args ++ [_][]const u8{ "--target-bpw", "2.25", "--rates", "2.25,2.5,3,3.5", "--floor-max-frac", "0.25" }), null));
    for ([_][]const u8{ "nan", "inf", "1.5", "4.1" }) |bad|
        try expectError(error.BadFlagValue, parseArgs(&(args ++ [_][]const u8{ "--target-bpw", bad }), null));
    try expectError(error.BadFlagValue, parseArgs(&(args ++ [_][]const u8{ "--w1-bonus", "-0.5" }), null));
}

test "M5 hybrid probe CLI skips Metal and validates inputs" {
    const args = [_][]const u8{ "probe-mistral5-stq", "--partial", "p", "--base", "b", "--ref", "r", "--keep-tmp" };
    const o = (try expectParse(&args)).probe_mistral5_stq;
    try std.testing.expect(skipsMetalBoot(&args) and o.keep);
    try std.testing.expectEqual(2048, o.ctx);
    try expectError(error.MissingProbeInputs, parseArgs(args[0..5], null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "probe-mistral5-stq", "--baseline-kld", "nan" }, null));
}

const tune_base = [_][]const u8{ "tune", "--pack", "p", "--source", "s", "--plan", "c", "--work", "w" };

test "tune_cli: modes, help and Metal boot" {
    const t = std.testing;
    try t.expect(skipsMetalBoot(&.{ "tune", "--help" }));
    try t.expect((try expectParse(&.{ "tune", "--help" })).isHelp());
    try t.expect(!skipsMetalBoot(&tune_base));
    try t.expect(!skipsMetalBoot(&.{ "tune", "--pack", "p", "--source", "s", "--plan", "c", "--mode", "probe" }));
    try t.expect(skipsMetalBoot(&(tune_base ++ .{ "--mode", "preflight" })));
    const write = [_][]const u8{ "tune", "--mode", "write", "--pack", "p", "--work", "w", "--out", "o" };
    try t.expect(skipsMetalBoot(&write));
    try t.expectEqual(.write, (try expectParse(&write)).tune.mode);
    try expectError(error.MissingOut, expectParse(write[0..7]));
    try expectError(error.MissingFlagValue, expectParse(tune_base[0..8]));
    try expectError(error.MissingTuneWork, expectParse(tune_base[0..7]));
    try expectError(error.UnknownFlag, expectParse(&(tune_base ++ .{"--bogus"})));
}

test "tune_cli: all training and distributed options" {
    const t = std.testing;
    const o = try expectParse(&(tune_base ++ .{
        "--mode",            "run", "--which",            "best-scored", "--groups",       "ebnhgr",   "--epochs",            "2",         "--max-steps",         "3",
        "--evals-per-epoch", "5",   "--lr",               "0.1",         "--trunk-lr",     "0.2",      "--norm-lr",           "0.3",       "--group-scale-lr",    "0.4",
        "--router-lr",       "0.5", "--weight-decay",     "0.6",         "--lr-schedule",  "constant", "--soft-coverage-tau", "2.5",       "--min-expert-tokens", "7",
        "--coverage-stride", "8",   "--cotangent-target", "16",          "--batch-tokens", "42",       "--eval-batch-tokens", "84",        "--val-windows",       "1",
        "--head-chunk",      "32",  "--checkpoint-every", "9",           "--seed",         "123",      "--min-free-gb",       "0",         "--resident-codes-gb", "0",
        "--probe-window",    "4",   "--dp-world",         "2",           "--dp-rank",      "1",        "--dp-master",         "host:1234", "--dp-timeout",        "90",
        "--json-out",        "j",   "--out",              "o",
    }));
    try t.expectEqual(.tune, o.subcommand());
    try t.expectEqualDeep(tune_types.TuneConfig{
        .pack_dir = "p",
        .source_dir = "s",
        .plan_dir = "c",
        .work_dir = "w",
        .out_dir = "o",
        .json_out = "j",
        .export_which = .best_scored,
        .groups = try tune_types.GroupMask.parse("ebnhgr"),
        .epochs = 2,
        .max_steps = 3,
        .evals_per_epoch = 5,
        .lr = 0.1,
        .trunk_lr = 0.2,
        .norm_lr = 0.3,
        .group_scale_lr = 0.4,
        .router_lr = 0.5,
        .weight_decay = 0.6,
        .lr_schedule = .constant,
        .soft_coverage_tau = 2.5,
        .min_expert_tokens = 7,
        .coverage_stride = 8,
        .cotangent_target = 16,
        .batch_tokens = 42,
        .eval_batch_tokens = 84,
        .val_windows = 1,
        .head_chunk = 32,
        .checkpoint_every = 9,
        .seed = 123,
        .min_free_gb = 0,
        .resident_codes_gb = 0,
        .probe_window = 4,
        .dp_world = 2,
        .dp_rank = 1,
        .dp_master = "host:1234",
        .dp_timeout_s = 90,
    }, o.tune);
}

test "tune_cli: refuse invalid policy and rank before boot" {
    _ = try expectParse(&(tune_base ++ .{ "--dp-master", "host:65535", "--dp-timeout", "9000000000000", "--resident-codes-gb", "17179869183" }));
    for ([_][2][]const u8{
        .{ "--mode", "train" },               .{ "--which", "bad" },                     .{ "--groups", "ex" },         .{ "--lr-schedule", "linear" },
        .{ "--dp-world", "0" },               .{ "--dp-rank", "1" },                     .{ "--dp-world", "2" },        .{ "--dp-timeout", "0" },
        .{ "--soft-coverage-tau", "-1" },     .{ "--lr", "nan" },                        .{ "--lr", "0" },              .{ "--lr", "-1" },
        .{ "--batch-tokens", "0" },           .{ "--eval-batch-tokens", "-1" },          .{ "--coverage-stride", "0" }, .{ "--epochs", "0" },
        .{ "--dp-master", "host" },           .{ "--dp-master", ":123" },                .{ "--dp-master", "a:0" },     .{ "--dp-master", "a:65536" },
        .{ "--dp-master", "h\x00:1" },        .{ "--dp-master", "h:x" },                 .{ "--dp-master", "a:b:1" },   .{ "--dp-master", "" },
        .{ "--dp-timeout", "9000000000001" }, .{ "--resident-codes-gb", "17179869184" }, .{ "--min-free-gb", "inf" },   .{ "--resident-codes-gb", "-1" },
    }) |pair| {
        var diag = Diag{};
        try expectError(error.BadFlagValue, parseArgs(&(tune_base ++ pair), &diag));
        try std.testing.expectEqual(.tune, diag.subcommand);
    }
}

test "tune_cli: CPU-only Mistral 5 token backfill requires all paths" {
    const args = [_][]const u8{ "backfill-mistral5-tokens", "--model", "m", "--prompts", "p", "--capture", "c" };
    const opts = (try parseArgs(&args, null)).backfill_mistral5_tokens;
    try std.testing.expect(skipsMetalBoot(&args));
    try std.testing.expectEqualStrings("m", opts.model);
    try std.testing.expectEqualStrings("p", opts.prompts);
    try std.testing.expectEqualStrings("c", opts.capture);
    try expectError(error.MissingM5Prompts, parseArgs(args[0..3], null));
    try expectError(error.MissingM5Capture, parseArgs(args[0..5], null));
    try expectError(error.UnknownFlag, parseArgs(&(args ++ .{ "--workers", "1" }), null));
}

test "tune_cli: Mistral 5 calibration layout and prompt windows" {
    if (comptime @hasDecl(host, "has_mistral5") and !host.has_mistral5) return;
    const capture = host.mistral5_calib_capture;
    try capture.testCaptureLayout();
    try capture.testDisabledRows();
    try capture.testPromptWindows();
}

test "tune_cli: 3-studio TB5 DP flags for Mistral 5" {
    const t = std.testing;
    for ([_][]const u8{ "0", "1", "2" }, 0..) |rank_str, rank| {
        const o = try expectParse(&(tune_base ++ .{
            "--dp-world", "3", "--dp-rank", rank_str, "--dp-master", "192.168.2.1:29500", "--dp-timeout", "180",
        }));
        try t.expectEqual(.tune, o.subcommand());
        try t.expectEqual(@as(u32, 3), o.tune.dp_world);
        try t.expectEqual(@as(u32, @intCast(rank)), o.tune.dp_rank);
        try t.expectEqualStrings("192.168.2.1:29500", o.tune.dp_master);
        try t.expectEqual(@as(f64, 180), o.tune.dp_timeout_s);
    }
    if (parseArgs(&(tune_base ++ .{
        "--dp-world", "3", "--dp-rank", "3", "--dp-master", "192.168.2.1:29500",
    }), null)) |_| return error.TestExpectedError else |err| try t.expectEqual(error.BadFlagValue, err);
    if (parseArgs(&(tune_base ++ .{
        "--dp-world", "3", "--dp-rank", "0",
    }), null)) |_| return error.TestExpectedError else |err| try t.expectEqual(error.BadFlagValue, err);
}

test "tune_cli: --eigen-swa and --which eigen-swa" {
    const t = std.testing;
    try t.expect(!(try expectParse(&tune_base)).tune.eigen_swa);
    const enabled = try expectParse(&(tune_base ++ .{ "--eigen-swa", "--which", "eigen-swa" }));
    try t.expect(enabled.tune.eigen_swa);
    try t.expectEqual(tune_types.ExportWhich.eigen_swa, enabled.tune.export_which);
    const write = [_][]const u8{ "tune", "--mode", "write", "--pack", "p", "--work", "w", "--out", "o", "--which", "eigen-swa" };
    try t.expect(skipsMetalBoot(&write));
    try t.expectEqual(tune_types.ExportWhich.eigen_swa, (try expectParse(&write)).tune.export_which);
    try expectError(error.BadFlagValue, parseArgs(&(tune_base ++ .{ "--which", "eigen_swa" }), null));
}

test "convert cli: Hy4 distributed capture" {
    const base = [_][]const u8{ "pack", "--model", "m", "--out", "o" };
    try expectError(error.CaptureMissing, validateHy4Capture(try expectPack(&base)));
    try validateHy4Capture(try expectPack(&(base ++ [_][]const u8{"--identity-hessian"})));
    try expectError(error.CaptureConflict, validateHy4Capture(try expectPack(&(base ++ [_][]const u8{ "--capture", "c", "--identity-hessian" }))));
    for ([_][]const u8{ "0-13", "14..27", "28-41" }, 0..) |range, i| {
        const opts = try expectPack(&(base ++ [_][]const u8{ "--capture", "c", "--layer-range", range }));
        try validateHy4Capture(opts);
        try std.testing.expect(opts.hy4_range.?.lo == i * 14 and opts.hy4_range.?.hi == i * 14 + 13);
        try std.testing.expect(archRefusal(opts, .deepseek_v41) != null);
    }
    for ([_][]const u8{ "42-42", "2-1", "0-", "1-2-3", "+0..13", "1-2_3" }) |bad|
        try expectError(error.BadFlagValue, parseArgs(&(base ++ [_][]const u8{ "--layer-range", bad }), null));
}

test "convert cli: fold loop refuses DSv4.1-only --expert-cache-gb on Qwen4 packs" {
    const t = std.testing;
    const plain = (try expectParse(&.{ "fold", "loop", "--pack", "p" })).fold_loop;
    try t.expectEqual(@as(?[]const u8, null), foldLoopQwen4Refusal(plain));
    const with_cache = (try expectParse(&.{ "fold", "loop", "--pack", "p", "--expert-cache-gb", "64" })).fold_loop;
    try t.expect(with_cache.expert_cache_given);
    const refusal = foldLoopQwen4Refusal(with_cache) orelse return error.TestExpectedRefusal;
    try t.expect(std.mem.indexOf(u8, refusal, "--expert-cache-gb") != null);
}

test "convert cli: bento Command tagged union isolates subcommand payloads" {
    const t = std.testing;
    comptime {
        std.debug.assert(@typeInfo(Command) == .@"union");
        std.debug.assert(@typeInfo(Command).@"union".field_names.len == 13);
        // Verify compile-time field isolation: unrelated verb flags do not exist on other payloads.
        std.debug.assert(!@hasField(PackOptions, "tune"));
        std.debug.assert(!@hasField(PackOptions, "stq"));
        std.debug.assert(!@hasField(DequantOptions, "include_buf"));
        std.debug.assert(!@hasField(VerifyOptions, "pair1_i8_aware"));
        std.debug.assert(!@hasField(VisionMistral5Options, "out"));
        std.debug.assert(!@hasField(BackfillMistral5TokensOptions, "workers"));
    }

    const help_cmd = try expectParse(&.{ "pack", "--help" });
    try t.expect(help_cmd.isHelp());
    try t.expectEqual(Subcommand.pack, help_cmd.help);

    const vis = try expectParse(&.{ "vision-mistral5", "--model", "m", "--workers", "8" });
    try t.expect(vis == .vision_mistral5);
    try t.expectEqualStrings("m", vis.vision_mistral5.model);
    try t.expectEqual(@as(usize, 8), vis.vision_mistral5.workers);

    const bf = try expectParse(&.{ "backfill-mistral5-tokens", "--model", "m", "--prompts", "p", "--capture", "c" });
    try t.expect(bf == .backfill_mistral5_tokens);
    try t.expectEqualStrings("p", bf.backfill_mistral5_tokens.prompts);

    const ver = try expectParse(&.{ "verify", "--in", "src.st", "--stq", "q.st" });
    try t.expect(ver == .verify);
    try t.expectEqual(stq_tensor.Mode.verify, ver.verify.stq.mode);
    try t.expectEqualStrings("q.st", ver.verify.stq.stq_path);

    // Cross-verb flags are refused at parse time and unrepresentable in the resulting variant.
    try expectError(error.UnknownFlag, parseArgs(&.{ "dequant", "--in", "a", "--out", "b", "--experts-k", "2" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "verify", "--in", "a", "--stq", "b", "--dtype", "f16" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "vision-mistral5", "--model", "m", "--capture", "c" }, null));
    try expectError(error.UnknownFlag, parseArgs(&.{ "pack", "--model", "m", "--out", "o", "--adapter", "a" }, null));
}

test "convert cli: encode.searchable rejects spec1 with narrow windows w8..w11 and invalid rates" {
    const t = std.testing;
    const spec1_tbl = codebook_tables.indexOf("spec1-w15");
    const narrow = [_]format.Window{ .w8, .w9, .w10, .w11 };
    for (narrow) |w| {
        const dec = format.Decode{ .codebook = .spec1, .window = w, .table = spec1_tbl };
        try t.expect(!encode.searchable(dec, .{ .n = 32 }));
        try t.expect(!encode.searchable(dec, .{ .n = 64 }));
    }
    const wide = [_]format.Window{ .w12, .w13, .w14, .w15, .w16 };
    for (wide) |w| {
        const dec = format.Decode{ .codebook = .spec1, .window = w, .table = spec1_tbl };
        try t.expect(encode.searchable(dec, .{ .n = 32 }));
        try t.expect(!encode.searchable(dec, .{ .n = 33 }));
    }
    try t.expect(!encode.searchable(.{ .codebook = .spec1, .window = .w18, .table = spec1_tbl }, .{ .n = 32 }));
    try t.expect(!encode.searchable(.{ .codebook = .spec1, .window = .w16_18, .table = spec1_tbl }, .{ .n = 32 }));
    try t.expect(encode.searchable(.{ .codebook = .pair1, .window = .w16, .table = null }, .{ .n = 40 }));
}

test "convert cli: pair1-v2 defaults for standalone tensors and mixed-rate rules" {
    const t = std.testing;
    const args = [_][]const u8{ "quant", "--in", "a", "--out", "b", "--codebook", "pair1" };
    const v2 = args ++ [_][]const u8{ "--codebook-table", "pair1-v2" };
    const q = (try expectParse(&(args ++ [_][]const u8{ "--k", "1", "--k-rule", "mid=1.125", "--k-rule", "high=5" }))).quant;
    try t.expectEqual(@as(u32, 16), q.stq.rate.n);
    try t.expectEqual(format.Window.w16_18, q.stq.dec.window);
    try t.expectEqualStrings("pair1-v2", codebook_tables.tables[q.stq.dec.table.?].name);
    _ = try expectParse(&(args ++ [_][]const u8{ "--codebook-table", "pair1-w16-v1", "--k", "2", "--k-rule", "high=5:pair1:pair1-v2" }));
    const w16 = (try expectParse(&(args ++ [_][]const u8{ "--pair1-window", "16", "--k", "3", "--k-rule", "low=1" }))).quant;
    try t.expectEqualStrings("pair1-w16-v1", codebook_tables.tables[w16.stq.dec.table.?].name);
    try expectError(error.Pair1RateUnsupported, parseArgs(&(args ++ [_][]const u8{ "--codebook-table", "pair1-w16-v1", "--k", "1" }), null));
    try expectError(error.Pair1RateUnsupported, parseArgs(&(v2 ++ [_][]const u8{ "--k", "5", "--pair1-window", "16" }), null));
    try expectError(error.Pair1RateUnsupported, parseArgs(&(v2 ++ [_][]const u8{ "--k", "2.625", "--pair1-window", "18" }), null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "quant", "--in", "a", "--out", "b", "--k", "1.125" }, null));
    try expectError(error.BadFlagValue, parseArgs(&.{ "pack", "--model", "a", "--out", "b", "--expert-codebook", "pair1", "--expert-codebook-table", "pair1-v2" }, null));
}

test "convert cli: pair1-w18-v3 is explicit in quant and pack" {
    const t = std.testing;
    const quant = [_][]const u8{ "quant", "--in", "a", "--out", "b", "--codebook", "pair1", "--codebook-table", "pair1-w18-v3" };
    const base = [_][]const u8{ "pack", "--model", "m", "--out", "o" };
    const pack_v3 = base ++ [_][]const u8{ "--expert-codebook-table", "pair1-w18-v3" };
    for ([_][]const u8{ "2", "2.375", "5" }) |k| {
        const q = (try expectParse(&(quant ++ [_][]const u8{ "--k", k }))).quant.stq;
        try t.expectEqual(format.Window.w18, q.dec.window);
        const p = try expectPack(&(pack_v3 ++ [_][]const u8{ "--experts-k", k }));
        try t.expectEqual(format.Window.w18, p.window);
        try t.expectEqualStrings("pair1-w18-v3", p.expert_codebook_table.?.name);
    }
    const trunk_only = try expectPack(&(pack_v3 ++ [_][]const u8{ "--trunk", "stq", "--trunk-from", "old" }));
    const refused = archRefusal(trunk_only, .qwen4_exp) orelse return error.TestUnexpectedResult;
    try t.expect(std.mem.indexOf(u8, refused, "--expert-codebook-table") != null);
    try expectError(error.Pair1RateUnsupported, parseArgs(&(base ++ [_][]const u8{ "--pair1-window", "18" }), null));
    try expectError(error.Pair1RateUnsupported, parseArgs(&(pack_v3 ++ [_][]const u8{ "--experts-k", "1.875" }), null));
    try expectError(error.Pair1RateUnsupported, parseArgs(&(pack_v3 ++ [_][]const u8{ "--experts-k", "5.125" }), null));
    for ([_][]const u8{ "16", "auto", "16+18" }) |win| {
        try expectError(error.Pair1WindowNot16, parseArgs(&(pack_v3 ++ [_][]const u8{ "--pair1-window", win }), null));
        try expectError(error.Pair1WindowNot16, parseArgs(&(quant ++ [_][]const u8{ "--pair1-window", win }), null));
    }
}
