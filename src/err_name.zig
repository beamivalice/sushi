//! Cross-unit error name marshaling for `-Dunits` builds.
//!
//! Zig 0.17 assigns `anyerror` integer IDs (`u16`) independently inside each `.o` compile unit.
//! Returning a raw `anyerror` across a C-ABI boundary between two `.o` units would silently
//! misinterpret the error ID on the caller side. Instead, cross-unit thunks write `@errorName(err)`
//! into an out-parameter (`err_name: *[]const u8`) and callers map the string back into their local
//! error set (`Known`, or any caller-specified error set via `toErrorSet`). Unknown error names
//! arrive as `error.EngineFailed` with the original name preserved in thread-local `last()`.

const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const expectError = @import("test_expect.zig").expectError;

/// Canonical errors distinguished across Sushi compile-unit boundaries (`cooler`, `exl3`,
/// arch units, `engine`, `host`). Any error outside this set maps to `error.EngineFailed`
/// with its exact `@errorName` preserved in `last()`.
pub const Known = error{
    // Standard / IO / allocation errors
    OutOfMemory,
    FileNotFound,
    AccessDenied,
    NotDir,
    IsDir,
    PathAlreadyExists,
    NoSpaceLeft,
    InvalidUtf8,
    EndOfStream,
    Unexpected,
    // Serving / scheduling / request lifecycle
    UnknownModelId,
    NoDefaultModel,
    PackDownloading,
    ResidentModelsCapReached,
    EntryRetired,
    ServerShutdown,
    MediaRefused,
    TransientCapExceeded,
    EmptyPrompt,
    PromptExceedsContext,
    PrefillDoesNotFit,
    GenerationFailed,
    GenerationOutOfMemory,
    GpuContextLost,
    GpuTimeout,
    InsufficientMemory,
    NotEnoughMemory,
    LoadFailed,
    NotLoaded,
    ModelNotReady,
    ModelBusy,
    QueueFull,
    Shutdown,
    Timeout,
    WriteFailed,
    ReadFailed,
    SlotFailed,
    EngineBusy,
    EngineUnsupported,
    NoScheduler,
    RefusalLogged,
    Cancelled,
    ServerNotReady,
    // Preserved load & EXL3/STQ pack validation refusals (`model_registry.PreservedLoadError`)
    GlmKvQuantUnsupported,
    SsdBudgetExceedsWiredLimit,
    WeightBudgetExceedsMemoryBudget,
    KvOffloadSlabTooSmall,
    KvOffloadDirInvalid,
    PackRevisionMixed,
    ExpertSlabImportCopied,
    TrellisGroupMissing,
    TrellisGroupNameInvalid,
    TrellisMixedGroupLayout,
    TrellisGroupGeometry,
    TrellisGroupDtype,
    TrellisRouterWidthMismatch,
    TrellisTopKExceedsExperts,
    TrellisRaggedStreamingUnsupported,
    TrellisRateGroupsUnsupported,
    TrellisRouterGroupsUnsupported,
    TrellisTopKExceedsReduceBank,
    TrellisGeometry,
    TrellisWindowUnsupported,
    TrellisShardStampMismatch,
    TrellisTileOrderMixed,
    TrellisTileOrderMismatch,
    TrellisTileOrderNeedsGroups,
    TrellisRateGroupsStreamingUnsupported,
    TrellisGateUpRateMismatch,
    TrellisCodebookTableUnknown,
    TrellisCodebookTableDigestMismatch,
    TrellisCodebookTableWindowMismatch,
    TrellisCodebookTableCodebookMismatch,
    TrellisCodebookTableRateMissing,
    TrellisCodebookTableLegacyConfig,
    TrellisCodebookTableUndecodable,
    ModelBillPastBudget,
    WarmChunkDoesNotFit,
    // Chat template & media errors
    ImageUndecodable,
    MediaLayoutUnsupported,
    NoPatchGridEncoder,
    UnexpectedQuantizeOutput,
    InvalidResampleCoefficients,
    InvalidImageDimensions,
    InvalidMessages,
    MessageWrongShape,
    ContentWrongType,
    Refused,
    BufferTooSmall,
    CorruptBitstream,
    DimensionsTooLarge,
    Truncated,
    UnsupportedFormat,
    ChatNeedsUserTurn,
    ChatRoleUnknown,
    ChatTaskUnsupported,
    ContinuationThoughtInContent,
    ContinuationDropsThought,
    ChatTemplateUnusable,
    // Cache transfer & internal mode / TP errors
    Unauthorized,
    MethodNotAllowed,
    BadRequest,
    NotFound,
    TransferDisabled,
    IdentityPending,
    Duplicate,
    CommitDeclined,
    IdentityMismatch,
    BadChecksum,
    InvalidEnvelope,
    NoHeadroom,
    TooLarge,
    Overflow,
    Draining,
    Follower,
    Unavailable,
    Listener,
    InvalidArgs,
    TeardownFailed,
    JacclCoordinatorTimeout,
    JacclCollectiveTimeout,
    JacclPeerFailed,
    JacclCancelled,
    JacclWcError,
    JacclRecvTooLarge,
    JacclSendTooLarge,
    JacclPollFailed,
    JacclQpErrorState,
    JacclPostSendFailed,
    JacclPostRecvFailed,
    JacclTcpClosed,
    JacclTcpError,
    JacclTcpTimeout,
    JacclWorldSizeMismatch,
    JacclInvalidRank,
    JacclNoValidTopology,
    JacclAllocPdFailed,
    JacclBufferTooSmall,
    JacclCreateCqFailed,
    JacclCreateQpFailed,
    JacclDeviceNotFound,
    JacclDeviceOpenFailed,
    JacclDevicesFileError,
    JacclDuplicateRank,
    JacclGatherAborted,
    JacclInvalidCoordinator,
    JacclInvalidDevicesJson,
    JacclInvalidMesh,
    JacclInvalidRing,
    JacclQpInitFailed,
    JacclQpRtrFailed,
    JacclQpRtsFailed,
    JacclQueryDestFailed,
    JacclRdmaUnavailable,
    JacclRecvQueueOverflow,
    JacclRegMrFailed,
    JacclTcpAcceptFailed,
    JacclTcpBindFailed,
    JacclTcpConnectFailed,
    JacclTcpListenFailed,
    JacclTooManyPds,
    JacclUnexpectedFixedSum,
    JacclUnexpectedSendWc,
    Dsv41VerifyOpen,
    Dsv41VerifyTooWide,
    // Engram / EngramStore errors
    EngramGeometry,
    EngramRead,
    EngramReadTimeout,
    EngramShard,
    EngramTableGeometry,
    EngramTableHeader,
    EngramTableMissing,
    EngramTableRows,
    EngramTableSize,
    EngramTableSplit,
    EngramRowCacheEmpty,
    MissingScales,
    FillOpenFailed,
    FillReadFailed,
    FillShortRead,
    FillSpanPastEof,
    FillBounceUnavailable,
    FillCancelled,
    FillTimeout,
    // Host / registry / settings / metallib / HTTP / WebSocket / server_api errors
    IdTaken,
    ModelDirNotFound,
    InvalidModelPath,
    UnsupportedArch,
    UnsupportedQuantMode,
    PermissionDenied,
    HomeNotSet,
    MalformedSettingsFile,
    MetallibNotFound,
    AddressFamilyUnsupported,
    AddressInUse,
    AddressUnavailable,
    BadChunk,
    BadFraming,
    BrokenPipe,
    ConnectionResetByPeer,
    FramingOverAllowance,
    MissingCallId,
    MissingToolName,
    MissingToolUseId,
    ModelDeleting,
    ModelNotLoaded,
    OpenedCallMoved,
    ProcessFdQuotaExceeded,
    ReadStalled,
    SendTimedOut,
    SocketPairFailed,
    SystemFdQuotaExceeded,
    SystemResources,
    TooManyInputItems,
    UnsupportedCoding,
    WsClosed,
    WsFraming,
    WsHandshake,
    WsProtocol,
    WsTooLarge,
    WsVersion,
    // Configuration / architecture / multimodal / Metal
    ExpertStreamingRequired,
    LaunchFlagUnsupported,
    MissingVisionWeights,
    NoVisionEncoder,
    VideoUnsupported,
    PromptLogprobsUnavailable,
    UnsupportedArchitecture,
    ArchitectureUnsupported,
    InvalidConfig,
    InvalidConfigField,
    InvalidModelConfig,
    InvalidVocabSize,
    InvalidWeights,
    MissingWeight,
    ModelFormatUnsupported,
    ModelMissing,
    UnsupportedModel,
    CoolerRequired,
    MetalError,
    PipelineError,
    TensorError,
    TensorFailure,
    HostArrayRefused,
    EmptyArray,
    ShapeRank,
    EngineBudget,
    // Speculation / batching / TP / prefix / SSM / offload / KLD / CLI
    SushiTpUnsupportedArch,
    SushiTpConfigMismatch,
    SushiTpRankMismatch,
    PackedPrefillUnsupported,
    MtpBatchTooWide,
    BatchTooWide,
    BiasRoutingUnsupported,
    DraftHeadUnsupported,
    DrafterHasNoBatchedRows,
    DrafterHasNoHeadCache,
    DrafterHasNoHeadStep,
    SpecDecodeUnsupported,
    SpecDisabled,
    NoGroupedVerify,
    NoBatchedKernel,
    NoMediaBuffer,
    NoVideoEncoder,
    NoPatchGridProcessor,
    NoMtpHead,
    MtpHeadMissing,
    SsmCheckpointLayerMismatch,
    SsmCheckpointReleased,
    SsmRankTooHigh,
    SsmRollbackOutOfBounds,
    SsmRollbackShapeMismatch,
    SsmSnapshotStaleFallback,
    DiskCacheNoCheckpoint,
    EntryRestoreFailed,
    TruncateFailed,
    RollbackFailed,
    KvUnplanned,
    PlanEscape,
    FixedBlocksHeld,
    RowsWidth,
    WideFull,
    WiredPinFailed,
    MissingExpertSourceDir,
    SsdBudgetBelowResident,
    SsdBudgetBelowVision,
    ExpertCacheDoesNotFit,
    ExpertDropRefused,
    ExpertStreamingMtpUnsupported,
    DropEmptiesRateGroup,
    ContextSizeAboveKvTokens,
    ContextSizeAboveWindow,
    KvOffloadDiskInsufficient,
    EnvelopeMissing,
    LedgerLoadRecordedNoPlans,
    PrefillChunkSettingRefused,
    LoopSweepUnsupported,
    KldLogitsShape,
    KldLogitsUnreadable,
    KldPathTooLong,
    NonFiniteKld,
    Qwen4KldNeedsTf32Off,
    Qwen4KldTf32AlreadyRead,
    Qwen4KldEnvironmentFailed,
    Dsv41KldNeedsTf32Off,
    Dsv41KldTf32AlreadyRead,
    Dsv41KldEnvironmentFailed,
    Dsv41KvQuantUnsupported,
    Dsv41StateNotLent,
    Dsv41TwoStatesResident,
    Dsv41TestDrainFault,
    ReleasedLayerHasNoUnion,
    CorruptHeader,
    ReadCorrupt,
    Unreadable,
    NoData,
    NoWeightFiles,
    TensorShape,
    HostRead,
    MissingSubcommand,
    UnknownSubcommand,
    UnknownFlag,
    UnknownArgument,
    MissingFlagValue,
    MissingValue,
    BadFlagValue,
    BadValue,
    ConflictingFlags,
    MissingRequired,
    MissingModel,
    AliasConflict,
    MissingPrompts,
    MissingOut,
    MissingFixture,
    TeacherMustBeLossless,
    LayerMajorFlagWithoutLayerMajor,
    LayerMajorNeedsNativeGlmTeacher,
    BadLoopValue,
    EmptySweep,
    BadSweepArm,
    DuplicateSweepLabel,
    SweepFileUnreadable,
    BaselineUnreadable,
    BadBaselineJson,
    PromptSourceUnreadable,
    BadPromptJsonl,
    CalibFileMissing,
    ConflictingBudgetFlags,
    ConflictingBudgetSettings,
    PromptModeConflict,
    PromptModelRequired,
    BenchServerDown,
    BenchNoModel,
    PromptHttpStatus,
    NoCwd,
    NoManifestRoot,
    NoManifestWritten,
    NoPromptsFound,
    UnknownToken,
    // Arch config / flags / chat / vision / TP / Cooler / EXL3 / encoder errors
    InvalidQwen4ConfigField,
    InvalidQwen4Geometry,
    InvalidQwen4Indexer,
    InvalidQwen4NgramHeads,
    InvalidQwen4NgramSize,
    InvalidQwen4NgramVocab,
    InvalidQwen4PleLayer,
    InvalidRopeScalingFactor,
    InvalidFusedConvShape,
    UnsupportedDsv41Config,
    UnsupportedStep5Config,
    Step5KvWidthUnsupported,
    UnsupportedQsaCompressRatio,
    YarnRopeNeedsOriginalMaxPos,
    TrellisTileOrderUnsupported,
    ExpertLayoutUnsupported,
    ExpertStreamingUnsupportedLayout,
    TpLost,
    TpInvalidHandle,
    TpTeardownFailed,
    TpUnsupportedDtype,
    TpMissingCoordinator,
    TpMissingIbvDevices,
    TpNotInitialized,
    TpShape,
    SushiTpGeometry,
    SushiTpInvalidOp,
    SushiTpBuildMismatch,
    SushiTpDevicesFileError,
    SushiTpHandshakeBadMagic,
    SushiTpInvalidBook,
    SushiTpInvalidDevices,
    SushiTpOffHadamardGrid,
    SushiTpPayloadTooLarge,
    SushiTpSequence,
    SushiTpTooFewGrains,
    SushiTpUnknownExpertTensor,
    SushiTpVersionMismatch,
    SushiTpWorldSizeMismatch,
    PrefillChunkDoesNotFit,
    ContextDoesNotFit,
    PoolOverBudget,
    PoolExhausted,
    ReadsFillingSlab,
    ThreadGroupTooLarge,
    MetalCompile,
    MetalCommand,
    MetalBuffer,
    MetalUnavailable,
    NaxUnavailable,
    TensorDtype,
    TensorUnsupported,
    UnsupportedDtype,
    BadSafetensorsHeader,
    TruncatedSafetensors,
    BadStqMetadata,
    BadStqRecipe,
    DiskCacheCorruptSsm,
    DiskCacheQsaHistoryGap,
    QsaHistoryGap,
    QsaHistoryUnbound,
    QsaHistorySliceFailed,
    CheckpointListCopyFailed,
    QsaRollbackBeyondRing,
    NotEvaluated,
    NotRowContiguous,
    TensorNull,
    EnvUnparsed,
    DryReadback,
    DryHostWrite,
    DryStore,
    PlanNeedsLease,
    PoolClosed,
    CacheFillDry,
    ZeroNorm,
    NonFinite,
    VisionTowerNotPorted,
    ArchitectureNotConvertible,
    OutputNotEmpty,
    SourceConfigInvalid,
    SourceTensorMissing,
    UnknownSourceFormat,
    UnknownSourceTensor,
    TrunkConfigInvalid,
    TrunkBitsUnsupported,
    TrunkQuantMissing,
    TrunkModeConflict,
    TrunkWidthConflict,
    TrunkNeedsCalibration,
    RatePlanFileMissing,
    RatePlanInvalid,
    RatePlanRateUnsupported,
    CalibLogCorrupt,
    CalibLogUnreadable,
    CalibResumeMismatch,
    CalibSourceConflict,
    CalibSourceHasNoShards,
    CalibStagingUnknown,
    CalibSumsCorrupt,
    CalibTooShort,
    CalibWindowChanged,
    CalibWindowsInvalid,
    CalibWindowsMissing,
    CaptureMissing,
    CaptureIncomplete,
    CaptureFileMissing,
    CaptureManifestMissing,
    CaptureRowsMismatch,
    CaptureSourceMismatch,
    FisherDirectoryRequired,
    FisherFileInvalid,
    FisherFileMissing,
    FisherShapeMismatch,
    FisherSourceConflict,
    FisherSourceRequired,
    TargetBoundaryMissing,
    TargetConflict,
    TargetNeedsCalibration,
    TargetNeedsCapture,
    TargetNoneWithBoundaries,
    ResumeNothingToResume,
    ResumePackComplete,
    ResumePolicyMismatch,
    ResumeRevisionMismatch,
    ResumeTileOrderMismatch,
    LoopRefused,
    LoopRequiresCooler,
    LoraConfigMissing,
    LoraConfigMalformed,
    LoraFormat,
    LoraShape,
    LoraDtype,
    LoraRank,
    LoraTargets,
    LoraPayloadMissing,
    LoraPayloadMalformed,
    LoraChecksum,
    LoraChecksumMissing,
    LoraNonFinite,
    LoraRoutedUnsupported,
    LoraEngineSemantics,
    // Mistral 5, FAST6-G1 / FAST8 dense kernels, and lossless pack errors
    BadEscape,
    BadShape,
    DuplicateVisionWeight,
    DuplicateWeight,
    ExpertOutOfRange,
    Fast6KDimMismatch,
    Fast6ShapeOverflow,
    Fast8KDimMismatch,
    GraphTooLarge,
    HeaderTooLarge,
    ImageSpliceMismatch,
    IncompleteLayer,
    InvalidDsa,
    InvalidDsaSharing,
    InvalidExpertOffset,
    InvalidFast6ScaleDtype,
    InvalidFast6ScaleShape,
    InvalidFast6Shape,
    InvalidFast6Weight,
    InvalidFast8GroupSize,
    InvalidFast8ScaleDtype,
    InvalidFast8ScaleShape,
    InvalidFast8Shape,
    InvalidFast8Weight,
    InvalidGdp,
    InvalidGeometry,
    InvalidHeader,
    InvalidHybridPattern,
    InvalidIdsDtype,
    InvalidImageBuffer,
    InvalidImageGrid,
    InvalidIndex,
    InvalidInput,
    InvalidMistral5Input,
    InvalidMistral5Pack,
    InvalidMoe,
    InvalidMtp,
    InvalidOptions,
    InvalidParams,
    InvalidQuantization,
    InvalidQuantizedActivation,
    InvalidRange,
    InvalidRowRange,
    InvalidSafetensorsIndex,
    InvalidScale,
    InvalidSelection,
    InvalidShape,
    InvalidShardName,
    InvalidSharedArgs,
    InvalidSublayer,
    InvalidVision,
    InvalidVisionConfig,
    InvalidVisionPatches,
    InvalidVisionWeight,
    InvalidWeight,
    InvalidWeightDtype,
    InvalidWeightShape,
    MetalKernelCompileFailed,
    MissingCopyArm,
    MissingExpertStream,
    MissingIndices,
    MissingMistral5Config,
    MissingScale,
    Mistral5CacheLayoutMismatch,
    Mistral5CachePositionMismatch,
    Mistral5CheckpointMismatch,
    Mistral5ColdLayer,
    Mistral5ConfigMissing,
    Mistral5ContextExceeded,
    Mistral5KvWidthUnsupported,
    Mistral5MissingHistory,
    Mistral5ModelMissing,
    Mistral5NoGenerator,
    Mistral5NoRequest,
    Mistral5OracleIds,
    Mistral5RequiresCooler,
    Mistral5UnsupportedGeometry,
    Mistral5UnsupportedMtp,
    Mistral5VerifyNotOpen,
    Mistral5VerifyOpen,
    NoGrid,
    NonFiniteSourceWeight,
    PinnedLayerMiss,
    ShapeOverflow,
    SublayerCountMismatch,
    TruncatedTensor,
    TruncatedVisionWeight,
    TruncatedWeight,
    UnindexedWeight,
    UnknownWeight,
    UnsupportedEffort,
    UnsupportedIdsDtype,
    WrongShard,
    SkipZigTest,
    // Catch-all for unmapped cross-unit errors (original name preserved in `last()`).
    EngineFailed,
};

/// Owned fixed-capacity buffer for the last unmapped cross-unit error name on this thread.
/// Copying by value avoids dangling pointers into freed structs (`AsyncCpuPreload`) or
/// overwritten latches (`tp.ErrorNameLatch`) while staying allocation-free.
pub const LastBuf = struct {
    buf: [128]u8 = @splat(0),
    len: usize = 0,
};

/// The name of the last unmapped cross-unit error received on this thread, shared across all
/// compile units via `SharedThreadLocal`.
pub const last_tls = shared_cell.SharedThreadLocal(LastBuf, "err_name_last", .{});

/// Stores an owned copy of `name` in the thread-local last-error buffer (truncated to 128 bytes).
/// Guards against overlapping or self-copies (e.g. `format(error.EngineFailed)` re-entering `setLast`).
pub fn setLast(name: []const u8) void {
    const slot = last_tls.get();
    const n = @min(name.len, slot.buf.len);
    if (n == 0) {
        slot.len = 0;
        return;
    }
    const dst_start = @intFromPtr(&slot.buf[0]);
    const dst_end = dst_start + n;
    const src_start = @intFromPtr(name.ptr);
    const src_end = src_start + n;
    if (src_start == dst_start) {
        slot.len = n;
        return;
    }
    if (src_start < dst_end and dst_start < src_end) {
        if (src_start > dst_start) {
            std.mem.copyForwards(u8, slot.buf[0..n], name[0..n]);
        } else {
            std.mem.copyBackwards(u8, slot.buf[0..n], name[0..n]);
        }
    } else {
        @memcpy(slot.buf[0..n], name[0..n]);
    }
    slot.len = n;
}

/// Returns the last unmapped error name recorded on this thread (empty slice if none).
pub inline fn last() []const u8 {
    const slot = last_tls.get();
    return slot.buf[0..slot.len];
}

/// Clears the thread-local last unmapped error name.
pub inline fn clearLast() void {
    last_tls.get().len = 0;
}

/// Formats `err` for diagnostics, recovering the original cross-unit error name when `err` is
/// `error.EngineFailed` and `last()` is populated.
pub inline fn format(err: anyerror) []const u8 {
    if (err == error.EngineFailed) {
        const s = last();
        if (s.len != 0) return s;
    }
    return @errorName(err);
}

/// Writes `format(err)` into `err_out` and returns `false`, for C-ABI thunks of the form
/// `fn(..., err_name: *[]const u8) callconv(.c) bool`.
pub inline fn write(err_out: *[]const u8, err: anyerror) bool {
    err_out.* = format(err);
    return false;
}

/// True iff error set `E` can represent `error.EngineFailed` (either `anyerror` or a concrete
/// error set containing `EngineFailed`).
pub fn setHasEngineFailed(comptime E: type) bool {
    @setEvalBranchQuota(50_000);
    const es = @typeInfo(E).error_set;
    const err_names = es.error_names orelse return true;
    for (err_names) |ename| {
        if (std.mem.eql(u8, ename, "EngineFailed")) return true;
    }
    return false;
}

/// Reverse-maps `name` into the caller's error set `E` (plus `error.EngineFailed`).
/// If `name` does not match any error in `E`, stores `name` in `last_tls` and returns `error.EngineFailed`.
pub fn toErrorSet(comptime E: type, name: []const u8) (E || error{EngineFailed}) {
    @setEvalBranchQuota(50_000);
    const info = @typeInfo(E);
    const err_names = switch (info) {
        .error_set => |es| es.error_names orelse @compileError("toErrorSet requires a concrete error set, not anyerror"),
        else => @compileError("toErrorSet requires an error set type"),
    };
    inline for (err_names) |ename| {
        if (std.mem.eql(u8, name, ename)) return @field(E, ename);
    }
    setLast(name);
    return error.EngineFailed;
}

/// Reverse-maps `name` into `Known`. Unknown names record into `last()` and return `error.EngineFailed`.
pub fn toError(name: []const u8) Known {
    return toErrorSet(Known, name);
}

/// Turns an optional error name (`null` = success) into `Known!void`.
pub fn check(name: ?[]const u8) Known!void {
    if (name) |n| return toError(n);
}

/// Turns an optional error name (`null` = success) into `(E || error{EngineFailed})!void`.
pub fn checkSet(comptime E: type, name: ?[]const u8) (E || error{EngineFailed})!void {
    if (name) |n| return toErrorSet(E, n);
}

/// Checks a C-ABI thunk's `(ok, err_name)` pair against caller error set `E`.
pub inline fn checkOut(comptime E: type, ok: bool, err_name_val: []const u8) (E || error{EngineFailed})!void {
    if (!ok) return toErrorSet(E, err_name_val);
}

/// Cross-unit error-safe return value for vtable function pointers (`ArchVTable`, `ChatVTable`,
/// `ssm_cache.ReplayVTable`, `ssm_cache.AuxHooks`). Marshals errors by `@errorName` slice instead
/// of raw `u16` `anyerror` IDs so callers in another `.o` unit recover the exact error via `unwrap()`.
pub fn Result(comptime T: type) type {
    return struct {
        pub const Payload = T;
        pub const is_err_name_result: bool = true;

        ok: bool,
        value: T = undefined,
        err_ptr: [*]const u8 = "",
        err_len: usize = 0,

        pub inline fn of(val: T) @This() {
            return .{ .ok = true, .value = val };
        }

        pub inline fn fail(err: anyerror) @This() {
            const name = format(err);
            return .{ .ok = false, .value = undefined, .err_ptr = name.ptr, .err_len = name.len };
        }

        pub inline fn from(res: anyerror!T) @This() {
            if (res) |val| return of(val) else |err| return fail(err);
        }

        pub inline fn unwrap(self: @This()) Known!T {
            if (self.ok) return self.value;
            return toError(self.err_ptr[0..self.err_len]);
        }

        pub inline fn unwrapSet(self: @This(), comptime E: type) (E || error{EngineFailed})!T {
            if (self.ok) return self.value;
            return toErrorSet(E, self.err_ptr[0..self.err_len]);
        }

        pub inline fn unwrapExact(self: @This(), comptime E: type) E!T {
            if (self.ok) return self.value;
            const name = self.err_ptr[0..self.err_len];
            @setEvalBranchQuota(50_000);
            const es = @typeInfo(E).error_set;
            const err_names = es.error_names orelse @compileError("unwrapExact requires a concrete error set");
            inline for (err_names) |ename| {
                if (std.mem.eql(u8, name, ename)) return @field(E, ename);
            }
            if (comptime setHasEngineFailed(E)) {
                setLast(name);
                return @field(E, "EngineFailed");
            }
            std.debug.panic("err_name.Result.unwrapExact: error '{s}' not in {s}", .{ name, @typeName(E) });
        }
    };
}

/// Comptime verifier that every error in concrete error set `E` is present in `Known`
/// so it can never silently degrade into `error.EngineFailed` across `.o` unit boundaries.
pub fn assertKnown(comptime E: type) void {
    comptime {
        @setEvalBranchQuota(500_000);
        const es = @typeInfo(E).error_set;
        const names = es.error_names orelse @compileError("assertKnown requires a concrete error set");
        const known_names = @typeInfo(Known).error_set.error_names.?;
        for (names) |ename| {
            var found = false;
            for (known_names) |kname| {
                if (std.mem.eql(u8, ename, kname)) {
                    found = true;
                    break;
                }
            }
            if (!found) @compileError("err_name.Known is missing cross-unit error '" ++ ename ++ "' from " ++ @typeName(E));
        }
    }
}

/// True iff `T` is an `err_name.Result(...)` instantiation.
pub fn isResultType(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .@"struct" => @hasDecl(T, "is_err_name_result") and T.is_err_name_result,
        else => false,
    };
}

const VisitedTypes = struct {
    const num_buckets = 256;
    const bucket_cap = 32;
    buckets: [num_buckets][bucket_cap]type = undefined,
    lens: [num_buckets]usize = @splat(0),

    fn bucketOf(comptime T: type) usize {
        var h: u32 = 2166136261;
        for (@typeName(T)) |b| {
            h ^= b;
            h *%= 16777619;
        }
        return h & (num_buckets - 1);
    }

    fn insert(self: *@This(), comptime T: type) bool {
        const bi = comptime bucketOf(T);
        const len = self.lens[bi];
        for (self.buckets[bi][0..len]) |seen| {
            if (seen == T) return false;
        }
        if (len >= bucket_cap) {
            @compileError("err_name.assertNoRawErrors visited-type bucket overflow");
        }
        self.buckets[bi][len] = T;
        self.lens[bi] = len + 1;
        return true;
    }
};

/// Comptime verifier that a cross-unit vtable or callback struct type (and its nested sub-tables,
/// function pointers, parameters, return types, pointers, optionals, arrays, structs, and unions)
/// contains ZERO raw `anyerror` or error-union values.
pub fn assertNoRawErrors(comptime T: type) void {
    comptime {
        @setEvalBranchQuota(10_000_000);
        var visited: VisitedTypes = .{};
        checkNoRawErrors(T, @typeName(T), &visited);
    }
}

fn checkNoRawErrors(comptime T: type, comptime path: []const u8, comptime visited: *VisitedTypes) void {
    // `std.Io` carries a vtable whose methods return Zig error unions; it is rebound per-unit via `io_util.local`.
    if (T == std.Io or T == std.Io.VTable or T == std.mem.Allocator) return;
    switch (@typeInfo(T)) {
        .error_set, .error_union => @compileError("cross-unit vtable leaks raw Zig error at " ++ path ++ ": " ++ @typeName(T)),
        .optional => |o| checkNoRawErrors(o.child, path ++ ".?", visited),
        .array => |a| checkNoRawErrors(a.child, path ++ "[]", visited),
        .pointer => |p| {
            if (@typeInfo(p.child) == .@"opaque") return;
            checkNoRawErrors(p.child, path ++ ".*", visited);
        },
        .@"fn" => |f| {
            if (!visited.insert(T)) return;
            if (f.return_type) |rt| {
                checkNoRawErrors(rt, path ++ ".<ret>", visited);
            }
            for (f.param_types, 0..) |pt_opt, idx| {
                if (pt_opt) |pt| {
                    checkNoRawErrors(pt, std.fmt.comptimePrint("{s}.<arg{d}>", .{ path, idx }), visited);
                }
            }
        },
        .@"struct" => |s| {
            if (isResultType(T)) return;
            if (!visited.insert(T)) return;
            for (s.field_names, s.field_types) |fname, ftype| {
                checkNoRawErrors(ftype, path ++ "." ++ fname, visited);
            }
        },
        .@"union" => |u| {
            if (!visited.insert(T)) return;
            for (u.field_names, u.field_types) |fname, ftype| {
                checkNoRawErrors(ftype, path ++ "." ++ fname, visited);
            }
        },
        else => {},
    }
}

test "err_name: known names round-trip; unknown names preserve name in thread-local last()" {
    clearLast();
    try std.testing.expectEqual(error.PrefillDoesNotFit, toError("PrefillDoesNotFit"));
    try std.testing.expectEqual(error.GpuTimeout, toError("GpuTimeout"));
    try std.testing.expectEqual(error.MissingVisionWeights, toError("MissingVisionWeights"));
    try std.testing.expectEqual(error.FileNotFound, toError("FileNotFound"));
    try check(null);
    try expectError(error.OutOfMemory, check("OutOfMemory"));

    const unknown = toError("CustomArchParityDrift");
    try std.testing.expectEqual(error.EngineFailed, unknown);
    try std.testing.expectEqualStrings("CustomArchParityDrift", last());
    try std.testing.expectEqualStrings("CustomArchParityDrift", format(unknown));
    try std.testing.expectEqualStrings("OutOfMemory", format(error.OutOfMemory));
    clearLast();
    try std.testing.expectEqualStrings("EngineFailed", format(error.EngineFailed));
}

test "err_name: toErrorSet and write/checkOut marshal caller-specific error sets across C-ABI out-param" {
    const LocalErr = error{ AlphaFailure, BetaTimeout };
    var out_name: []const u8 = "";

    const ok_fail = write(&out_name, error.AlphaFailure);
    try std.testing.expect(!ok_fail);
    try std.testing.expectEqualStrings("AlphaFailure", out_name);
    try expectError(error.AlphaFailure, checkOut(LocalErr, ok_fail, out_name));

    const ok_unmapped = write(&out_name, error.SomeOtherUnitError);
    try expectError(error.EngineFailed, checkOut(LocalErr, ok_unmapped, out_name));
    try std.testing.expectEqualStrings("SomeOtherUnitError", last());

    try checkOut(LocalErr, true, "");
    try checkSet(LocalErr, null);
    try expectError(error.BetaTimeout, checkSet(LocalErr, "BetaTimeout"));
}

test "err_name: Known includes TensorFailure, HostArrayRefused, and TP/JACCL/RPC errors" {
    clearLast();
    try std.testing.expectEqual(error.TensorFailure, toError("TensorFailure"));
    try std.testing.expectEqual(error.HostArrayRefused, toError("HostArrayRefused"));
    try std.testing.expectEqual(error.JacclGatherAborted, toError("JacclGatherAborted"));
    try std.testing.expectEqual(error.JacclTcpBindFailed, toError("JacclTcpBindFailed"));
    try std.testing.expectEqual(error.JacclTcpListenFailed, toError("JacclTcpListenFailed"));
    try std.testing.expectEqual(error.JacclUnexpectedFixedSum, toError("JacclUnexpectedFixedSum"));
    try std.testing.expectEqual(error.JacclBufferTooSmall, toError("JacclBufferTooSmall"));
    try std.testing.expectEqual(error.TpShape, toError("TpShape"));
    try std.testing.expectEqual(error.TpNotInitialized, toError("TpNotInitialized"));
    try std.testing.expectEqual(error.SushiTpVersionMismatch, toError("SushiTpVersionMismatch"));
    try std.testing.expectEqual(error.SushiTpBuildMismatch, toError("SushiTpBuildMismatch"));
    try std.testing.expectEqual(error.SushiTpHandshakeBadMagic, toError("SushiTpHandshakeBadMagic"));
    try std.testing.expectEqual(error.SushiTpPayloadTooLarge, toError("SushiTpPayloadTooLarge"));
    try std.testing.expectEqual(error.SushiTpSequence, toError("SushiTpSequence"));
    try std.testing.expectEqual(error.SushiTpInvalidBook, toError("SushiTpInvalidBook"));
    try std.testing.expectEqual(error.SushiTpTooFewGrains, toError("SushiTpTooFewGrains"));
    try std.testing.expectEqual(error.SushiTpUnknownExpertTensor, toError("SushiTpUnknownExpertTensor"));
    try std.testing.expectEqual(error.SushiTpOffHadamardGrid, toError("SushiTpOffHadamardGrid"));
    try std.testing.expectEqual(error.SushiTpInvalidDevices, toError("SushiTpInvalidDevices"));
    try std.testing.expectEqual(error.SushiTpDevicesFileError, toError("SushiTpDevicesFileError"));
    try std.testing.expectEqual(error.Dsv41VerifyOpen, toError("Dsv41VerifyOpen"));
    try std.testing.expectEqual(error.Dsv41VerifyTooWide, toError("Dsv41VerifyTooWide"));
}

test "err_name: write preserves last_tls across re-export and checkOut" {
    const LocalErr = error{ AlphaFailure, BetaTimeout };
    clearLast();

    const upstream = toError("CoolerDriverFault");
    try std.testing.expectEqual(error.EngineFailed, upstream);
    try std.testing.expectEqualStrings("CoolerDriverFault", format(upstream));

    var out_name: []const u8 = "";
    const ok = write(&out_name, upstream);
    try std.testing.expect(!ok);
    try std.testing.expectEqualStrings("CoolerDriverFault", out_name);

    try expectError(error.EngineFailed, checkOut(LocalErr, ok, out_name));
    try std.testing.expectEqualStrings("CoolerDriverFault", last());

    const LocalWithFallback = error{ AlphaFailure, EngineFailed };
    const r = Result(void).fail(upstream);
    try expectError(error.EngineFailed, r.unwrapExact(LocalWithFallback));
    try std.testing.expectEqualStrings("CoolerDriverFault", last());
}

test "err_name: Known includes InvalidConfigField, MissingWeight, and KLD TF32 refusal errors" {
    clearLast();
    try std.testing.expectEqual(error.InvalidConfigField, toError("InvalidConfigField"));
    try std.testing.expectEqual(error.MissingWeight, toError("MissingWeight"));
    try std.testing.expectEqual(error.Qwen4KldNeedsTf32Off, toError("Qwen4KldNeedsTf32Off"));
    try std.testing.expectEqual(error.Qwen4KldTf32AlreadyRead, toError("Qwen4KldTf32AlreadyRead"));
    try std.testing.expectEqual(error.Qwen4KldEnvironmentFailed, toError("Qwen4KldEnvironmentFailed"));
    try std.testing.expectEqual(error.Dsv41KldNeedsTf32Off, toError("Dsv41KldNeedsTf32Off"));
    try std.testing.expectEqualStrings("", last());
}

test "err_name: last_tls owns its bytes across heap free, source overwrite, overlapping self-copy, and truncation" {
    clearLast();

    // 1. Heap buffer freed after `setLast` (mirrors `AsyncCpuPreload.awaitAndMerge` + `defer deinit()`).
    {
        const tmp = try std.testing.allocator.dupe(u8, "CustomUnmappedArchChatError");
        defer std.testing.allocator.free(tmp);
        setLast(tmp);
    }
    try std.testing.expectEqualStrings("CustomUnmappedArchChatError", format(error.EngineFailed));

    // 2. Source buffer overwritten after `toError` (mirrors `tp.ErrorNameLatch` reset + re-latch).
    var scratch: [64]u8 = @splat(0);
    const first_msg = "VeryLongUnmappedTransportFault";
    @memcpy(scratch[0..first_msg.len], first_msg);
    const first_err = toError(scratch[0..first_msg.len]);
    try std.testing.expectEqual(error.EngineFailed, first_err);
    @memcpy(scratch[0..8], "ShortErr");
    try std.testing.expectEqualStrings(first_msg, format(first_err));

    // 3. Self-copy and overlapping tail copy inside `last_tls` are safe.
    setLast(last());
    try std.testing.expectEqualStrings(first_msg, last());
    setLast(last()[4..]);
    try std.testing.expectEqualStrings("LongUnmappedTransportFault", last());
    try std.testing.expectEqual(error.EngineFailed, toError(format(error.EngineFailed)));
    try std.testing.expectEqualStrings("LongUnmappedTransportFault", last());

    // 4. Truncation at 128 bytes and empty-string clear.
    const huge: [200]u8 = @splat('Z');
    setLast(&huge);
    try std.testing.expectEqual(@as(usize, 128), last().len);
    setLast("");
    try std.testing.expectEqualStrings("", last());
}
