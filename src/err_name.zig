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
    KvOffloadSymI8Unsupported,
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
    BadPackedGateUpShape,
    EngineWeightWrap,
    OwnedImportCopied,
    EnvelopeArch,
    MissingPack,
    InvalidExpertGeometry,
    WarmJoinedRowsTooMany,
    WarmOverBill,
    WarmRowsNotReady,
    SimulatedLoadFailure,
    // Checkpoint catalog, imatrix, and KLD fixture errors
    AmbiguousSafetensorsIndex,
    InvalidPackModelPath,
    BadTokenList,
    ChosenTokenOutOfRange,
    EmptyFixturePrompt,
    KldShapeMismatch,
    LogitsCreateFailed,
    LogitsRowWidthChanged,
    LogitsWriteFailed,
    TeacherLogitsMissing,
    TeacherLogitsSizeMismatch,
    TeacherLogitsStatFailed,
    StatFailed,
    // kv_offload.Pool.verify() structural invariant errors
    TableSlabMismatch,
    OwnerLinkMismatch,
    FreeSlabLinked,
    TailInTier,
    DirtyListMismatch,
    StaleSlabInvariant,
    SealedTierInvariant,
    SpecFlagMismatch,
    HashCountMismatch,
    StaleCountMismatch,
    SealedCountMismatch,
    LayerProtCountMismatch,
    OwnerBackLink,
    OwnerListKey,
    OwnerHiBound,
    OwnerCountMismatch,
    FreeListNotFree,
    FreeListTooLong,
    FreeCountMismatch,
    DirtyCountMismatch,
    ProbBackLink,
    ProbTierFlag,
    ProbTail,
    ProbCountMismatch,
    ProbCursorDangling,
    ProtBackLink,
    ProtTierFlag,
    ProtStale,
    ProtTail,
    ProtCountMismatch,
    SpecBackLink,
    SpecTierFlag,
    SpecStale,
    SpecTail,
    SpecCountMismatch,
    TokenListUnreadable,
    ImatrixBadGeometry,
    ImatrixBadShape,
    ImatrixLayerOutOfRange,
    ImatrixNoRows,
    ImatrixNothingCaptured,
    ImatrixStateCorrupt,
    ImatrixStateGeometry,
    ImatrixWriteFailed,
    TensorArrayDataNull,
    // Chat template & media errors
    ImageUndecodable,
    MediaLayoutUnsupported,
    MediaShort,
    MediaWrap,
    PlanDataSteers,
    InPlaceBufferOffPageGrid,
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
    DynamicVisionUnsupported,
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
    InvalidWiredMargin,
    InvalidSsdBudgetGb,
    InvalidMemoryBudgetGb,
    InvalidWeightBudgetGb,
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
    // Mistral-5 cross-unit forward/offload/calib errors (Wave C3b)
    NoSlots,
    SlotGenerationExhausted,
    TileDecodeFailed,
    UnsupportedQsaCompressRatio,
    YarnRopeNeedsOriginalMaxPos,
    TrellisTileOrderUnsupported,
    ExpertLayoutUnsupported,
    ExpertStreamingUnsupportedLayout,
    TpLost,
    TpInvalidHandle,
    TpStaleSnapshot,
    TpTeardownFailed,
    TpUnsupportedDtype,
    TpMissingCoordinator,
    TpMissingIbvDevices,
    TpNotInitialized,
    TpShape,
    SushiTpGeometry,
    SushiTpInvalidOp,
    SushiTpInvalidPayload,
    SushiTpRoundMismatch,
    SushiTpUnsupportedOp,
    SushiTpVerifyAlreadyFinished,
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
    LoopManifestInLoraFlag,
    LoraUnsupportedFormat,
    LoraInvalidRank,
    LoraInvalidScale,
    LoraScaleMismatch,
    LoraInvalidRound,
    LoraUnsupportedDtype,
    LoraChecksumMismatch,
    LoraUnsupportedTarget,
    LoraManifestMismatch,
    LoraDuplicateTensor,
    LoraBadShape,
    LoraEmptyAdapter,
    LoraUnpairedFactor,
    LoraHeaderMalformed,
    LoraNonFiniteWeight,
    LoraUnsupportedInBatchedDecode,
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
    Mistral5InvalidTpPayload,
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
    // DeepSeek-V4.1 & Qwen4 forward/state/offload/MTP/loop/LoRA cross-unit errors (Wave C1a)
    AblationProfileUnknown,
    AsyncLoadActive,
    BaseDsparkMissing,
    BaseTrunkMissing,
    BatchedGdnRequiresMoeLayers,
    BatchedGdnUnsupportedWithLoop,
    BatchedRowsNeedQwen4State,
    Captured,
    Dsv41AblationUnsupportedLoop,
    Dsv41AdaptiveBusy,
    Dsv41AdaptiveRequiresNax,
    Dsv41AdaptiveRequiresResidentStq,
    Dsv41CachePositionMismatch,
    Dsv41CalibShape,
    Dsv41CheckpointMismatch,
    Dsv41ExpandNotFolded,
    Dsv41FixedOverflow,
    Dsv41IdsBlockMissing,
    Dsv41IdsPastBlock,
    Dsv41InvalidTpPayload,
    Dsv41LogitsBlocksHeld,
    Dsv41NoCedSplit,
    Dsv41NoDspark,
    Dsv41NoLiveState,
    Dsv41NoModel,
    Dsv41NoPointSlots,
    Dsv41NoRequest,
    Dsv41NoVerify,
    Dsv41OffloadInvalidLayer,
    Dsv41OffloadNoSlot,
    Dsv41OffloadWorkerError,
    Dsv41PlanFillMismatch,
    Dsv41PointsFull,
    Dsv41ProjectionShape,
    Dsv41ResidencyMismatch,
    Dsv41RideTooWide,
    Dsv41RingBounds,
    Dsv41RowsNotWidthExact,
    Dsv41RowsPastJoinCap,
    Dsv41RowsRoadsDiffer,
    Dsv41RowsSameRequest,
    Dsv41RowsWidth,
    Dsv41SeatsInUse,
    Dsv41StitchDtype,
    Dsv41StqExpertsHaveNoFp4Banks,
    Dsv41StqExpertsStream,
    Dsv41StqLayerNotGrouped,
    Dsv41StqNeedsSharedExpert,
    Dsv41StqSpecMapNotFixed,
    Dsv41StreamRequiresGpu,
    Dsv41TailOverflow,
    Dsv41VerifyNotOpen,
    Dsv41VisionBiasMissing,
    Dsv41VisionRowsShort,
    Dsv41WeightLayout,
    EmptyMtpBatch,
    EngramTokenMap,
    EngramTokenMapMissing,
    FoldDeclined,
    FusedDeclined,
    GatherDeclined,
    GdnBlockedDeclined,
    GdnBlockedParityFailed,
    GdnReplayOutOfBounds,
    GdnReplayUnavailable,
    InjectedSignalFailure,
    InvalidDsv41Input,
    InvalidDtype,
    InvalidNgramOutput,
    InvalidNgramShardCount,
    InvalidNgramTensor,
    InvalidNgramTensorKey,
    InvalidSafetensorsHeader,
    InvalidSlot,
    LoopAdapterLayers,
    LoopAdapterScale,
    LoopAttachLate,
    LoopCheckpointMismatch,
    LoopCore,
    LoopCoreNotConsumer,
    LoopDepth,
    LoopEntryChecksum,
    LoopEntryKeys,
    LoopEntryMissing,
    LoopEntryNonFinite,
    LoopEntryShape,
    LoopFormat,
    LoopGeometry,
    LoopMalformed,
    LoopMissing,
    LoopPasses,
    LoopRound,
    LoopScale,
    LoopUnsupportedTp,
    LoraActivationMode,
    LoraAlpha,
    LoraExpertLayers,
    LoraKeys,
    LoraLayerOutOfRange,
    LoraLayers,
    LoraOffsets,
    LoraRoutedConfig,
    LoraTrainerState,
    LoraWoaGroups,
    Malformed,
    MetalKernelBadDtype,
    MetalKernelBadOutputCount,
    Missing,
    MissingNgramShard,
    MissingNgramTable,
    MissingNgramTensor,
    MissingSsmEntries,
    MtpBatchLengthMismatch,
    MtpHeadInvalidOrigin,
    MtpHeadNoQsaHistory,
    MtpHeadQsaHistoryGap,
    MtpHeadQsaRingGap,
    MtpHeadStepGap,
    MtpHeadStreamShape,
    MtpHeadTrimGap,
    MtpLayerNotAttention,
    MtpPositionGap,
    MultipleNgramLayers,
    NameTooLong,
    NgramRowOutOfRange,
    NgramShardGeometryMismatch,
    NgramTableMismatch,
    NgramTensorOutOfBounds,
    NoFreeSlot,
    OffloadJoinedBatchFull,
    PageNotOnDisk,
    PageOutOfRange,
    Poisoned,
    PreQuantApplyFailed,
    ProbeDataSteers,
    QsaBatchedPlanLen,
    QsaDecodeBadSelection,
    QsaDecodeGeometry,
    QsaPooledRequired,
    QsaProbeRefused,
    QsaScoreBankMissing,
    QsaScoreFusedDeclined,
    QsaSelectMismatch,
    QsaVerifyBadSelection,
    QsaVerifyGeometry,
    Qwen4FixedBlocksHeld,
    Qwen4OffloadWorkerError,
    Qwen4TailOverflow,
    RouteTooWide,
    SafetensorsHeaderTooLarge,
    SafetensorsPayloadMismatch,
    SafetensorsTensorOutOfBounds,
    SafetensorsUnexpectedEof,
    Shape,
    ShapeMismatch,
    SsmGroupLayerCount,
    SsmGroupTooWide,
    TooManyMisses,
    TooManyPhys,
    TrellisMtpRowsExceedDecode,
    UnexpectedSplitCount,
    UnsupportedGdnBlockT,
    WarmCacheTooShort,
    WarmPackedGatherDeclined,
    // Text, tokenizer, template, JSON schema/grammar, reasoning protocol, and tool-call errors (Wave B2b-2a)
    BufferUnderrun,
    ChatTemplateInvalid,
    DuplicateField,
    DuplicateSpecial,
    DuplicateToken,
    FileTooBig,
    GrammarRejected,
    IncrementalGateDiverged,
    Invalid,
    InvalidBase,
    InvalidCharacter,
    InvalidJson,
    InvalidNumber,
    InvalidPattern,
    InvalidProtocolPayload,
    InvalidProtocolTransition,
    InvalidRank,
    InvalidSchema,
    InvalidSpecial,
    InvalidTokenId,
    InvalidTokenizerConfig,
    InvalidTokenizerJson,
    KeyTooLarge,
    LengthMismatch,
    MissingByte,
    RegexTooDeep,
    StreamTooLong,
    SymbolOverflow,
    SyntaxError,
    TemplateNotCompiled,
    TemplateRaised,
    TemplateRuntime,
    TemplateSyntax,
    ThinkTokensMissing,
    TokenWithoutText,
    TooDeep,
    UnexpectedEndOfInput,
    UnexpectedToken,
    UnknownPack,
    UnsupportedConstruct,
    UnsupportedPhase,
    UnsupportedTekkenConfig,
    // Host split (host_http / host_cli_ops / mcp) cross-unit errors (Wave C2a)
    AmbiguousChannel,
    AmbiguousConfigFiles,
    BadCompletion,
    BadHttpResponse,
    BadModelsJson,
    BenchGpuThrottled,
    BenchHttpStatus,
    BenchInvalidSamples,
    BenchNoScheduler,
    BenchProseTooShort,
    BindFailed,
    Canceled,
    CdRefused,
    CommandQueueFull,
    ConfigChanged,
    ConnectionClosed,
    ConnectionRefused,
    ConnectionTimedOut,
    CpuCountersUnavailable,
    CwdNotDirectory,
    CwdOutsideWorkspace,
    DownloadBlocked,
    DownloadCorrupt,
    DownloadFailed,
    DuplicateWorkerId,
    DuplicateWorkerName,
    EmptyMessage,
    FetchFailed,
    GitNoCommits,
    GpuClockUnavailable,
    Help,
    HelpRequested,
    HfCacheReadOnly,
    InvalidAccessMode,
    InvalidAgentName,
    InvalidArgument,
    InvalidCategory,
    InvalidCompactThreshold,
    InvalidConfigDirectory,
    InvalidConnections,
    InvalidDeliveryMode,
    InvalidFiles,
    InvalidManifest,
    InvalidMaxTurns,
    InvalidModelInfo,
    InvalidName,
    InvalidNotifyFlag,
    InvalidPiSettings,
    InvalidQueryParam,
    InvalidRequest,
    InvalidRequestHeader,
    InvalidSampling,
    InvalidSamplingParam,
    InvalidTarget,
    InvalidTree,
    InvalidTtl,
    InvalidTurnBudget,
    InvalidType,
    InvalidUrl,
    InvalidWorkerId,
    InvalidWorkerName,
    InvalidWorkerState,
    LineTooLong,
    ListenFailed,
    LockNotAcquired,
    MessageTooLarge,
    MissingConnectionsValue,
    ModelPathChanged,
    NameExhausted,
    NameTaken,
    NoChannel,
    NoGroup,
    NoHome,
    NoSubscription,
    NoTimings,
    NotAGitRepository,
    NotBeamster,
    NotRegularFile,
    PipeFailed,
    PromptGenerationFailed,
    PromptStreamIncomplete,
    PullCancelled,
    PullFailed,
    RenameFailed,
    RepackArchitectureUnsupported,
    RepackBadArgs,
    RepackInterrupted,
    RepackIoFailed,
    RepackNoShardMatch,
    RepackNoSpace,
    RepackNotAPack,
    RepackNotDownloaded,
    RepackPackInUse,
    RepackPackLocked,
    RepackShardInvalid,
    RepackShardIsLink,
    RepackShardMissing,
    RepackStampBadId,
    RepackStampConflict,
    RepackStampMissing,
    RepackUnknownShard,
    RepackVerifyFailed,
    ReplHttpStatus,
    ReplNoModel,
    ReplServerNotReady,
    ReplThinkUnsupported,
    RequestFailed,
    RequestRefused,
    ReservedName,
    ResponseTooLarge,
    SessionFull,
    SetEnvFailed,
    SetenvFailed,
    ShuttingDown,
    SocketFailed,
    SocknameFailed,
    SpawnFailed,
    SseLineTooLong,
    SwapFailed,
    SymLinkLoop,
    ThinkingRefused,
    TooManyWorkers,
    TruncatedResponse,
    UnexpectedArgument,
    UnknownAgent,
    UnknownHostName,
    UnknownModel,
    UnknownUnit,
    Unreachable,
    UnsupportedHost,
    UnsupportedReasoningEffort,
    UnsupportedUrlScheme,
    UpdateFailed,
    Usage,
    WaitFailed,
    WorkerNotFound,
    WorkerNotPaused,
    WorkerNotRunning,
    WorkerStillActive,
    WorktreeCreateFailed,
    WorktreeExists,
    WorktreeRequiresFullAccess,
    // Trellis, Cooler, prefix/VFS/disk-restore, and offline KLD capture cross-unit errors
    ArangeLengthUndefined,
    ArangeOutOfRange,
    ArangeStepZero,
    ArangeTooLong,
    BadTrellisDtype,
    BadTrellisGroup,
    BadTrellisShape,
    BlockTooLarge,
    CalibCaptureOpenFailed,
    CalibCaptureRowsMissing,
    CalibCaptureWriteFailed,
    CaptureNeedsResidentExperts,
    DiskCacheCorruptChunk,
    DiskCacheCorruptRing,
    F16Unreadable,
    GemmScopeOpen,
    HeaderMalformed,
    InputOutput,
    InvalidExpertTensor,
    InvalidPath,
    InvalidTrellisClamp,
    KldEnvironmentFailed,
    KldNeedsTf32Off,
    KldTf32AlreadyRead,
    NonStqCodebook,
    NonStqConfigObject,
    NotAppended,
    NotFilled,
    NotHashed,
    SampleTokenBlocksHeld,
    SymlinkRejected,
    TokenOutOfRange,
    TrellisGemmLaunchFailed,
    TrellisKernelProofDry,
    TrellisSharedNeedsDecodeRows,
    TrellisTopkUnsupported,
    UnknownTicket,
    VfsBroken,
    VfsCorrupt,
    // KV cache I/O, disk prefix cache, VFS, and KV offload errors (`kv_cache_io.o`)
    BadDiskCacheDir,
    BadMagic,
    BadModelDir,
    BadPageBytes,
    BadPathName,
    BadVersion,
    ChainTooDeep,
    ChunkShareLinkFailed,
    CommitSeqNotMonotonic,
    DirInvalid,
    DiskCacheBadMetadata,
    DiskCacheBadShape,
    DiskCacheBadTensorName,
    DiskCacheConfigMismatch,
    DiskCacheEmptyEntry,
    DiskCacheRootBusy,
    DiskCacheSsmLayerMismatch,
    DiskCacheTokenMismatch,
    DiskCacheUnreadable,
    FileExists,
    HeldPointOverCap,
    InvalidCacheDirectory,
    InvalidSize,
    IoFailed,
    KvpBaseMissing,
    KvpEntryNotFound,
    KvpSizeMismatch,
    NoArrayData,
    NoStore,
    NotResident,
    PageMissing,
    PointAlreadyListed,
    PointNotLanded,
    PoolTooSmall,
    ProtectedEvictedByPrefetch,
    RestoreBusy,
    RestoreIncomplete,
    SafetensorsCorrupt,
    SlotBusy,
    SlotInactive,
    SpecSidecarInvalidated,
    TooManyKvpReaders,
    TooManyPins,
    UnpinNotCommitted,
    UnreachableKey,
    VolumeSpaceProbeFailed,
    WindowStillEncoding,
    WouldBlock,
    WriteTicketAborted,
    // Expert I/O, store, plan, streaming, and TP errors (`expert_io_tp.o`)
    AliasCacheBankFailed,
    DropExpertTooMany,
    DropRouterTooWide,
    ExpertBindingMissing,
    ExpertCacheTooSmall,
    ExpertDropListMismatch,
    ExpertDropListMissing,
    ExpertDropUnsupported,
    ExpertDropped,
    ExpertDryBorrowed,
    ExpertDryNoWorkspace,
    ExpertDryUnsupported,
    ExpertGroupOutOfRange,
    ExpertLayerAbsent,
    ExpertLayerAliased,
    ExpertLayerNotGrouped,
    ExpertLayerOutOfRange,
    ExpertPenaltyWidth,
    ExpertSpecMapAlloc,
    ExpertTensorOutOfBounds,
    ExpertUsageMalformed,
    ExpertUsageMissing,
    ExpertUsageShape,
    ExpertUsageVersion,
    ImportFailed,
    ImportShapeMismatch,
    InvalidCacheBias,
    InvalidCacheCapacity,
    InvalidCoalesceBound,
    InvalidExpertModelPath,
    InvalidExpertRead,
    InvalidExpertSlab,
    InvalidFillPool,
    InvalidFillSpan,
    InvalidFp8Scale,
    InvalidFp8Value,
    InvalidImportShape,
    InvalidPickTolerance,
    InvalidSafetensorsTensor,
    InvalidVisitSchedule,
    MissingExpertShard,
    MissingExpertSlab,
    MissingExpertTensor,
    MissingFillPool,
    MissingSafetensorsTensor,
    MixedExpertBankGeometry,
    Mxfp4BiasUnsupported,
    Mxfp4DensePrefixMismatch,
    PrefetchTooWide,
    ProfileRenameFailed,
    ProfileWriteFailed,
    ResidentExpertMissing,
    RouteWiderThanCache,
    SlabEmpty,
    SlabEpochMismatch,
    SlabFilling,
    SlabLeaseUnknown,
    SlabLeased,
    SlabNotFilling,
    SlabNotLeased,
    SlabNotReady,
    SlabPublished,
    SlabRefillTimeout,
    SlabRetired,
    StagedFillEnded,
    StagedFillIncomplete,
    TooManyExpertShards,
    TrellisTileOrderNeedsTileMajor,
    UnexpectedJob,
    UnsupportedExpertQuant,
    UnsupportedImportDtype,
    // trellis.o cross-unit errors
    ExpandNotServed,
    ResidentBytesOverflow,
    RowMajorNotServed,
    TileMismatch,
    TrellisRaggedPrefillExperts,
    TrellisSplitBankIsPrefillOnly,
    TrellisTileMajorNeedsFunnel,
    // bento_codecs.o, bento_tune.o, and bento_<arch>.o cross-unit errors
    AcceptFailed,
    BadRatePalette,
    BadSafetensorsIndex,
    BadTensorLength,
    BankShape,
    BaseDsparkShapeMismatch,
    BaseDsparkTensorMissing,
    BaseTrunkShapeMismatch,
    BaseTrunkTensorMissing,
    BatchTooLarge,
    BoundaryDtype,
    BoundaryFileShape,
    BoundaryFileShort,
    BoundaryRowsMismatch,
    CalibIdsInvalid,
    CaptureManifestInvalid,
    CaptureRouteOutOfRange,
    CaptureRowsAmbiguous,
    CaptureSumMissing,
    CaptureSumShape,
    CaptureTapNotArmed,
    CaptureWindowsInvalid,
    CloneFailed,
    CodePatchRefused,
    CodebookTableMismatch,
    CodebookUnsupported,
    ConnectFailed,
    CoolerBadShape,
    CoolerDataNull,
    CoolerOpFailed,
    CoolerUnsupportedDtype,
    CotangentUnderflow,
    DpTimeout,
    DsparkAdapterDtype,
    DsparkAdapterEmpty,
    DsparkAdapterFormat,
    DsparkAdapterMalformed,
    DsparkAdapterMissing,
    DsparkAdapterNonFinite,
    DsparkAdapterScale,
    DsparkAdapterShape,
    DsparkBlockSizeUnsupported,
    DsparkExtrasDtype,
    DsparkExtrasIncomplete,
    DsparkExtrasNonFinite,
    DsparkExtrasShape,
    DsparkMarkovDtype,
    DsparkMarkovIncomplete,
    DsparkMarkovNonFinite,
    DsparkMarkovShape,
    Dsv41ExpertsArePair1,
    DtypeMismatch,
    DuplicateListOverflow,
    DuplicatePatch,
    EigenSwaDisabled,
    EmbedDtype,
    EmbeddingMissing,
    EmptyTensor,
    EmptyTuneStep,
    EmptyTuneWindow,
    EncodeFailed,
    ExpertSawNoRows,
    FileTooShort,
    FixtureTensorMissing,
    FloorCap,
    FoldGramMalformed,
    FoldGramNonFinite,
    FoldGramShapeMismatch,
    FoldNonFinite,
    FoldRateUnsupported,
    FoldSignOrZeroCorrupt,
    FrameMismatch,
    GeometryUnsupported,
    GptqNotPositiveDefinite,
    GptqShape,
    GpuOptimizerUnavailable,
    GradientMismatch,
    GroupClosed,
    HeadOffGrid,
    HessianBadShape,
    HessianExpertOutOfRange,
    HessianNotPositiveDefinite,
    HessianShapeMismatch,
    HiddenScratchCorrupt,
    HiddenShapeMismatch,
    HiddenUnreadable,
    IncompleteHessian,
    InconsistentExpertGroups,
    IndexMissing,
    IndexShapeMismatch,
    IndexedTensorMissing,
    InputDirEmpty,
    InputNotFound,
    Interrupted,
    InvalidBatch,
    InvalidBudget,
    InvalidCapture,
    InvalidCodec,
    InvalidCoverage,
    InvalidCoverageShape,
    InvalidCoverageTau,
    InvalidDpArgs,
    InvalidExpert,
    InvalidFloorFrac,
    InvalidGroupMask,
    InvalidHandshake,
    InvalidHessian,
    InvalidKld,
    InvalidLayer,
    InvalidLayerRange,
    InvalidLayout,
    InvalidMetadata,
    InvalidMetrics,
    InvalidMode,
    InvalidPatch,
    InvalidProbeWindow,
    InvalidRate,
    InvalidRateTarget,
    InvalidResumeEpoch,
    InvalidRouter,
    InvalidSplit,
    InvalidState,
    InvalidToken,
    InvalidTuneCheckpoint,
    InvalidTuneOutput,
    InvalidTunePolicy,
    InvalidValidationLoss,
    InvalidValidationSplit,
    InvalidWindow,
    KldCompareFailed,
    LayerOutOfRange,
    MemoryLeakDetected,
    MisalignedBuffer,
    MisalignedTensor,
    MissingAdapter,
    MissingCodes,
    MissingExpertQuant,
    MissingIn,
    MissingM5Capture,
    MissingM5Prompts,
    MissingProbeInputs,
    MissingStq,
    MissingStqTensor,
    MissingTeacherHead,
    MissingTensor,
    MissingTrunkQuant,
    MissingTunePlan,
    MissingTuneSource,
    MissingTuneWork,
    NoAdaptedLayers,
    NoCommittedMoeLayers,
    NoEigenSwaCheckpoint,
    NoEmaUpdates,
    NoImprovedCheckpoint,
    NoScoredCheckpoint,
    NonFiniteAffineGrid,
    NonFiniteLoss,
    NonFiniteParameter,
    NonFiniteRouteWeight,
    NonfiniteTrainingLoss,
    OpsBadShape,
    OpsFileMissing,
    OpsFileShort,
    OpsMmapFailed,
    OutputExists,
    OverBudget,
    OverlappingPacks,
    PackOrderTrellis,
    PackShardMissing,
    Pair1DrafterRateUnsupported,
    Pair1RateUnsupported,
    Pair1WindowNot16,
    PauseCheckpointFailed,
    PinPassUnsupported,
    PrefixMismatch,
    PublishFailed,
    RateGroupsInvalid,
    RatePlanTooManyGroups,
    RatePlanUnstamped,
    RateUnsupported,
    ReceiveFailed,
    ResumeBoundaryMissing,
    ResumeMismatch,
    RouterShape,
    RouterWithoutExperts,
    SameInOutPath,
    SendFailed,
    ShardExists,
    ShortRead,
    SliceConfigInvalid,
    SliceNgramShapeMismatch,
    SliceShapeMismatch,
    SocketOption,
    SourceChanged,
    SourceExpertsMissing,
    SourceHasNoExperts,
    SourceOpenFailed,
    SourceReadFailed,
    StageTapOutOfOrder,
    StageWriteFailed,
    SwigluLimitNotWhole,
    SyncFailed,
    TargetGateUpNotRounded,
    TargetNeedsThreeBanks,
    TargetNotPositiveDefinite,
    TargetSolveFailed,
    TensorMismatch,
    TensorMissing,
    TooManyStages,
    TooManyTuneSteps,
    TrunkBankNotRounded,
    TrunkBaseAlreadyStq,
    TrunkBaseShardMissing,
    TrunkBaseUnsupported,
    TrunkCodebookNeedsStq,
    TrunkCodebookTableUnsupported,
    TrunkCodebookUnsupported,
    TrunkFromMissing,
    TrunkFromRateGrouped,
    TrunkGramEmpty,
    TrunkHeadMissing,
    TrunkKNeedsStq,
    TrunkLinearMissing,
    TrunkNotReady,
    TrunkNotStq,
    TrunkRouterInvalid,
    TrunkShapeUnsupported,
    TrunkShardMixed,
    TrunkSourceShape,
    TrunkTapRows,
    TuneHiddenDimMismatch,
    TunePaused,
    TuneStepNotApplied,
    TuneWorkMismatch,
    UnexpectedEndOfFile,
    Unfinished,
    UnknownDtype,
    UnsafeClone,
    UnsupportedCodebook,
    UnsupportedOperation,
    UnsupportedPackEntry,
    UnsupportedTuneArchitecture,
    ValueMismatch,
    WikitextChecksumMismatch,
    WikitextEntryMissing,
    WikitextFetchFailed,
    WikitextUnsupportedCompression,
    WindowExceedsMemoryBudget,
    WindowTooNarrow,
    WindowUnsupported,
    ZipBadFileOffset,
    // scheduler.o cross-unit errors
    AblationStrength,
    BadOffer,
    BatchGroupTooWide,
    Busy,
    CacheMiss,
    EmptyShortlist,
    EngineDrawNeedsRoot,
    GroupOrOtherAccess,
    InvalidDecodeShare,
    InvalidLogitsShape,
    InvalidQuantParams,
    KeyReused,
    LogitsUnreadable,
    MalformedVisionSequence,
    MetalKernelNeedsGpuStream,
    MinAboveMax,
    MissingImageGrid,
    MissingPendingLogits,
    MissingVideoGrid,
    MtpDepthRange,
    MtpGroupModelMismatch,
    MtpHiddenStale,
    MtpRerankBatchLengthMismatch,
    MtpRerankBatchTooWide,
    MtpRerankInputShape,
    MtpRollbackUnavailable,
    MtpVerifyBlockShape,
    NoValidProtocolToken,
    NotADepth,
    NotOwner,
    NotRegular,
    NullData,
    PrefilledSpanMismatch,
    ProfilesUnreadable,
    PromptTokenOutOfVocab,
    QpReset,
    RebindFailed,
    SamplerDrawGroupRefused,
    SamplerDrawUnsupported,
    TimedOut,
    TooLong,
    TooShort,
    UnresolvedPendingToken,
    Unsupported,
    UnsupportedDraftHeadShape,
    UnsupportedSamplerRank,
    UnsupportedTop32Shape,
    VersionMismatch,
    ZeroDirection,
    // model_load_billing.o cross-unit errors
    AboveMax,
    BelowMin,
    ChecksumMismatch,
    ConfigOverridesMustBeObject,
    DeleteFailed,
    DirNotEmpty,
    DownloadInProgress,
    DuplicateId,
    Empty,
    FlagConflict,
    FolderRegistered,
    GeometryMismatch,
    InvalidAlias,
    InvalidChar,
    InvalidCharacters,
    InvalidFolderPath,
    InvalidGenerationConfig,
    InvalidPackRevision,
    InvalidSafetensors,
    InvalidSetting,
    InvalidSettingsPath,
    LoopManifestMissing,
    MissingFile,
    MissingIndexedSafetensorsTensor,
    MissingPackRequiredTensor,
    MissingPackShard,
    NoIndex,
    NoTokenizer,
    NotAbsolute,
    OutsideModelsDir,
    PackLayerOutOfRange,
    PackSourceFileMissing,
    PackSourceRead,
    PackTensorDtypeMismatch,
    PathTooLong,
    PathTraversal,
    Reserved,
    SafetensorsShapeOverflow,
    StaticBillLoadDoesNotWarm,
    UnknownSetting,
    UnsupportedMimoV2Config,
    UnsupportedPackTensorDtype,
    UnsupportedQuantBits,
    UnsupportedReasoningMarker,
    YarnNativeWindowUnknown,
    YarnWindowTooLarge,
    // trunk_kld.o cross-unit errors
    Affine8SerialProjectionUnsupported,
    AmbiguousQkvTensorParallelism,
    BatchedMaskTooWide,
    DiskCacheBadDtype,
    DuplicateTensor,
    ExpertIdsUnreadable,
    ExpertLogitsUnreadable,
    ExpertSlabUnaligned,
    F32Unreadable,
    FolderStopped,
    Fp8ActivationDtype,
    Fp8OutputCount,
    Fp8ScaleGridMismatch,
    Fp8ScalesNotF32,
    Fp8ShapeMismatch,
    Fp8WeightNotU8,
    HiddenCaptureBadGeometry,
    HiddenCaptureBadShape,
    HiddenCaptureBadSpoolEnv,
    HiddenCaptureBoundaryCount,
    HiddenCaptureEmpty,
    HiddenCaptureMissingBoundary,
    HiddenCaptureNotBf16,
    HiddenCaptureNotPrivateFile,
    HiddenCaptureOpenFailed,
    HiddenCaptureShorterThanCommitted,
    HiddenCaptureSpoolUnsupported,
    HiddenCaptureSyncFailed,
    HiddenCaptureUnreadable,
    HiddenCaptureWindowExists,
    HiddenCaptureWriteFailed,
    InvalidAffine,
    InvalidKvSliceShape,
    InvalidQkvGeometry,
    KernelDeclined,
    LayerMajorLogWriteFailed,
    LayerMajorSyncFailed,
    LinearUnbound,
    MtpProjectionShape,
    Mxfp8MultiIneligible,
    NgramTableBits,
    NgramTableHeader,
    NgramTableRegion,
    NgramTableTruncated,
    NonFiniteOutput,
    NotANumber,
    NotExactBf16,
    OwnedSourceLayout,
    ProjectBlockMultiIneligible,
    QmvRowNotIdentical,
    RowStorePartsMismatch,
    RowStoreReserveBelowRows,
    RowStoreTruncatePastRows,
    SplitKDeclined,
    StreamedExpertShapeMismatch,
    TailGuardMismatch,
    TrunkStqLayout,
    UnsupportedActivation,
    UnsupportedHcGeometry,
    UnsupportedIndexGeometry,
    UnsupportedShape,
    UnsupportedSwigluDtype,
    // cooler.o, host, and server_api cross-unit errors
    ConnectionsOutliveShutdown,
    EffortRefused,
    EnvelopeChecksum,
    EnvelopeCorrupt,
    EnvelopeKey,
    EnvelopeMagic,
    EnvelopeTruncated,
    EnvelopeVersion,
    InputItemWrongShape,
    InputWrongShape,
    InvalidHost,
    InvalidListing,
    InvalidLogPath,
    InvalidPlan,
    ManifestChecksum,
    ManifestCorrupt,
    ManifestKey,
    ManifestMagic,
    ManifestMissing,
    ManifestTruncated,
    ManifestVersion,
    ModelDirNotAbsolute,
    OpenFailed,
    OpenLogFileFailed,
    OsBuildUnknown,
    PackNotInstalled,
    PlanDeviceUnknown,
    ServeEndedBeforeLoad,
    SlotOutOfRange,
    UnsafeNextLink,
    // Per-arch unit cross-unit errors
    CalibrationDiskFull,
    CaptureMismatch,
    Dsv41CaptureBudgetTooSmall,
    Dsv41CaptureLeanNeedsHeadRows,
    Dsv41CaptureNeedsLosslessStreaming,
    Dsv41CaptureOpenFailed,
    Dsv41CaptureOutOfOrder,
    Dsv41CaptureOutputExists,
    Dsv41CaptureRamDefaultTooSmall,
    Dsv41CaptureRowCountMismatch,
    Dsv41CaptureRowsMissing,
    Dsv41CaptureSourceChanged,
    Dsv41CaptureWriteFailed,
    Dsv41CheckpointPlaceholder,
    Dsv41ContextExceeded,
    Dsv41HasNoQwenGdnState,
    Dsv41HiddenCaptureUnsupported,
    Dsv41ImatrixCaptureUnsupported,
    Dsv41ImatrixWindowsUnsupported,
    Dsv41LayerMajorNeedsOneRow,
    Dsv41LayerMajorResumeMismatch,
    Dsv41LayerMajorStagingUnknown,
    Dsv41ModelMissing,
    Dsv41RowsStreamed,
    Dsv41SampleProbeMix,
    Dsv41SlabLayoutUnsupported,
    Dsv41SumsCorrupt,
    Dsv41ZeroNormLogits,
    EngineNotEnabled,
    GlmLayerMajorDiskTooSmall,
    GlmLayerMajorImatrixStateMissing,
    GlmLayerMajorLogCorrupt,
    GlmLayerMajorLogUnreadable,
    GlmLayerMajorWindowChanged,
    ImatrixMismatch,
    ImatrixMissing,
    InvalidCalibrationOptions,
    InvalidDsv41Logits,
    InvalidDsv41Prompt,
    InvalidFisherJson,
    InvalidPatchGrid,
    InvalidVisionWeights,
    LoopCdConfig,
    LoopChecksum,
    LoopDtype,
    LoopHeaderMalformed,
    LoopKeyMissing,
    LoopKeyUnexpected,
    LoopMixer,
    LoopNonFinite,
    LoopPayload,
    LoopSHatMode,
    LoopShape,
    LoopTensorCount,
    LoopWeightsMissing,
    MarkFailed,
    MissingFixtureTensor,
    MissingIndexedDsv41Weight,
    MissingTokenIds,
    Mistral5OffloadWorkerError,
    Mistral5TailOverflow,
    NgramReadFailed,
    NoArgmax,
    NonFiniteFisher,
    NonfiniteDsv41Logits,
    PlanReadbackSteers,
    QsaBatchedGatherLen,
    QsaTickDeclined,
    QsaVerifyDeclined,
    Qwen4GlueUnsupportedDtype,
    Qwen4LoopTpUnsupported,
    Qwen4PlanDataSteers,
    Qwen4PleNotInstalled,
    Qwen4SampleTokensHeld,
    Qwen4SlabLayoutUnsupported,
    ShortCapture,
    SumsMismatch,
    SumsMissing,
    SumsUnexpected,
    TestInterrupted,
    // Hy4.1 bento & hy4flash cross-unit errors
    BadKey,
    CaptureConflict,
    Hy4AbsorbRows,
    Hy4BatchedNeedsBf16BanksOnGpu,
    Hy4CachePositionMismatch,
    Hy4CaptureBudgetExceeded,
    Hy4CaptureBudgetTooSmall,
    Hy4CaptureDiskTooSmall,
    Hy4CaptureHeadRowsDtype,
    Hy4CaptureLatentNotBf16,
    Hy4CaptureLeanNeedsHeadRows,
    Hy4CaptureMlpInDtype,
    Hy4CaptureNeedsLosslessStreaming,
    Hy4CaptureOutOfOrder,
    Hy4CaptureOutputExists,
    Hy4CaptureRowCountMismatch,
    Hy4CaptureSourceChanged,
    Hy4CaptureUnknownTap,
    Hy4CaptureWidth,
    Hy4CheckpointMismatch,
    Hy4CheckpointPlaceholder,
    Hy4ChunkTooWide,
    Hy4ConfigMissing,
    Hy4ContextExceeded,
    Hy4CoreRefused,
    Hy4DflyConfig,
    Hy4DflyMissing,
    Hy4DflyNoContext,
    Hy4DflyNoHandover,
    Hy4DflyProbe,
    Hy4DflyShape,
    Hy4DflyTargetNotSparse,
    Hy4DropExpertUnsupported,
    Hy4DryStateNotDry,
    Hy4EngramEncodingMismatch,
    Hy4EngramMapsDiffer,
    Hy4ExpertLayout,
    Hy4ExpertPickToleranceUnsupported,
    Hy4ExpertsOffGrid,
    Hy4HasNoQwenGdnState,
    Hy4HcCensusInputs,
    Hy4HcPartsShape,
    Hy4HcWideStream,
    Hy4HcWideUnprobed,
    Hy4HiddenCaptureUnsupported,
    Hy4IdsBlockMissing,
    Hy4IdsPastBlock,
    Hy4ImageRowsShort,
    Hy4ImatrixCaptureUnsupported,
    Hy4ImatrixWindowsUnsupported,
    Hy4IndexScratch,
    Hy4JoinedKvUnplanned,
    Hy4JoinedWidth,
    Hy4KldEnvironmentFailed,
    Hy4KldNeedsTf32Off,
    Hy4KldTf32AlreadyRead,
    Hy4KvQuantUnsupported,
    Hy4KvWidthUnsupported,
    Hy4LayerMajorNeedsBf16Latent,
    Hy4LayerMajorNeedsOneRow,
    Hy4LogitsBlocksHeld,
    Hy4MarkHeld,
    Hy4ModelMissing,
    Hy4NoGenerator,
    Hy4NoRequest,
    Hy4OracleIds,
    Hy4PicksNotOneBlock,
    Hy4PicksNotRows,
    Hy4PinNeedsStreamedExperts,
    Hy4PlanDataSteers,
    Hy4PointMismatch,
    Hy4PointsFull,
    Hy4ReachBelowState,
    Hy4ReadoutPastBlock,
    Hy4RestoreOffEngine,
    Hy4RouteBounds,
    Hy4RowRows,
    Hy4RowsPositionsLen,
    Hy4RowsSameRequest,
    Hy4RowsWidth,
    Hy4SampleProbeMix,
    Hy4SeatsInUse,
    Hy4StateNotLent,
    Hy4SteelRope,
    Hy4StreamNotCooler,
    Hy4TensorMissing,
    Hy4TensorUnknown,
    Hy4TowerUnbilled,
    Hy4VerifyNotOpen,
    Hy4VerifyOpen,
    Hy4VisionGrid,
    Hy4VisionKey,
    Hy4VisionLayout,
    Hy4VisionPatches,
    Hy4VisionPositionTable,
    Hy4VisionShapeMismatch,
    Hy4VisionTensorFormat,
    InvalidHy4Input,
    InvalidHy4Logits,
    InvalidHy4Prompt,
    NonFiniteEngramWeight,
    NonfiniteHy4Logits,
    TensorNotFound,
    UnexpectedDtype,
    UnknownHy4Tensor,
    UnsupportedEndian,
    UnsupportedHy4Config,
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
/// compile units via `SharedThreadLocalOwned(.shared_cells, ...)`.
pub const last_tls = shared_cell.SharedThreadLocalOwned(.shared_cells, LastBuf, "err_name_last", .{});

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

const known_count: usize = @typeInfo(Known).error_set.error_names.?.len;
const unknown_known_index: u16 = std.math.maxInt(u16);

comptime {
    if (known_count >= unknown_known_index) {
        @compileError("err_name.Known exceeds u16 index capacity");
    }
}

fn comptimeOrderLess(a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn siftDown(comptime T: type, items: []T, start: usize, end: usize, comptime getKey: fn (T) []const u8) void {
    var root = start;
    while (root * 2 + 1 < end) {
        var child = root * 2 + 1;
        if (child + 1 < end and comptimeOrderLess(getKey(items[child]), getKey(items[child + 1]))) {
            child += 1;
        }
        if (comptimeOrderLess(getKey(items[root]), getKey(items[child]))) {
            const tmp = items[root];
            items[root] = items[child];
            items[child] = tmp;
            root = child;
        } else {
            return;
        }
    }
}

fn comptimeHeapSort(comptime T: type, items: []T, comptime getKey: fn (T) []const u8) void {
    const n = items.len;
    if (n <= 1) return;
    var start: usize = n / 2;
    while (start > 0) {
        start -= 1;
        siftDown(T, items, start, n, getKey);
    }
    var end: usize = n;
    while (end > 1) {
        end -= 1;
        const tmp = items[0];
        items[0] = items[end];
        items[end] = tmp;
        siftDown(T, items, 0, end, getKey);
    }
}

fn strIdentity(s: []const u8) []const u8 {
    return s;
}

/// Canonical lexicographically-sorted `Known` error-name list (comptime-only helper).
/// Zig's `@typeInfo(Known).error_set.error_names` order depends on each compile unit's global error
/// table, so sorting at comptime establishes a single deterministic index (`0..raw_known_names.len - 1`)
/// shared identically across every `.o` unit. Kept as a comptime function so consumer `.o` units
/// never materialize the ~575-entry string-slice table in `.rodata`.
fn sortedKnownNames() [known_count][]const u8 {
    comptime {
        @setEvalBranchQuota(2_000_000);
        const raw = @typeInfo(Known).error_set.error_names.?;
        var arr: [known_count][]const u8 = undefined;
        for (raw, 0..) |ename, i| {
            arr[i] = ename;
        }
        comptimeHeapSort([]const u8, &arr, strIdentity);
        return arr;
    }
}

/// Deterministic 64-bit FNV-1a hash of canonical `sortedKnownNames()` so any cross-unit skew
/// between `sushi_err_name_known_idx_*` producer and consumer fails at link time.
const known_table_hash: u64 = blk: {
    @setEvalBranchQuota(2_000_000);
    var h: u64 = 0xcbf29ce484222325;
    for (sortedKnownNames()) |ename| {
        for (ename) |b| {
            h ^= b;
            h *%= 0x100000001b3;
        }
        h ^= 0xff;
        h *%= 0x100000001b3;
    }
    break :blk h;
};

fn hex16(comptime val: u64) [16]u8 {
    const alphabet = "0123456789abcdef";
    var out: [16]u8 = undefined;
    for (0..16) |i| {
        const shift: u6 = @intCast((15 - i) * 4);
        out[i] = alphabet[@as(usize, @intCast((val >> shift) & 0xf))];
    }
    return out;
}

const known_lookup_symbol: [:0]const u8 = "sushi_err_name_known_idx_" ++ hex16(known_table_hash);

/// Per-unit mapping from canonical sorted `Known` index (`0..known_count - 1`) to this
/// compile unit's local `Known` error ID (`[known_count]u16` in `.rodata`, zero executable code).
const known_values: [known_count]Known = blk: {
    @setEvalBranchQuota(2_000_000);
    var vals: [known_count]Known = undefined;
    for (sortedKnownNames(), 0..) |ename, i| {
        vals[i] = @field(Known, ename);
    }
    break :blk vals;
};

/// Non-generic binary search over a comptime-sorted error-name slice table.
/// Shared by every `tryToErrorSet(E, ...)` / `toErrorSet(E, ...)` / `unit_call.decodeError`
/// instantiation so per-error-set callers emit only a tiny table load + call (~24 bytes `__text`)
/// instead of an unrolled `inline for` string-comparison chain.
fn findNameSorted(names: []const []const u8, target: []const u8) ?usize {
    var lo: usize = 0;
    var hi: usize = names.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        switch (std.mem.order(u8, target, names[mid])) {
            .lt => hi = mid,
            .gt => lo = mid + 1,
            .eq => return mid,
        }
    }
    return null;
}

/// Single-owner centralized `Known` error-name table & binary search (`shared_cell.isUnitOwner(.shared_cells)`).
/// Consumer `.o` units (`host.o`, `bento`, `libsushi_engine.dylib`, arch units, etc.) never instantiate
/// `OwnerKnownLookup` and never emit the ~575-entry string table into `__const`/`__cstring`; they call
/// `sushi_err_name_known_idx_<hash>` exported by `shared_cells.o` and index `known_values[idx]`.
const is_known_lookup_owner: bool = shared_cell.isUnitOwner(.shared_cells);

const OwnerKnownLookup = struct {
    const names: [known_count][]const u8 = sortedKnownNames();

    fn lookup(ptr: [*]const u8, len: usize) callconv(.c) u16 {
        const idx = findNameSorted(&names, ptr[0..len]) orelse return unknown_known_index;
        return @intCast(idx);
    }

    comptime {
        if (is_known_lookup_owner) {
            @export(&lookup, .{ .name = known_lookup_symbol, .visibility = .hidden });
        }
    }
};

/// Owner-unit comptime hook: ensures `OwnerKnownLookup`'s `@export` is analyzed inside
/// `shared_cells_unit.zig`, matching `Shared.keep`.
pub fn exportLookup() void {
    comptime {
        if (is_known_lookup_owner) {
            _ = OwnerKnownLookup;
        }
    }
}

/// Force-retains the centralized `Known` lookup symbol in the owner unit against dead-stripping.
pub inline fn keepLookup() void {
    if (comptime is_known_lookup_owner) {
        std.mem.doNotOptimizeAway(&OwnerKnownLookup.lookup);
    }
}

/// Returns the canonical index (`0..known_names.len - 1`) of `name` inside `Known`, or
/// `std.math.maxInt(u16)` when `name` is not a member of `Known`.
pub fn lookupKnownIndex(name: []const u8) u16 {
    if (comptime is_known_lookup_owner) {
        return OwnerKnownLookup.lookup(name.ptr, name.len);
    }
    const f = @extern(*const fn ([*]const u8, usize) callconv(.c) u16, .{ .name = known_lookup_symbol });
    return f(name.ptr, name.len);
}

fn SortedErrorTable(comptime E: type) type {
    const info = @typeInfo(E);
    const err_names = switch (info) {
        .error_set => |es| es.error_names orelse @compileError("SortedErrorTable requires a concrete error set, not anyerror"),
        else => @compileError("SortedErrorTable requires an error set type"),
    };
    const Pair = struct { name: []const u8, err: E };
    return struct {
        const built = blk: {
            @setEvalBranchQuota(200_000);
            var pairs: [err_names.len]Pair = undefined;
            for (err_names, 0..) |ename, i| {
                pairs[i] = .{ .name = ename, .err = @field(E, ename) };
            }
            comptimeHeapSort(Pair, &pairs, struct {
                fn key(p: Pair) []const u8 {
                    return p.name;
                }
            }.key);
            var out_names: [err_names.len][]const u8 = undefined;
            var out_errs: [err_names.len]E = undefined;
            for (pairs, 0..) |p, i| {
                out_names[i] = p.name;
                out_errs[i] = p.err;
            }
            break :blk .{ .names = out_names, .errs = out_errs };
        };
        const names: [err_names.len][]const u8 = built.names;
        const errs: [err_names.len]E = built.errs;
    };
}

/// Reverse-maps `name` into concrete error set `E`, returning `null` when `name` is not in `E`.
/// Does not mutate `last_tls`.
pub fn tryToErrorSet(comptime E: type, name: []const u8) ?E {
    if (comptime E == Known) {
        const idx = lookupKnownIndex(name);
        return if (idx < known_values.len) known_values[idx] else null;
    }
    const info = @typeInfo(E);
    const err_names = switch (info) {
        .error_set => |es| es.error_names orelse @compileError("tryToErrorSet requires a concrete error set, not anyerror"),
        else => @compileError("tryToErrorSet requires an error set type"),
    };
    if (comptime err_names.len == 0) return null;
    const tbl = SortedErrorTable(E);
    const idx = findNameSorted(&tbl.names, name) orelse return null;
    return tbl.errs[idx];
}

/// Reverse-maps `name` into the caller's error set `E` (plus `error.EngineFailed`).
/// If `name` does not match any error in `E`, stores `name` in `last_tls` and returns `error.EngineFailed`.
/// If `name` is literally `"EngineFailed"`, clears any stale `last_tls` so `format()` reports `"EngineFailed"`.
pub fn toErrorSet(comptime E: type, name: []const u8) (E || error{EngineFailed}) {
    if (tryToErrorSet(E, name)) |e| {
        if (e == error.EngineFailed) clearLast();
        return e;
    }
    setLast(name);
    return error.EngineFailed;
}

/// Reverse-maps `name` into `Known`. Unknown names record into `last()` and return `error.EngineFailed`.
/// Literal `"EngineFailed"` clears any stale `last_tls` so `format()` reports `"EngineFailed"`.
pub fn toError(name: []const u8) Known {
    const idx = lookupKnownIndex(name);
    if (idx < known_values.len) {
        const e = known_values[idx];
        if (e == error.EngineFailed) clearLast();
        return e;
    }
    setLast(name);
    return error.EngineFailed;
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

/// Cross-unit C-ABI error-safe void return value for `callconv(.c)` callbacks.
pub const CResult = extern struct {
    ok: bool = true,
    err_ptr: [*]const u8 = "",
    err_len: usize = 0,

    pub inline fn success() CResult {
        return .{ .ok = true };
    }

    pub inline fn fail(err: anyerror) CResult {
        const name = format(err);
        return .{ .ok = false, .err_ptr = name.ptr, .err_len = name.len };
    }

    pub inline fn from(res: anyerror!void) CResult {
        res catch |err| return fail(err);
        return success();
    }

    pub inline fn unwrap(self: CResult) Known!void {
        if (self.ok) return;
        return toError(self.err_ptr[0..self.err_len]);
    }
};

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
            if (tryToErrorSet(E, name)) |e| {
                if (comptime setHasEngineFailed(E)) {
                    if (e == @field(E, "EngineFailed")) clearLast();
                }
                return e;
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
        const known_raw = @typeInfo(Known).error_set.error_names.?;
        for (names) |ename| {
            var found = false;
            for (known_raw) |kname| {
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

/// Returns the first raw Zig error path reachable inside `T`, or `null` when `T` is clean.
pub fn firstRawErrorPath(comptime T: type) ?[]const u8 {
    return comptime blk: {
        @setEvalBranchQuota(10_000_000);
        var visited: VisitedTypes = .{};
        break :blk findRawErrorPath(T, @typeName(T), &visited);
    };
}

/// Comptime verifier that a cross-unit vtable or callback struct type (and its nested sub-tables,
/// function pointers, parameters, return types, pointers, optionals, arrays, vectors, `Result`
/// payloads, structs, and unions) contains ZERO raw `anyerror` or error-union values.
pub fn assertNoRawErrors(comptime T: type) void {
    comptime {
        if (firstRawErrorPath(T)) |msg| {
            @compileError(msg);
        }
    }
}

fn findRawErrorPath(comptime T: type, comptime path: []const u8, comptime visited: *VisitedTypes) ?[]const u8 {
    // `std.Io` carries a vtable whose methods return Zig error unions; it is rebound per-unit via `io_util.local`.
    if (T == std.Io or T == std.Io.VTable or T == std.mem.Allocator) return null;
    switch (@typeInfo(T)) {
        .error_set, .error_union => return "cross-unit vtable leaks raw Zig error at " ++ path ++ ": " ++ @typeName(T),
        .optional => |o| return findRawErrorPath(o.child, path ++ ".?", visited),
        .array => |a| return findRawErrorPath(a.child, path ++ "[]", visited),
        .vector => |v| return findRawErrorPath(v.child, path ++ "[vec]", visited),
        .pointer => |p| {
            if (@typeInfo(p.child) == .@"opaque") return null;
            return findRawErrorPath(p.child, path ++ ".*", visited);
        },
        .@"fn" => |f| {
            if (!visited.insert(T)) return null;
            if (f.return_type) |rt| {
                if (findRawErrorPath(rt, path ++ ".<ret>", visited)) |m| return m;
            }
            for (f.param_types, 0..) |pt_opt, idx| {
                if (pt_opt) |pt| {
                    if (findRawErrorPath(pt, std.fmt.comptimePrint("{s}.<arg{d}>", .{ path, idx }), visited)) |m| return m;
                }
            }
            return null;
        },
        .@"struct" => |s| {
            if (!visited.insert(T)) return null;
            for (s.field_names, s.field_types) |fname, ftype| {
                if (findRawErrorPath(ftype, path ++ "." ++ fname, visited)) |m| return m;
            }
            return null;
        },
        .@"union" => |u| {
            if (!visited.insert(T)) return null;
            for (u.field_names, u.field_types) |fname, ftype| {
                if (findRawErrorPath(ftype, path ++ "." ++ fname, visited)) |m| return m;
            }
            return null;
        },
        else => return null,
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
    try std.testing.expectEqual(error.TpStaleSnapshot, toError("TpStaleSnapshot"));
    try std.testing.expectEqual(error.SushiTpInvalidPayload, toError("SushiTpInvalidPayload"));
    try std.testing.expectEqual(error.SushiTpRoundMismatch, toError("SushiTpRoundMismatch"));
    try std.testing.expectEqual(error.SushiTpUnsupportedOp, toError("SushiTpUnsupportedOp"));
    try std.testing.expectEqual(error.SushiTpVerifyAlreadyFinished, toError("SushiTpVerifyAlreadyFinished"));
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

test "err_name: literal EngineFailed clears stale last_tls across toError, toErrorSet, and Result.unwrapExact" {
    const LocalWithEf = error{ AlphaFailure, EngineFailed };

    // toError("EngineFailed") must clear stale last_tls so format() does not report an old unmapped name.
    clearLast();
    try std.testing.expectEqual(error.EngineFailed, toError("StaleOldUnmappedFault"));
    try std.testing.expectEqualStrings("StaleOldUnmappedFault", last());
    try std.testing.expectEqual(error.EngineFailed, toError("EngineFailed"));
    try std.testing.expectEqualStrings("", last());
    try std.testing.expectEqualStrings("EngineFailed", format(error.EngineFailed));

    // toErrorSet(LocalWithEf, "EngineFailed") must also clear stale last_tls.
    try std.testing.expectEqual(error.EngineFailed, toError("StaleOldUnmappedFault2"));
    try std.testing.expectEqual(error.EngineFailed, toErrorSet(LocalWithEf, "EngineFailed"));
    try std.testing.expectEqualStrings("", last());
    try std.testing.expectEqualStrings("EngineFailed", format(error.EngineFailed));

    // Result.unwrapExact(LocalWithEf) with literal "EngineFailed" must also clear stale last_tls.
    try std.testing.expectEqual(error.EngineFailed, toError("StaleOldUnmappedFault3"));
    const r: Result(void) = .{ .ok = false, .err_ptr = "EngineFailed", .err_len = "EngineFailed".len };
    try expectError(error.EngineFailed, r.unwrapExact(LocalWithEf));
    try std.testing.expectEqualStrings("", last());
}

test "err_name: firstRawErrorPath catches raw errors inside Result payloads, vectors, nested structs, unions, optionals, and fn-ptr slices" {
    const BadPayload = struct { err: ?anyerror = null };
    const BadUnion = union(enum) { ok: u32, fail: error{Boom} };
    const BadFnSlice = struct { cbs: []const *const fn () anyerror!void };
    const BadResultErrUnion = struct { f: *const fn () Result(anyerror!u32) };
    const BadResultErrSet = struct { f: *const fn () Result(error{Boom}) };
    const BadResultNested = struct { f: *const fn () Result(BadPayload) };
    const BadResultFnPtr = struct { f: *const fn () Result(*const fn () anyerror!void) };
    const BadVector = struct { v: @Vector(2, *const fn () anyerror!void) };
    const CleanVTable = struct {
        io: std.Io,
        alloc: std.mem.Allocator,
        ok_fn: *const fn (u32) Result(?[]const u8),
        ok_union: union(enum) { a: u32, b: Result(u64) },
    };

    try std.testing.expect(comptime firstRawErrorPath(CleanVTable) == null);
    try std.testing.expect(comptime firstRawErrorPath(BadPayload) != null);
    try std.testing.expect(comptime firstRawErrorPath(BadUnion) != null);
    try std.testing.expect(comptime firstRawErrorPath(BadFnSlice) != null);
    try std.testing.expect(comptime firstRawErrorPath(BadResultErrUnion) != null);
    try std.testing.expect(comptime firstRawErrorPath(BadResultErrSet) != null);
    try std.testing.expect(comptime firstRawErrorPath(BadResultNested) != null);
    try std.testing.expect(comptime firstRawErrorPath(BadResultFnPtr) != null);
    try std.testing.expect(comptime firstRawErrorPath(BadVector) != null);
}

test "err_name: Known covers cross-unit errors across trellis, bento, scheduler, model_load_billing, trunk_kld, cooler, and archs" {
    const samples = [_]anyerror{
        // trellis.o
        error.ExpandNotServed,
        error.ResidentBytesOverflow,
        error.RowMajorNotServed,
        error.TileMismatch,
        error.TrellisRaggedPrefillExperts,
        error.TrellisSplitBankIsPrefillOnly,
        error.TrellisTileMajorNeedsFunnel,
        // bento_codecs.o / bento_tune.o / bento_<arch>.o
        error.CodebookTableMismatch,
        error.CodebookUnsupported,
        error.EmptyTensor,
        error.GeometryUnsupported,
        error.HessianNotPositiveDefinite,
        error.Pair1RateUnsupported,
        error.RateUnsupported,
        error.TargetNotPositiveDefinite,
        error.TunePaused,
        error.NonFiniteLoss,
        error.DsparkAdapterMissing,
        // scheduler.o
        error.AblationStrength,
        error.BatchGroupTooWide,
        error.EmptyShortlist,
        error.MalformedVisionSequence,
        error.MtpDepthRange,
        error.NoValidProtocolToken,
        error.PromptTokenOutOfVocab,
        error.RebindFailed,
        error.SamplerDrawUnsupported,
        error.TensorArrayDataNull,
        // model_load_billing.o
        error.AmbiguousSafetensorsIndex,
        error.ConfigOverridesMustBeObject,
        error.DownloadInProgress,
        error.DuplicateId,
        error.FolderRegistered,
        error.InvalidSetting,
        error.LoopManifestMissing,
        error.OutsideModelsDir,
        error.OverBudget,
        error.StaticBillLoadDoesNotWarm,
        error.UnknownSetting,
        error.UnsupportedQuantBits,
        error.YarnNativeWindowUnknown,
        // trunk_kld.o
        error.BatchedMaskTooWide,
        error.HiddenCaptureBadGeometry,
        error.ImatrixNothingCaptured,
        error.KldShapeMismatch,
        error.LinearUnbound,
        error.NgramTableTruncated,
        error.TrunkStqLayout,
        error.UnsupportedShape,
        // cooler.o / host / server_api
        error.EnvelopeChecksum,
        error.ManifestMissing,
        error.ModelDirNotAbsolute,
        error.PackNotInstalled,
        error.ServeEndedBeforeLoad,
        error.SlotOutOfRange,
        // per-arch units
        error.Dsv41SlabLayoutUnsupported,
        error.LoopWeightsMissing,
        error.Mistral5OffloadWorkerError,
        error.QsaTickDeclined,
        error.Qwen4SlabLayoutUnsupported,
    };
    for (samples) |e| {
        const mapped = toError(@errorName(e));
        try std.testing.expect(mapped != error.EngineFailed);
        try std.testing.expectEqual(e, mapped);
    }
}

test "err_name: Known covers StatFailed and all 35 kv_offload.Pool.verify invariant errors" {
    const samples = [_]anyerror{
        error.StatFailed,
        error.TableSlabMismatch,
        error.OwnerLinkMismatch,
        error.FreeSlabLinked,
        error.TailInTier,
        error.DirtyListMismatch,
        error.StaleSlabInvariant,
        error.SealedTierInvariant,
        error.SpecFlagMismatch,
        error.HashCountMismatch,
        error.StaleCountMismatch,
        error.SealedCountMismatch,
        error.LayerProtCountMismatch,
        error.OwnerBackLink,
        error.OwnerListKey,
        error.OwnerHiBound,
        error.OwnerCountMismatch,
        error.FreeListNotFree,
        error.FreeListTooLong,
        error.FreeCountMismatch,
        error.DirtyCountMismatch,
        error.ProbBackLink,
        error.ProbTierFlag,
        error.ProbTail,
        error.ProbCountMismatch,
        error.ProbCursorDangling,
        error.ProtBackLink,
        error.ProtTierFlag,
        error.ProtStale,
        error.ProtTail,
        error.ProtCountMismatch,
        error.SpecBackLink,
        error.SpecTierFlag,
        error.SpecStale,
        error.SpecTail,
        error.SpecCountMismatch,
    };
    for (samples) |e| {
        const mapped = toError(@errorName(e));
        try std.testing.expect(mapped != error.EngineFailed);
        try std.testing.expectEqual(e, mapped);
    }
}

test "err_name: Known covers bento converter cross-unit errors and arch production errors" {
    const samples = [_]anyerror{
        error.BadKey,
        error.CaptureConflict,
        error.Hy4ExpertLayout,
        error.Hy4ExpertsOffGrid,
        error.Hy4VisionLayout,
        error.NonFiniteEngramWeight,
        error.TensorNotFound,
        error.UnsupportedEndian,
        error.UnsupportedHy4Config,
        error.UnknownHy4Tensor,
        error.InvalidHy4Input,
        error.InvalidHy4Logits,
        error.InvalidHy4Prompt,
        error.NonfiniteHy4Logits,
        error.UnexpectedDtype,
        error.Hy4CheckpointMismatch,
        error.Hy4EngramEncodingMismatch,
        error.Hy4VisionShapeMismatch,
    };
    for (samples) |e| {
        const mapped = toError(@errorName(e));
        try std.testing.expect(mapped != error.EngineFailed);
        try std.testing.expectEqual(e, mapped);
    }
}
