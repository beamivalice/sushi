//! Cooler compilation unit (`cooler.o`) under `-Dunits=true`.
//!
//! Owns `src/tensor/`, `src/metal.zig`, `src/timeline_trace.zig`, and the Cooler tensor/stream
//! implementation behind `src/tensor.zig`, keeping ~160+ stateful GPU/pool/kernel globals unit-private
//! and exporting the C-ABI `sushi_cooler_*` surface for all other units (`host.o`, `trellis.o`, `bento`,
//! `libsushi_engine.dylib`).
pub const sushi_unit = .cooler;
pub const unit_split = @import("unit_split.zig");

const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const unit_call = @import("unit_call.zig");
const cooler_call = @import("cooler_call.zig");

const tensor = @import("tensor.zig");
const pipeline_manifest = @import("pipeline_manifest.zig");
const plan_api = @import("tensor/plan/plan_api.zig");
const timeline = @import("timeline_trace.zig");
const metal = @import("metal.zig");
const stock = @import("tensor/stock.zig");
const matmul = @import("tensor/matmul.zig");
const pipeline_registry = @import("tensor/pipeline_registry.zig");
const core = @import("tensor/core.zig");
const route = @import("tensor/route.zig");
const ops = @import("tensor/ops.zig");
const pipeline_cache = @import("tensor/pipeline_cache.zig");
const api = @import("tensor/api.zig");

pub const fns = struct {
    pub const api_arange = api.arange;
    pub const api_argmaxAxis = api.argmaxAxis;
    pub const api_argpartitionAxis = api.argpartitionAxis;
    pub const api_argsortAxis = api.argsortAxis;
    pub const api_astype = api.astype;
    pub const api_binaryRuntime = api.binaryRuntime;
    pub const api_concat = api.concat;
    pub const api_contiguous = api.contiguous;
    pub const api_copy = api.copy;
    pub const api_copyInto = api.copyInto;
    pub const api_copyOwned = api.copyOwned;
    pub const api_createKernel = api.createKernel;
    pub const api_destroyKernel = api.destroyKernel;
    pub const api_fastRope = api.fastRope;
    pub const api_gatherMm = api.gatherMm;
    pub const api_launch = api.launch;
    pub const api_launchCounted = api.launchCounted;
    pub const api_launchInPlace = api.launchInPlace;
    pub const api_launchInto = api.launchInto;
    pub const api_maxAxis = api.maxAxis;
    pub const api_putAlongAxis = api.putAlongAxis;
    pub const api_quantizedMatmul = api.quantizedMatmul;
    pub const api_reshape = api.reshape;
    pub const api_slice = api.slice;
    pub const api_sumAxis = api.sumAxis;
    pub const api_takeAlongAxis = api.takeAlongAxis;
    pub const api_unaryRuntime = api.unaryRuntime;
    pub const api_where = api.where;
    pub const api_zeros = api.zeros;
    pub const api_zerosOnGpu = api.zerosOnGpu;
    pub const core_Into_end = core.Into.end;
    pub const core_Into_taken = core.Into.taken;
    pub const core_OffloadRegistration_register = core.OffloadRegistration.register;
    pub const core_OffloadRegistration_unregister = core.OffloadRegistration.unregister;
    pub const core_Wide_end = core.Wide.end;
    pub const core_abortNarrow = core.abortNarrow;
    pub const core_abortWide = core.abortWide;
    pub const core_adopt = core.adopt;
    pub const core_aliasedMappedTotal = core.aliasedMappedTotal;
    pub const core_allocExternalSlab = core.allocExternalSlab;
    pub const core_allowLate = core.allowLate;
    pub const core_arenaActive = core.arenaActive;
    pub const core_arenaBindTail = core.arenaBindTail;
    pub const core_arenaFor = core.arenaFor;
    pub const core_arenaLayout = core.arenaLayout;
    pub const core_arenaLeaseHeld = core.arenaLeaseHeld;
    pub const core_arenaRelease = core.arenaRelease;
    pub const core_arenaReturnLease = core.arenaReturnLease;
    pub const core_arenaTail = core.arenaTail;
    pub const core_arenaTakeLease = core.arenaTakeLease;
    pub const core_arenaTotal = core.arenaTotal;
    pub const core_arenaUnbindTail = core.arenaUnbindTail;
    pub const core_beginNarrow = core.beginNarrow;
    pub const core_beginNarrowOn = core.beginNarrowOn;
    pub const core_beginRecording = core.beginRecording;
    pub const core_beginWide = core.beginWide;
    pub const core_beginWideBand = core.beginWideBand;
    pub const core_bind = core.bind;
    pub const core_bindOut = core.bindOut;
    pub const core_bindOutDisjoint = core.bindOutDisjoint;
    pub const core_budget = core.budget;
    pub const core_canCoalesceStore = core.canCoalesceStore;
    pub const core_canSuspendExecution = core.canSuspendExecution;
    pub const core_capped = core.capped;
    pub const core_close = core.close;
    pub const core_closePool = core.closePool;
    pub const core_countUpdate = core.countUpdate;
    pub const core_counterPage = core.counterPage;
    pub const core_createMappedSlab = core.createMappedSlab;
    pub const core_dispatch = core.dispatch;
    pub const core_dispatchGroups = core.dispatchGroups;
    pub const core_dropPending = core.dropPending;
    pub const core_dryNoPipeline = core.dryNoPipeline;
    pub const core_dryOn = core.dryOn;
    pub const core_encodeExternalSignal = core.encodeExternalSignal;
    pub const core_endNarrow = core.endNarrow;
    pub const core_endRecording = core.endRecording;
    pub const core_endWide = core.endWide;
    pub const core_evalPoint = core.evalPoint;
    pub const core_externalSlabTotal = core.externalSlabTotal;
    pub const core_fault_arm = core.fault.arm;
    pub const core_fault_armAt = core.fault.armAt;
    pub const core_fault_armEvery = core.fault.armEvery;
    pub const core_fault_armed = core.fault.armed;
    pub const core_fault_count = core.fault.count;
    pub const core_fault_disarm = core.fault.disarm;
    pub const core_flushEncoderAndWaitEvent = core.flushEncoderAndWaitEvent;
    pub const core_freeExternalSlab = core.freeExternalSlab;
    pub const core_freeExternalSlabNoSync = core.freeExternalSlabNoSync;
    pub const core_freePending = core.freePending;
    pub const core_fresh = core.fresh;
    pub const core_freshForHost = core.freshForHost;
    pub const core_freshHost = core.freshHost;
    pub const core_freshOut = core.freshOut;
    pub const core_fromHost = core.fromHost;
    pub const core_gatePool = core.gatePool;
    pub const core_gpuTimeTaken = core.gpuTimeTaken;
    pub const core_hasExternalEventAbort = core.hasExternalEventAbort;
    pub const core_hasOpenPass = core.hasOpenPass;
    pub const core_hostBytes = core.hostBytes;
    pub const core_hostRead = core.hostRead;
    pub const core_hostResult = core.hostResult;
    pub const core_idle = core.idle;
    pub const core_into = core.into;
    pub const core_intoArmed = core.intoArmed;
    pub const core_isKvOffloadActive = core.isKvOffloadActive;
    pub const core_isSealed = core.isSealed;
    pub const core_isSuspended = core.isSuspended;
    pub const core_dryStorePoolLen = core.dryStorePoolLen;
    pub const core_holdDryStorePool = core.holdDryStorePool;
    pub const core_kernelProfOn = core.kernelProfOn;
    pub const core_kernelProfile = core.kernelProfile;
    pub const core_late_names_clear = core.late_names.clear;
    pub const core_late_names_copy = core.late_names.copy;
    pub const core_late_names_snapshot = core.late_names.snapshot;
    pub const core_logKernelProfile = core.logKernelProfile;
    pub const core_logPoolPeakTrace = core.logPoolPeakTrace;
    pub const core_madePipeline = core.madePipeline;
    pub const core_mappedTotal = core.mappedTotal;
    pub const core_maxBufferLength = core.maxBufferLength;
    pub const core_moveToMapped = core.moveToMapped;
    pub const core_moveToMappedSlice = core.moveToMappedSlice;
    pub const core_moveToMappedSynced = core.moveToMappedSynced;
    pub const core_narrowArenaCreate = core.narrowArenaCreate;
    pub const core_narrowArenaDestroy = core.narrowArenaDestroy;
    pub const core_narrowArenaTotal = core.narrowArenaTotal;
    pub const core_newPending = core.newPending;
    pub const core_newSharedEvent = core.newSharedEvent;
    pub const core_noteLate = core.noteLate;
    pub const core_noteZeroFill = core.noteZeroFill;
    pub const core_openDispatches = core.openDispatches;
    pub const core_pass = core.pass;
    pub const core_peakTrace = core.peakTrace;
    pub const core_pipelineCount = core.pipelineCount;
    pub const core_planActive = core.planActive;
    pub const core_poison_free = core.poison.free;
    pub const core_poolFree = core.poolFree;
    pub const core_poolGate = core.poolGate;
    pub const core_poolHeldPeak = core.poolHeldPeak;
    pub const core_poolLimit = core.poolLimit;
    pub const core_poolPeak = core.poolPeak;
    pub const core_poolTotal = core.poolTotal;
    pub const core_preloadedPipeline = core.preloadedPipeline;
    pub const core_rdmaCbStride = core.rdmaCbStride;
    pub const core_rdmaStagePtr = core.rdmaStagePtr;
    pub const core_releaseDryStorePool = core.releaseDryStorePool;
    pub const core_readBytes = core.readBytes;
    pub const core_ready = core.ready;
    pub const core_recordHostSyncedRdma = core.recordHostSyncedRdma;
    pub const core_recordingReadbacks = core.recordingReadbacks;
    pub const core_recoverTickState = core.recoverTickState;
    pub const core_refusedWide = core.refusedWide;
    pub const core_refusing = core.refusing;
    pub const core_release = core.release;
    pub const core_releaseMappedSlab = core.releaseMappedSlab;
    pub const core_resetKernelProfile = core.resetKernelProfile;
    pub const core_resetPoolPeak = core.resetPoolPeak;
    pub const core_resumeExecution = core.resumeExecution;
    pub const core_retryUnpinnedArenas = core.retryUnpinnedArenas;
    pub const core_retryUnpinnedExternalSlabs = core.retryUnpinnedExternalSlabs;
    pub const core_room = core.room;
    pub const core_scalar = core.scalar;
    pub const core_sessionModeName = core.sessionModeName;
    pub const core_setDryMakes = core.setDryMakes;
    pub const core_setExternalEventAbort = core.setExternalEventAbort;
    pub const core_setKernelProfHook = core.setKernelProfHook;
    pub const core_setKvOffloadActive = core.setKvOffloadActive;
    pub const core_setRdmaCbStride = core.setRdmaCbStride;
    pub const core_setRdmaSync = core.setRdmaSync;
    pub const core_setRefusal = core.setRefusal;
    pub const core_setUseInputCoherent = core.setUseInputCoherent;
    pub const core_settled = core.settled;
    pub const core_share = core.share;
    pub const core_sole = core.sole;
    pub const core_soleWith = core.soleWith;
    pub const core_stats = core.stats;
    pub const core_submit = core.submit;
    pub const core_submitForRdma = core.submitForRdma;
    pub const core_suspendExecution = core.suspendExecution;
    pub const core_sync = core.sync;
    pub const core_take = core.take;
    pub const core_takeLateUnallowed = core.takeLateUnallowed;
    pub const core_takeLeakedWarmSkipped = core.takeLeakedWarmSkipped;
    pub const core_takePassHighs = core.takePassHighs;
    pub const core_takeRefusal = core.takeRefusal;
    pub const core_touch = core.touch;
    pub const core_touchSync = core.touchSync;
    pub const core_trim = core.trim;
    pub const core_trimFreeAbove = core.trimFreeAbove;
    pub const core_uncapped = core.uncapped;
    pub const core_useInputCoherent = core.useInputCoherent;
    pub const core_waitExternalEvent = core.waitExternalEvent;
    pub const core_waitWritten = core.waitWritten;
    pub const core_warmSkipped = core.warmSkipped;
    pub const core_warmSkippedEnd = core.warmSkippedEnd;
    pub const core_warmSkippedLoads = core.warmSkippedLoads;
    pub const core_wideArenaTotal = core.wideArenaTotal;
    pub const core_widePhase = core.widePhase;
    pub const core_wrapExternalSlabTensor = core.wrapExternalSlabTensor;
    pub const core_wrapMapped = core.wrapMapped;
    pub const core_wrapMappedAliased = core.wrapMappedAliased;
    pub const core_wrapMappedAliasedFillable = core.wrapMappedAliasedFillable;
    pub const core_wrapMappedFillable = core.wrapMappedFillable;
    pub const core_wrapMappedSlice = core.wrapMappedSlice;
    pub const core_wrapOwned = core.wrapOwned;
    pub const matmul_exactF32 = matmul.exactF32;
    pub const matmul_exactF32End = matmul.ExactF32.end;
    pub const matmul_gpu = matmul.gpu;
    pub const matmul_matmul = matmul.matmul;
    pub const matmul_matrixUnits = matmul.matrixUnits;
    pub const matmul_rereadTf32 = matmul.rereadTf32;
    pub const matmul_swapExactF32 = matmul.swapExactF32;
    pub const matmul_tf32Units = matmul.tf32Units;
    pub const metal_BinaryArchive_release = metal.BinaryArchive.release;
    pub const metal_BinaryArchive_serialize = metal.BinaryArchive.serialize;
    pub const metal_Buffer_allocatedSize = metal.Buffer.allocatedSize;
    pub const metal_Buffer_bytes = metal.Buffer.bytes;
    pub const metal_Buffer_fromExternal = metal.Buffer.fromExternal;
    pub const metal_Buffer_gpuAddress = metal.Buffer.gpuAddress;
    pub const metal_Buffer_length = metal.Buffer.length;
    pub const metal_Buffer_release = metal.Buffer.release;
    pub const metal_Committed_droppedDispatches = metal.Committed.droppedDispatches;
    pub const metal_Committed_emitDispatchTimeline = metal.Committed.emitDispatchTimeline;
    pub const metal_Committed_emitDispatchTimelineWithPhase = metal.Committed.emitDispatchTimelineWithPhase;
    pub const metal_Committed_ended = metal.Committed.ended;
    pub const metal_Committed_failed = metal.Committed.failed;
    pub const metal_Committed_gpuCompleted = metal.Committed.gpuCompleted;
    pub const metal_Committed_gpuSpan = metal.Committed.gpuSpan;
    pub const metal_Committed_hadFeedbackError = metal.Committed.hadFeedbackError;
    pub const metal_Committed_release = metal.Committed.release;
    pub const metal_Committed_timedOut = metal.Committed.timedOut;
    pub const metal_Committed_wait = metal.Committed.wait;
    pub const metal_Committed_waitDone = metal.Committed.waitDone;
    pub const metal_Device_addComputeToArchive = metal.Device.addComputeToArchive;
    pub const metal_Device_alloc = metal.Device.alloc;
    pub const metal_Device_allocArena = metal.Device.allocArena;
    pub const metal_Device_begin = metal.Device.begin;
    pub const metal_Device_beginConcurrent = metal.Device.beginConcurrent;
    pub const metal_Device_compileSource = metal.Device.compileSource;
    pub const metal_Device_compileSourceVersion = metal.Device.compileSourceVersion;
    pub const metal_Device_currentAllocatedSize = metal.Device.currentAllocatedSize;
    pub const metal_Device_fence = metal.Device.fence;
    pub const metal_Device_load = metal.Device.load;
    pub const metal_Device_maxBufferLength = metal.Device.maxBufferLength;
    pub const metal_Device_newBinaryArchive = metal.Device.newBinaryArchive;
    pub const metal_Device_newQueue = metal.Device.newQueue;
    pub const metal_Device_pipelineFromArchive = metal.Device.pipelineFromArchive;
    pub const metal_Device_pipelineOf = metal.Device.pipelineOf;
    pub const metal_Device_pipelineOfConstants = metal.Device.pipelineOfConstants;
    pub const metal_Device_pipelineOfFlags = metal.Device.pipelineOfFlags;
    pub const metal_Device_recommendedMaxWorkingSetSize = metal.Device.recommendedMaxWorkingSetSize;
    pub const metal_Device_recoverAfterStall = metal.Device.recoverAfterStall;
    pub const metal_Device_registryId = metal.Device.registryId;
    pub const metal_Device_sharedEvent = metal.Device.sharedEvent;
    pub const metal_Device_supportsNax = metal.Device.supportsNax;
    pub const metal_Device_touch = metal.Device.touch;
    pub const metal_Device_touchAfterEviction = metal.Device.touchAfterEviction;
    pub const metal_Device_touchSync = metal.Device.touchSync;
    pub const metal_Device_wrap = metal.Device.wrap;
    pub const metal_Fence_release = metal.Fence.release;
    pub const metal_Library_functionNames = metal.Library.functionNames;
    pub const metal_Library_release = metal.Library.release;
    pub const metal_Pass_buffer = metal.Pass.buffer;
    pub const metal_Pass_bytes = metal.Pass.bytes;
    pub const metal_Pass_commit = metal.Pass.commit;
    pub const metal_Pass_commitSignal = metal.Pass.commitSignal;
    pub const metal_Pass_commitSignalWithTiming = metal.Pass.commitSignalWithTiming;
    pub const metal_Pass_commitWithTiming = metal.Pass.commitWithTiming;
    pub const metal_Pass_discard = metal.Pass.discard;
    pub const metal_Pass_dispatch = metal.Pass.dispatch;
    pub const metal_Pass_dispatchGroups = metal.Pass.dispatchGroups;
    pub const metal_Pass_dispatchGroupsIndirect = metal.Pass.dispatchGroupsIndirect;
    pub const metal_Pass_endEncoder = metal.Pass.endEncoder;
    pub const metal_Pass_ensureEncoder = metal.Pass.ensureEncoder;
    pub const metal_Pass_memoryBarrier = metal.Pass.memoryBarrier;
    pub const metal_Pass_pipeline = metal.Pass.pipeline;
    pub const metal_Pass_replay = metal.Pass.replay;
    pub const metal_Pass_updateFence = metal.Pass.updateFence;
    pub const metal_Pass_waitFence = metal.Pass.waitFence;
    pub const metal_Pass_waitSharedEvent = metal.Pass.waitSharedEvent;
    pub const metal_Pipeline_release = metal.Pipeline.release;
    pub const metal_Queue_begin = metal.Queue.begin;
    pub const metal_Queue_deinit = metal.Queue.deinit;
    pub const metal_Queue_isStalled = metal.Queue.isStalled;
    pub const metal_Queue_recoverAfterStall = metal.Queue.recoverAfterStall;
    pub const metal_Recorder_clear = metal.Recorder.clear;
    pub const metal_Recorder_replay = metal.Recorder.replay;
    pub const metal_Recorder_trySetBoundBuffer = metal.Recorder.trySetBoundBuffer;
    pub const metal_Recorder_trySetBuffer = metal.Recorder.trySetBuffer;
    pub const metal_Recorder_trySetBytes = metal.Recorder.trySetBytes;
    pub const metal_SharedEventListener_abort = metal.SharedEventListener.abort;
    pub const metal_SharedEventListener_deinit = metal.SharedEventListener.deinit;
    pub const metal_SharedEventListener_init = metal.SharedEventListener.init;
    pub const metal_SharedEventListener_isAborted = metal.SharedEventListener.isAborted;
    pub const metal_SharedEventListener_resetAbort = metal.SharedEventListener.resetAbort;
    pub const metal_SharedEventListener_waitHybrid = metal.SharedEventListener.waitHybrid;
    pub const metal_SharedEvent_release = metal.SharedEvent.release;
    pub const metal_SharedEvent_setSignaledValue = metal.SharedEvent.setSignaledValue;
    pub const metal_SharedEvent_signaledValue = metal.SharedEvent.signaledValue;
    pub const metal_SharedEvent_waitHybrid = metal.SharedEvent.waitHybrid;
    pub const metal_SharedEvent_waitUntilSignaledValue = metal.SharedEvent.waitUntilSignaledValue;
    pub const metal_allocatedBytes = metal.allocatedBytes;
    pub const metal_commitResident = metal.commitResident;
    pub const metal_device = metal.device;
    pub const metal_deviceInitialized = metal.deviceInitialized;
    pub const metal_hasInFlightTimeout = metal.hasInFlightTimeout;
    pub const metal_hasRetiredQueues = metal.hasRetiredQueues;
    pub const metal_healthFault = metal.healthFault;
    pub const metal_isMetal4Active = metal.isMetal4Active;
    pub const metal_isMetal4Stalled = metal.isMetal4Stalled;
    pub const metal_lastError = metal.lastError;
    pub const metal_metal4ErrorFeedbackEnabled = metal.metal4ErrorFeedbackEnabled;
    pub const metal_metal4TimingEnabled = metal.metal4TimingEnabled;
    pub const metal_rawRegistryId = metal.rawRegistryId;
    pub const metal_recoverStalledQueue = metal.recoverStalledQueue;
    pub const metal_residentDirty = metal.residentDirty;
    pub const metal_residentSets = metal.residentSets;
    pub const metal_setError = metal.setError;
    pub const metal_touchesCount = metal.touchesCount;
    pub const tensor_array_eval = tensor.mlx_array_eval;
    pub const tensor_array_item_bool = tensor.mlx_array_item_bool;
    pub const tensor_array_item_float32 = tensor.mlx_array_item_float32;
    pub const tensor_array_item_int32 = tensor.mlx_array_item_int32;
    pub const tensor_array_new_bool = tensor.mlx_array_new_bool;
    pub const tensor_array_new_data = tensor.mlx_array_new_data;
    pub const tensor_array_new_float = tensor.mlx_array_new_float;
    pub const tensor_array_new_int = tensor.mlx_array_new_int;
    pub const tensor_array_set = tensor.mlx_array_set;
    pub const tensor_async_eval = tensor.mlx_async_eval;
    pub const tensor_checkError = tensor.checkError;
    pub const tensor_checkErrorDecode = tensor.checkErrorDecode;
    pub const tensor_checkLatch = tensor.checkLatch;
    pub const tensor_dtypeTraceArm = tensor.dtypeTraceArm;
    pub const tensor_errorLatched = tensor.errorLatched;
    pub const tensor_errorPending = tensor.errorPending;
    pub const tensor_eval = tensor.mlx_eval;
    pub const tensor_fast_metal_kernel_apply = tensor.mlx_fast_metal_kernel_apply;
    pub const tensor_fast_metal_kernel_config_add_output_arg = tensor.mlx_fast_metal_kernel_config_add_output_arg;
    pub const tensor_fast_metal_kernel_config_add_template_arg_bool = tensor.mlx_fast_metal_kernel_config_add_template_arg_bool;
    pub const tensor_fast_metal_kernel_config_add_template_arg_dtype = tensor.mlx_fast_metal_kernel_config_add_template_arg_dtype;
    pub const tensor_fast_metal_kernel_config_add_template_arg_int = tensor.mlx_fast_metal_kernel_config_add_template_arg_int;
    pub const tensor_fast_metal_kernel_config_free = tensor.mlx_fast_metal_kernel_config_free;
    pub const tensor_fast_metal_kernel_config_new = tensor.mlx_fast_metal_kernel_config_new;
    pub const tensor_fast_metal_kernel_config_set_grid = tensor.mlx_fast_metal_kernel_config_set_grid;
    pub const tensor_fast_metal_kernel_config_set_thread_group = tensor.mlx_fast_metal_kernel_config_set_thread_group;
    pub const tensor_fast_metal_kernel_free = tensor.mlx_fast_metal_kernel_free;
    pub const tensor_fast_metal_kernel_new = tensor.mlx_fast_metal_kernel_new;
    pub const tensor_gpuTouch = tensor.gpuTouch;
    pub const tensor_kernelApplyCounted = tensor.kernelApplyCounted;
    pub const tensor_kernelApplyInPlace = tensor.kernelApplyInPlace;
    pub const tensor_kernelApplyInto = tensor.kernelApplyInto;
    pub const tensor_kernelNewSource = tensor.kernelNewSource;
    pub const tensor_latchError = tensor.latchError;
    pub const tensor_maxRecommendedWorkingSet = tensor.maxRecommendedWorkingSet;
    pub const tensor_memoryRefusals = tensor.memoryRefusals;
    pub const tensor_noGpuBackend = tensor.noGpuBackend;
    pub const tensor_peekErrorMessage = tensor.peekErrorMessage;
    pub const tensor_peekErrorName = tensor.peekErrorName;
    pub const tensor_random_key = tensor.mlx_random_key;
    pub const tensor_synchronize = tensor.mlx_synchronize;
    pub const tensor_takeError = tensor.takeError;
    pub const tensor_takeErrorIf = tensor.takeErrorIf;
    pub const tensor_takeThreadgroupLimit = tensor.takeThreadgroupLimit;
    pub const tensor_vector_array_append_value = tensor.mlx_vector_array_append_value;
    pub const tensor_vector_array_new = tensor.mlx_vector_array_new;
    pub const tensor_vector_array_new_data = tensor.mlx_vector_array_new_data;
    pub const tensor_vector_array_new_value = tensor.mlx_vector_array_new_value;
    pub const tensor_vector_string_free = tensor.mlx_vector_string_free;
    pub const tensor_vector_string_new_data = tensor.mlx_vector_string_new_data;
    pub const ops_makeCopiesAhead = ops.makeCopiesAhead;
    pub const pc_abort = pipeline_cache.abort;
    pub const pc_finish = pipeline_cache.finish;
    pub const pc_lastMetalError = pipeline_cache.lastMetalError;
    pub const pc_openArchive = pipeline_cache.openArchive;
    pub const pc_start = pipeline_cache.start;
    pub const pc_startWithArchive = pipeline_cache.startWithArchive;
    pub const pc_writeArchive = pipeline_cache.writeArchive;
    pub const reg_forgetStock = pipeline_registry.forgetStock;
    pub const reg_generationCount = pipeline_registry.generationCount;
    pub const reg_inStock = pipeline_registry.inStock;
    pub const reg_lostCount = pipeline_registry.lostCount;
    pub const reg_manifestClosed = pipeline_registry.manifestClosed;
    pub const reg_putMarker = pipeline_registry.putMarker;
    pub const reg_putStock = pipeline_registry.putStock;
    pub const reg_recipes = pipeline_registry.recipes;
    pub const reg_record = pipeline_registry.record;
    pub const reg_recordMarker = pipeline_registry.recordMarker;
    pub const reg_settleMarkers = pipeline_registry.settleMarkers;
    pub const reg_takeMarker = pipeline_registry.takeMarker;
    pub const reg_takeStock = pipeline_registry.takeStock;
    pub const route_Makers_end = route.Makers.end;
    pub const route_Scope_end = route.Scope.end;
    pub const route_Seal_end = route.Seal.end;
    pub const route_Turn_end = route.Turn.end;
    pub const route_budget = route.budget;
    pub const route_budgetWide = route.budgetWide;
    pub const route_canMoveTight = route.canMoveTight;
    pub const route_copyOwned = route.copyOwned;
    pub const route_dropPending = route.dropPending;
    pub const route_enable = route.enable;
    pub const route_enter = route.enter;
    pub const route_forgetSlot = route.forgetSlot;
    pub const route_freshArray = route.freshArray;
    pub const route_fusedChainByTag = route.fusedChainByTag;
    pub const route_hold = route.hold;
    pub const route_holdCount = route.holdCount;
    pub const route_holding = route.holding;
    pub const route_hostFilled = route.hostFilled;
    pub const route_hostResultBytes = route.hostResultBytes;
    pub const route_hostWritable = route.hostWritable;
    pub const route_isActive = route.isActive;
    pub const route_isEnabled = route.isEnabled;
    pub const route_kernelKeyBuilds = route.kernelKeyBuilds;
    pub const route_latePipelines = route.latePipelines;
    pub const route_lateWhere = route.lateWhere;
    pub const route_leftByTest = route.leftByTest;
    pub const route_liftWide = route.liftWide;
    pub const route_makers = route.makers;
    pub const route_matmulGrouped = route.matmulGrouped;
    pub const route_matmulInto = route.matmulInto;
    pub const route_matmulRowsAs = route.matmulRowsAs;
    pub const route_array_free = route.mlx_array_free;
    pub const route_array_new_data = route.mlx_array_new_data;
    pub const route_array_set = route.mlx_array_set;
    pub const route_moveToMapped = route.moveToMapped;
    pub const route_openDispatches = route.openDispatches;
    pub const route_ownWeights = route.ownWeights;
    pub const route_phase = route.phase;
    pub const route_pipelinesMade = route.pipelinesMade;
    pub const route_poolRefusals = route.poolRefusals;
    pub const route_preloadedPipelines = route.preloadedPipelines;
    pub const route_putAlongInPlace = route.putAlongInPlace;
    pub const route_recordHostSyncedRdma = route.recordHostSyncedRdma;
    pub const route_refusalCount = route.refusalCount;
    pub const route_refuseRuntime = route.refuseRuntime;
    pub const route_refusedBudget = route.refusedBudget;
    pub const route_reserve = route.reserve;
    pub const route_room = route.room;
    pub const route_roomFor = route.roomFor;
    pub const route_seal = route.seal;
    pub const route_sealed = route.sealed;
    pub const route_setEnabled = route.setEnabled;
    pub const route_setFreeCap = route.setFreeCap;
    pub const route_setOwnWeights = route.setOwnWeights;
    pub const route_setPassPhase = route.setPassPhase;
    pub const route_settleNow = route.settleNow;
    pub const route_sole = route.sole;
    pub const route_soleWithView = route.soleWithView;
    pub const route_submit = route.submit;
    pub const route_submitForRdma = route.submitForRdma;
    pub const route_sync = route.sync;
    pub const route_traceRefusal = route.traceRefusal;
    pub const route_turnIdle = route.turnIdle;
    pub const route_turnTo = route.turnTo;
    pub const route_turnToModel = route.turnToModel;
    pub const route_unhold = route.unhold;
    pub const route_unsealed = route.unsealed;
    pub const route_waitWritten = route.waitWritten;
    pub const route_warmSkipped = route.warmSkipped;
    pub const route_warmSkippedEnd = route.warmSkippedEnd;
    pub const route_warmSkippedLoads = route.warmSkippedLoads;
    pub const route_wrapExternalSlab = route.wrapExternalSlab;
    pub const route_wrapMapped = route.wrapMapped;
    pub const route_wrapMappedAliased = route.wrapMappedAliased;
    pub const route_wrapMappedAliasedFillable = route.wrapMappedAliasedFillable;
    pub const route_wrapMappedFillable = route.wrapMappedFillable;
    pub const route_wrapOwned = route.wrapOwned;
    pub const route_writeSlice = route.writeSlice;
    pub const route_zerosOnGpu = route.zerosOnGpu;
    pub const ops_broadcastTo = ops.broadcastTo;
    pub const ops_contiguous = ops.contiguous;
    pub const ops_reinterpret = ops.reinterpret;
    pub const ops_reserve = ops.reserve;
    pub const ops_slice = ops.slice;
    pub const ops_take = ops.take;
    pub const ops_transpose = ops.transpose;
    pub const stock_forget = stock.forget;
    pub const stock_has = stock.has;
    pub const stock_isNoting = stock.isNoting;
    pub const stock_kernel = stock.kernel;
    pub const stock_kernelConstants = stock.kernelConstants;
    pub const stock_kernelConstantsMade = stock.kernelConstantsMade;
    pub const stock_kernelFlags = stock.kernelFlags;
    pub const stock_kernelMade = stock.kernelMade;
    pub const stock_lib = stock.lib;
    pub const stock_metallibPath = stock.metallibPath;
    pub const stock_preload = stock.preload;
    pub const tl_appendBatch = timeline.appendBatch;
    pub const tl_dispatchGranularity = timeline.dispatchGranularity;
    pub const tl_droppedCount = timeline.droppedCount;
    pub const tl_enabled = timeline.enabled;
    pub const tl_flush = timeline.flush;
    pub const tl_nextBatchId = timeline.nextBatchId;
    pub const tl_noteDropped = timeline.noteDropped;
    pub const tl_registerMainThread = timeline.registerMainThread;
    pub const tl_stopCpuSampler = timeline.stopCpuSampler;
};

/// Comptime-checks 1-to-1 parity between `cooler_call.symbol_names` and `fns`, and forces
/// signature type resolution for every exported Cooler entry.
pub fn verifyExports() void {
    comptime {
        @setEvalBranchQuota(50_000);
        for (std.meta.declarations(cooler_call.symbol_names)) |decl_name| {
            if (!@hasDecl(fns, decl_name)) {
                @compileError("cooler_unit.verifyExports: missing impl for cooler_call.symbol_names." ++ decl_name);
            }
            _ = @TypeOf(@field(fns, decl_name));
        }
        for (std.meta.declarations(fns)) |decl_name| {
            if (!@hasDecl(cooler_call.symbol_names, decl_name)) {
                @compileError("cooler_unit.verifyExports: exported impl '" ++ decl_name ++ "' missing from cooler_call.symbol_names");
            }
        }
    }
}

const cooler_cells = .{
    tensor.op_count_cell,
    tensor.expected_refusal_tls,
    tensor.side_cache_enrolled_cell,
    plan_api.session_cell,
    plan_api.shared_tail_cell,
    pipeline_manifest.state_cell,
    pipeline_manifest.active_pack_catalog_tls,
};

fn keepShared() callconv(.c) void {
    shared_cell.keepAll(cooler_cells);
    if (comptime @import("build_options").test_seams) tensor.test_state_cell.keep();
}

fn exportCoreTestPtrs(out: *core.TestPtrs) callconv(.c) void {
    out.* = core.testPtrs();
}

fn exportBindFaultSites(p: *tensor.FaultSites) callconv(.c) void {
    core.fault.bindRemoteSites(p);
}

fn exportKernelTestPtrs(out: *@import("tensor/kernel.zig").TestPtrs) callconv(.c) void {
    out.* = @import("tensor/kernel.zig").testPtrs();
}

pub fn exportAll() void {
    comptime {
        verifyExports();
        shared_cell.validateRegistry(cooler_cells);
        for (cooler_cells) |Cell| {
            _ = &Cell.keep;
        }
        if (unit_split.export_cooler) {
            tensor.exportAllRouted();
            unit_call.exportAllHashed("sushi_cooler_", fns);
            @export(&keepShared, .{ .name = "sushi_cooler_keep_shared", .visibility = .hidden });
            if (@import("build_options").test_seams) {
                _ = &tensor.test_state_cell.keep;
                @export(&exportCoreTestPtrs, .{ .name = "sushi_cooler_test_core_ptrs", .visibility = .hidden });
                @export(&exportBindFaultSites, .{ .name = "sushi_cooler_test_bind_fault_sites", .visibility = .hidden });
                @export(&exportKernelTestPtrs, .{ .name = "sushi_cooler_test_kernel_ptrs", .visibility = .hidden });
            }
        }
    }
}

comptime {
    exportAll();
}
