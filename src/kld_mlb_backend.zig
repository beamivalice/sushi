//! Scheduler-free subset of `model_load_billing_backend.zig` exposed on arch/bento unit roots
//! (`dsv41_unit`, `mistral5_unit`, `step5_unit`, `qwen4_unit`, `bento_unit_host_qwen4`) so
//! `kld.zig` can compile its direct non-extern fallback without importing `scheduler/*`.
pub const load_settings = @import("model_load/settings.zig");
pub const load_streaming = @import("model_load/streaming.zig");
pub const load_weights = @import("model_load/weights.zig");
pub const billing_budget = @import("billing/budget.zig");
pub const billing_machine = @import("billing/machine.zig");
