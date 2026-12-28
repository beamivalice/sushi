//! Direct local model-load & billing backend used inside `model_load_billing.o`, monolithic
//! (`-Dunits=false`), and test builds. Never attached to non-owning `.o` units under `-Dunits=true`.
pub const model_load = @import("model_load.zig");
pub const load_settings = @import("model_load/settings.zig");
pub const load_streaming = @import("model_load/streaming.zig");
pub const load_weights = @import("model_load/weights.zig");
pub const prefix_attach = @import("model_load/prefix_attach.zig");
pub const model_lifecycle = @import("scheduler/model_lifecycle.zig");
pub const billing_root = @import("billing/root.zig");
pub const static_bill = @import("billing/static_bill.zig");
pub const billing_budget = @import("billing/budget.zig");
pub const billing_policy = @import("billing/policy.zig");
pub const billing_ledger_plan = @import("billing/ledger_plan.zig");
pub const billing_machine = @import("billing/machine.zig");
pub const billing_residency = @import("billing/residency.zig");
pub const billing_warm = @import("billing/warm.zig");
pub const memory_bill = @import("memory_bill.zig");
pub const model_settings = @import("model_settings.zig");
pub const settings_resolve = @import("settings_resolve.zig");
pub const applyServerDefaults = @import("model_load_billing_exports.zig").applyServerDefaults;
pub const offlineLoadAndSetup = @import("model_load_billing_exports.zig").fns.model_load_offlineLoadAndSetup;
