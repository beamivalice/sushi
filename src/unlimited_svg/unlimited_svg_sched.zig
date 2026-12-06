//! Unlimited-SVG scheduler hooks (`arch/sched.zig`): solo decode ticks (no batched MoE rows, no MTP).
const model = @import("../model.zig");
const scheduler = @import("../scheduler.zig");
const sched = @import("../arch/sched.zig");

pub fn batches(_: *const model.ModelConfig) bool {
    return false;
}

pub fn tickClass(_: *const scheduler.Slot) sched.TickClass {
    return .none;
}
