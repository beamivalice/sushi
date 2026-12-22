//! Compatibility C-ABI facade for `src/server.zig` (owned by a parallel wave).
//! Delegates `tpCancelLink` to `src/scheduler_call.zig` (`sushi_scheduler_tp_cancelLink`).
const scheduler_call = @import("scheduler_call.zig");

pub const tpCancelLink = scheduler_call.tpCancelLink;
