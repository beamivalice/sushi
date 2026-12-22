//! Direct local engine backend used inside `engine.o`, monolithic (`-Dunits=false`), and test
//! builds. Never attached to `host.o` under `-Dunits=true` (which receives `engine_backend_stub.zig`),
//! keeping `src/scheduler.zig` and engine implementation files completely out of `host.o`'s cache.
pub const scheduler = @import("scheduler.zig");
pub const kld = @import("kld.zig");
pub const memory_bill = @import("memory_bill.zig");
pub const offline_runner = @import("offline_runner.zig");
pub const tp = @import("tp.zig");
pub const model_load = @import("model_load.zig");
pub const billing_root = @import("billing/root.zig");
pub const static_bill = @import("billing/static_bill.zig");
