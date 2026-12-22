//! Direct local trunk & KLD backend used inside `trunk_kld.o`, monolithic (`-Dunits=false`),
//! and test builds. Never attached to non-owning `.o` units under `-Dunits=true`.
pub const kld = @import("kld.zig");
pub const model_weights = @import("model_weights.zig");
pub const trunk = @import("trunk.zig");
