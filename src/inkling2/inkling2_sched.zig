//! Inkling-2 as the scheduler sees it: until its forward is ported it batches nothing, so every slot ticks alone.
const model = @import("../model.zig");

pub fn batches(config: *const model.ModelConfig) bool {
    _ = config;
    return false;
}
