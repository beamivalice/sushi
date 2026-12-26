//! Transitional re-export shim for `src/expert_bias/preset.zig` (Wave B1).
const preset = @import("expert_bias/preset.zig");

pub const expert_cache_bias_max = preset.expert_cache_bias_max;
pub const cache_bias_choices = preset.cache_bias_choices;
pub const CacheBiasPreset = preset.CacheBiasPreset;
pub const AutoBounds = preset.AutoBounds;
pub const CacheBiasScale = preset.CacheBiasScale;
pub const ExpertCacheBias = preset.ExpertCacheBias;
pub const BiasLayoutKey = preset.BiasLayoutKey;
