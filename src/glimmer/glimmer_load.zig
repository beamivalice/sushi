//! Muse-Glimmer-1.5 catalog-driven zero-copy weight loader (`CatalogLoader` + `CatalogWeights`).
//! Supports both BF16 (`*.weight`) and Meta QAD INT4 (`*.weight_packed` + `.weight_scale` + `.weight_offset`)
//! checkpoints seamlessly, classifying vision tensors into `.vision` so text-only loads skip them cleanly.
const std = @import("std");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const catalog_loader = @import("../arch/catalog_loader.zig");
const cfg = @import("glimmer_config.zig");

const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const TensorEntry = catalog_mod.TensorEntry;
const ModelConfig = model.ModelConfig;

pub fn isVisionKey(key: []const u8) bool {
    return std.mem.startsWith(u8, key, "model.vision_tower.") or
        std.mem.startsWith(u8, key, "model.vision_adapter.") or
        std.mem.startsWith(u8, key, "model.vision_projection.") or
        std.mem.startsWith(u8, key, "vision_tower.") or
        std.mem.startsWith(u8, key, "vision_adapter.") or
        std.mem.startsWith(u8, key, "vision_projection.");
}

pub fn isTextKey(key: []const u8) bool {
    return std.mem.startsWith(u8, key, "model.language_model.") or
        std.mem.startsWith(u8, key, "language_model.model.") or
        std.mem.startsWith(u8, key, "lm_head.") or
        std.mem.startsWith(u8, key, "model.embed_tokens.") or
        std.mem.startsWith(u8, key, "model.layers.") or
        std.mem.startsWith(u8, key, "model.norm.");
}

const CatalogSpec = struct {
    pub const OwnConfig = cfg.Config;
    pub const log_name = "muse_glimmer";
    pub const load_tag = "glimmer";
    pub const UnknownErr = error.GlimmerTensorUnknown;
    pub const ConfigMissingErr = error.GlimmerConfigMissing;
    pub const index_head_markers: []const []const u8 = &.{};

    pub fn ownConfig(config: *const ModelConfig) ?*const OwnConfig {
        return cfg.Config.ofPtr(config);
    }

    pub fn hasMtpConfig(_: *const OwnConfig) bool {
        return false;
    }

    pub fn drafterOn(_: *const ModelConfig) bool {
        return false;
    }

    pub fn bucketOf(_: *const OwnConfig, key: []const u8) !catalog_loader.Bucket {
        if (isVisionKey(key)) return .vision;
        if (isTextKey(key)) return .trunk;
        return .skip;
    }

    pub fn isTransientEntry(_: *const TensorEntry, _: *const ModelConfig) bool {
        return false;
    }

    pub fn entryHeldBytes(entry: *const TensorEntry) !u64 {
        return entry.nbytes;
    }

    pub fn shipsHeadFromCatalog(_: *const CheckpointCatalog) bool {
        return false;
    }
};

const Loader = catalog_loader.CatalogLoader(CatalogSpec);

pub const kept = Loader.kept;
pub const keptWith = Loader.keptWith;
pub const catalogResidentSplit = Loader.catalogResidentSplit;
pub const residentLoadBytesFromCatalog = Loader.residentLoadBytesFromCatalog;
pub const residentLoadBytes = Loader.residentLoadBytes;
pub const shipsHead = Loader.shipsHead;

pub fn weightsFromCatalog(allocator: std.mem.Allocator, catalog: *const CheckpointCatalog, config: *const ModelConfig, load_vision: bool) !model_weights.Weights {
    return @import("../arch/cooler_kit.zig").CatalogWeights(CatalogSpec).weightsFromCatalog(allocator, catalog, config, load_vision);
}

pub fn weights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) !?model_weights.Weights {
    return @import("../arch/cooler_kit.zig").CatalogWeights(CatalogSpec).weights(io, allocator, model_dir, config, load_vision);
}
