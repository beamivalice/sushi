//! `head_capture` plan reader, train/val split, deterministic same-length batching.
//! Owned exclusively by Slice 1 (`tune-core-io-dp-optim`).
const std = @import("std");
const types = @import("tune_types.zig");

pub const WindowMeta = struct {
    id: []u8,
    tokens: usize,
    token_offset: usize,
};

pub const Plan = struct {
    allocator: std.mem.Allocator,
    plan_dir: []u8,
    windows: []WindowMeta,
    hidden_dim: usize,
    digest: [32]u8,

    pub fn open(a: std.mem.Allocator, io: std.Io, plan_dir: []const u8) !Plan {
        _ = a;
        _ = io;
        _ = plan_dir;
        return error.NotImplemented;
    }

    pub fn deinit(self: *Plan) void {
        for (self.windows) |w| self.allocator.free(w.id);
        self.allocator.free(self.windows);
        self.allocator.free(self.plan_dir);
    }

    pub fn split(self: *const Plan, a: std.mem.Allocator, val_windows: usize) !struct { train: []usize, val: []usize } {
        _ = self;
        _ = a;
        _ = val_windows;
        return error.NotImplemented;
    }

    pub fn batches(self: *const Plan, a: std.mem.Allocator, indices: []const usize, batch_tokens: usize, seed: u64) ![][]usize {
        _ = self;
        _ = a;
        _ = indices;
        _ = batch_tokens;
        _ = seed;
        return error.NotImplemented;
    }

    pub fn loadBatch(self: *const Plan, a: std.mem.Allocator, window_indices: []const usize) !types.OwnedBatch {
        _ = self;
        _ = a;
        _ = window_indices;
        return error.NotImplemented;
    }

    pub fn planRef(self: *const Plan) types.PlanRef {
        return .{
            .ptr = self,
            .loadBatch = loadBatchErased,
            .windowCount = windowCountErased,
            .windowTokens = windowTokensErased,
        };
    }

    fn loadBatchErased(ptr: *const anyopaque, a: std.mem.Allocator, window_indices: []const usize) anyerror!types.OwnedBatch {
        const self: *const Plan = @ptrCast(@alignCast(ptr));
        return self.loadBatch(a, window_indices);
    }

    fn windowCountErased(ptr: *const anyopaque) usize {
        const self: *const Plan = @ptrCast(@alignCast(ptr));
        return self.windows.len;
    }

    fn windowTokensErased(ptr: *const anyopaque, idx: usize) usize {
        const self: *const Plan = @ptrCast(@alignCast(ptr));
        return self.windows[idx].tokens;
    }
};
