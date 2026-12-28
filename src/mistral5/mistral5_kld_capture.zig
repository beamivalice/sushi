//! Mistral 5 offline KLD / resident calibration CLI orchestration (`mistral5.o`).
//!
//! Keeps `kld.loadModel`, `model_parse`, `arch/config`, and prompt/fixture orchestration in
//! `mistral5.o` while delegating the per-window GPU capture loop to `mistral5_forward.o`
//! (`fwd_call.calibRunLoaded`) at a single coarse C-ABI boundary.
const std = @import("std");
const kld = @import("../kld.zig");
const fixture = @import("../kld_fixture.zig");
const util = @import("../kld_capture_util.zig");
const lm = @import("../kld_layer_major.zig");
const tokenizer = @import("../text_chat.zig").tokenizer;
const expectError = @import("../test_expect.zig").expectError;
const types = @import("mistral5_types.zig");
const fwd_call = @import("mistral5_forward_call.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;

fn promptsFor(a: Allocator, io: Io, opts: kld.Options) ![]const fixture.Prompt {
    const prompts = try readPrompts(a, io, opts);
    if (prompts.len == 0) return error.NoPromptsFound;
    for (prompts) |p| if (p.force != null) return error.InvalidCalibrationOptions;
    return prompts;
}

fn readPrompts(a: Allocator, io: Io, opts: kld.Options) ![]const fixture.Prompt {
    const list = fixture.loadPrompts(a, io, opts.prompts, opts.limit) catch |err| {
        if (err != error.BadPromptJsonl) return err;
        // Raw chat corpora use text or messages alongside ordinary KLD rows.
        const body = try Io.Dir.cwd().readFileAlloc(io, opts.prompts, a, .limited(256 << 20));
        var lines = std.mem.splitScalar(u8, body, '\n');
        var items: std.ArrayList(fixture.Prompt) = .empty;
        while (lines.next()) |raw| {
            if (opts.limit > 0 and items.items.len >= opts.limit) break;
            const line = std.mem.trim(u8, raw, " \t\r");
            if (line.len == 0) continue;
            const row = try std.json.parseFromSliceLeaky(struct {
                prompt: ?[]const u8 = null,
                text: ?[]const u8 = null,
                messages: ?[]const struct { content: []const u8 } = null,
                prompt_ids: ?[]u32 = null,
                continuation_ids: ?[]u32 = null,
            }, a, line, .{ .ignore_unknown_fields = true });
            var contents: std.ArrayList([]const u8) = .empty;
            if (row.messages) |msgs| for (msgs) |msg| try contents.append(a, msg.content);
            const text = row.prompt orelse row.text orelse if (contents.items.len != 0)
                try std.mem.join(a, "\n", contents.items)
            else if (row.prompt_ids != null) "" else return error.BadPromptJsonl;
            const id = try std.fmt.allocPrint(a, "{d}", .{items.items.len});
            const copy = try a.dupe(u8, text);
            try items.append(a, .{ .id = id, .text = copy, .ids = row.prompt_ids, .force = row.continuation_ids });
        }
        return items.items;
    };
    return list.items;
}

fn encodeInputs(a: Allocator, prompts: []const fixture.Prompt, tok: *const tokenizer.Tokenizer, vocab: usize, max_pos: usize) ![][]u32 {
    return lm.encodePrompts(a, prompts, tok, vocab, max_pos, error.InvalidMistral5Input, error.Mistral5ContextExceeded, error.MissingTokenIds);
}

fn sourceKey(a: Allocator, io: Io, path: []const u8, inputs_hash: [64]u8, chunk: usize, lora_digest: ?u64) ![64]u8 {
    var dir = try Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
    defer dir.close(io);
    var names: std.ArrayList([]const u8) = .empty;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (std.mem.endsWith(u8, entry.name, ".safetensors") or std.mem.eql(u8, entry.name, "params.json") or
            std.mem.eql(u8, entry.name, "config.json") or std.mem.eql(u8, entry.name, types.index_name))
        {
            const name = try a.dupe(u8, entry.name);
            try names.append(a, name);
        }
    }
    std.mem.sortUnstable([]const u8, names.items, {}, struct {
        fn less(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.less);
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    hash.update(&inputs_hash);
    hash.update(std.mem.asBytes(&chunk));
    if (lora_digest) |d| {
        hash.update("lora-v1:");
        hash.update(std.mem.asBytes(&d));
    }
    for (names.items) |name| {
        const stat = try dir.statFile(io, name, .{});
        hash.update(name);
        hash.update(std.mem.asBytes(&stat.size));
        hash.update(std.mem.asBytes(&stat.mtime.nanoseconds));
    }
    return std.fmt.bytesToHex(hash.finalResult(), .lower);
}

pub fn backfillTokens(a: Allocator, io: Io, model_dir: []const u8, prompts_path: []const u8, calib: Io.Dir) !void {
    return fwd_call.calibBackfillTokens(a, io, model_dir, prompts_path, calib);
}

pub fn tryRun(a: Allocator, io: Io, opts: kld.Options, out: *kld.Out) !bool {
    if (!opts.layer_major or opts.command != .capture) return false;
    var config = @import("../model_parse.zig").parseConfig(io, a, opts.model_dir) catch return false;
    defer config.deinit(a);
    if (!@import("../arch/config.zig").isOf(&config, "mistral5")) return false;
    try run(a, io, opts, out);
    return true;
}

pub fn run(a: Allocator, io: Io, opts: kld.Options, out: *kld.Out) !void {
    if (opts.command != .capture or opts.tokens != 1 or !opts.no_template or opts.hidden_out.len != 0 or opts.imatrix_out.len != 0 or opts.imatrix_windows != 0)
        return error.InvalidCalibrationOptions;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const temp = arena.allocator();
    const prompts = try promptsFor(temp, io, opts);
    var load = opts;
    load.mtp = opts.mtp orelse false;
    if (!opts.kv_quant_given) load.kv_quant_config = @import("../trunk.zig").KVQuantConfig.engine_default;
    load.resident_calibration = true;
    const loaded = try kld.loadModel(io, a, load);
    defer loaded.deinit();
    const m = try fwd_call.of(&loaded.xfm);
    const c = fwd_call.modelConfig(m);
    if (fwd_call.modelHasStream(m)) return error.CaptureNeedsResidentExperts;
    if (fwd_call.modelMtpEnabled(m) != load.mtp.?) return error.MtpHeadMissing;
    const max_pos = if (opts.ctx_size == 0) c.max_pos else @min(opts.ctx_size, c.max_pos);
    const inputs = try encodeInputs(temp, prompts, &loaded.tok, c.vocab_size, max_pos);
    const chunk = kld.promptChunk(&loaded.config);
    if (chunk == 0) return error.InvalidMistral5Input;
    const lora_digest: ?u64 = if (loaded.config.lora.billedActive()) loaded.config.lora.digest else null;
    const key = try sourceKey(temp, io, opts.model_dir, util.inputsSha(prompts, inputs), chunk, lora_digest);
    const path = try std.fs.path.join(temp, &.{ opts.out_dir, "calib" });
    var dir = try Io.Dir.cwd().createDirPathOpen(io, path, .{ .open_options = .{ .iterate = true } });
    defer dir.close(io);
    const batch = if (opts.batch_windows == 0) 16 else opts.batch_windows;
    try fwd_call.calibRunLoaded(a, io, m, dir, path, opts.model_dir, &key, inputs, chunk, batch, opts.pause_file, !opts.no_head_rows, out);
}

pub fn testCaptureOptions() !void {
    const opts = try kld.parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--layer-major", "--tokens", "2", "--max-windows", "3", "--no-template" });
    try std.testing.expectEqual(3, opts.limit);
    var out: kld.Out = .{ .silent = true };
    try expectError(error.InvalidCalibrationOptions, run(std.testing.allocator, std.testing.io, opts, &out));
}
