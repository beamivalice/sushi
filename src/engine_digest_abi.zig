//! Link-root ABI for build-time `engine_digest` and `git_sha` so shared engine, cooler,
//! and architecture `.o` units NEVER `@import("engine_digest")` or `version_options` directly.
//!
//! Link roots (`main.zig`, `tool_root.zig`, `bento_main.zig`, `engine_dylib.zig`,
//! `ubench_main.zig`, and `tests*.zig`) emit the C-ABI provider symbols via
//! `engine_digest_root.zig` (`exportProvider`).
const std = @import("std");

extern fn sushi_engine_digest_all(out_len: *usize) [*]const u8;
extern fn sushi_engine_digest_arch(name_ptr: [*]const u8, name_len: usize, out_len: *usize) [*]const u8;
extern fn sushi_engine_plan_digest(name_ptr: [*]const u8, name_len: usize, out_len: *usize) ?[*]const u8;
extern fn sushi_engine_digest_arch_count() usize;
extern fn sushi_engine_digest_arch_name(idx: usize, out_len: *usize) [*]const u8;
extern fn sushi_build_git_sha(out_len: *usize) [*]const u8;

pub fn all() []const u8 {
    var len: usize = 0;
    return sushi_engine_digest_all(&len)[0..len];
}

pub fn forArch(arch_name: ?[]const u8) []const u8 {
    const name = arch_name orelse return all();
    var len: usize = 0;
    return sushi_engine_digest_arch(name.ptr, name.len, &len)[0..len];
}

pub fn planForArch(arch_name: []const u8) ?[]const u8 {
    var len: usize = 0;
    const ptr = sushi_engine_plan_digest(arch_name.ptr, arch_name.len, &len) orelse return null;
    return ptr[0..len];
}

pub fn archCount() usize {
    return sushi_engine_digest_arch_count();
}

pub fn archName(idx: usize) []const u8 {
    var len: usize = 0;
    return sushi_engine_digest_arch_name(idx, &len)[0..len];
}

pub fn gitSha() []const u8 {
    var len: usize = 0;
    return sushi_build_git_sha(&len)[0..len];
}

/// Emits the C-ABI `sushi_engine_digest_*` and `sushi_build_git_sha` symbols from a link root's
/// `engine_digest` options module and `git_sha` string.
pub fn exportProvider(comptime ed: type, comptime git_sha: []const u8) void {
    const Impl = struct {
        fn allFn(out_len: *usize) callconv(.c) [*]const u8 {
            out_len.* = ed.all.len;
            return ed.all.ptr;
        }

        fn archFn(name_ptr: [*]const u8, name_len: usize, out_len: *usize) callconv(.c) [*]const u8 {
            const name = name_ptr[0..name_len];
            for (ed.arch_names, ed.arch_digests) |n, d| {
                if (std.mem.eql(u8, n, name)) {
                    out_len.* = d.len;
                    return d.ptr;
                }
            }
            out_len.* = ed.all.len;
            return ed.all.ptr;
        }

        fn planFn(name_ptr: [*]const u8, name_len: usize, out_len: *usize) callconv(.c) ?[*]const u8 {
            const name = name_ptr[0..name_len];
            for (ed.arch_names, ed.plan_digests) |n, d| {
                if (std.mem.eql(u8, n, name)) {
                    out_len.* = d.len;
                    return d.ptr;
                }
            }
            out_len.* = 0;
            return null;
        }

        fn archCountFn() callconv(.c) usize {
            return ed.arch_names.len;
        }

        fn archNameFn(idx: usize, out_len: *usize) callconv(.c) [*]const u8 {
            if (idx >= ed.arch_names.len) {
                out_len.* = 0;
                return "";
            }
            const n = ed.arch_names[idx];
            out_len.* = n.len;
            return n.ptr;
        }

        fn gitShaFn(out_len: *usize) callconv(.c) [*]const u8 {
            out_len.* = git_sha.len;
            return git_sha.ptr;
        }
    };

    comptime {
        @export(&Impl.allFn, .{ .name = "sushi_engine_digest_all", .visibility = .hidden });
        @export(&Impl.archFn, .{ .name = "sushi_engine_digest_arch", .visibility = .hidden });
        @export(&Impl.planFn, .{ .name = "sushi_engine_plan_digest", .visibility = .hidden });
        @export(&Impl.archCountFn, .{ .name = "sushi_engine_digest_arch_count", .visibility = .hidden });
        @export(&Impl.archNameFn, .{ .name = "sushi_engine_digest_arch_name", .visibility = .hidden });
        @export(&Impl.gitShaFn, .{ .name = "sushi_build_git_sha", .visibility = .hidden });
    }
}
