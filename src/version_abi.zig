//! Zero-import ABI leaf for build-time version metadata (`version`, `git_describe`, `git_sha`)
//! so `-Dunits=true` compilation units (`host.o`, `server_api.o`, etc.) NEVER `@import("version_options")`.
//!
//! Under `-Dunits=true` (when `!builtin.is_test` and `build_options.units`), callers read version
//! metadata at runtime through the hidden C-ABI symbol `sushi_link_version_info` exported by each
//! thin link root (`src/exe.zig`, `src/engine_dylib_root.zig`, `src/bento_main.zig`).
//! Under `-Dunits=false` and in all test binaries (`builtin.is_test`), callers read
//! `@import("version_options")` directly.
const builtin = @import("builtin");

pub const Info = extern struct {
    version_ptr: [*]const u8,
    version_len: usize,
    git_describe_ptr: [*]const u8,
    git_describe_len: usize,
    git_sha_ptr: [*]const u8,
    git_sha_len: usize,

    pub fn version(self: Info) []const u8 {
        return self.version_ptr[0..self.version_len];
    }

    pub fn gitDescribe(self: Info) []const u8 {
        return self.git_describe_ptr[0..self.git_describe_len];
    }

    pub fn gitSha(self: Info) []const u8 {
        return self.git_sha_ptr[0..self.git_sha_len];
    }
};

const use_extern: bool = blk: {
    if (builtin.is_test) break :blk false;
    const bo = @import("build_options");
    break :blk @hasDecl(bo, "units") and bo.units;
};

extern fn sushi_link_version_info(out: *Info) callconv(.c) void;

pub fn info() Info {
    if (comptime use_extern) {
        var out: Info = undefined;
        sushi_link_version_info(&out);
        return out;
    } else {
        const vo = @import("version_options");
        return .{
            .version_ptr = vo.version.ptr,
            .version_len = vo.version.len,
            .git_describe_ptr = vo.git_describe.ptr,
            .git_describe_len = vo.git_describe.len,
            .git_sha_ptr = vo.git_sha.ptr,
            .git_sha_len = vo.git_sha.len,
        };
    }
}

pub fn current() []const u8 {
    return info().version();
}

pub fn gitDescribe() []const u8 {
    return info().gitDescribe();
}

pub fn gitSha() []const u8 {
    return info().gitSha();
}

/// Exports the hidden C-ABI `sushi_link_version_info` provider from a `-Dunits=true` link root.
pub fn exportProvider(comptime vo: type) void {
    const Impl = struct {
        fn get(out: *Info) callconv(.c) void {
            out.* = .{
                .version_ptr = vo.version.ptr,
                .version_len = vo.version.len,
                .git_describe_ptr = vo.git_describe.ptr,
                .git_describe_len = vo.git_describe.len,
                .git_sha_ptr = vo.git_sha.ptr,
                .git_sha_len = vo.git_sha.len,
            };
        }
    };
    comptime {
        @export(&Impl.get, .{ .name = "sushi_link_version_info", .visibility = .hidden });
    }
}
