//! Pure-CPU Text, Template, Tokenizer, Grammar, Tool-Call, and Chat compilation unit
//! (`text_chat.o`) under `-Dunits=true`.
//!
//! Compiles in parallel with all other units and imports ZERO `tensor.zig`, Metal,
//! Cooler, or GPU code. Owns:
//!   - `src/text/{tokenizer*,json_grammar,json_schema,token_mask,tokenize_cache,prompt_tok_cache,segment_cache,decode_constraints,row_grammar,script_ban,regex}.zig`
//!   - `src/template/*`
//!   - `src/chat.zig`, `src/reply*.zig`, `src/think_tags.zig`, `src/tool_*.zig`, `src/tool_calls/*`,
//!     `src/stop_sequences.zig`, `src/reasoning_protocol.zig`
//!   - `src/arch/chat_registry.zig` + `src/<arch>/<arch>_chat.zig` (`sushi_arch_chat_vtable_<arch>`)
//!   - All `.text_chat`-owned `Shared` / `SharedThreadLocal` cells (`sushi_text_chat_keep_shared`).
pub const sushi_unit = .text_chat;

const std = @import("std");
pub const std_options: std.Options = .{ .allow_stack_tracing = true };
extern fn sushi_unit_panic(msg_ptr: [*]const u8, msg_len: usize, first_trace_addr: usize, has_addr: bool) callconv(.c) noreturn;
fn unitPanic(msg: []const u8, first_trace_addr: ?usize) noreturn {
    @branchHint(.cold);
    sushi_unit_panic(msg.ptr, msg.len, first_trace_addr orelse @returnAddress(), true);
}
pub const panic = std.debug.FullPanic(unitPanic);

pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const text_chat_backend = @import("text_chat_backend.zig");
pub const kv_cache_io_backend = struct {};
pub const expert_io_tp_backend = struct {};
pub const arch_registry_test = struct {};

const shared_cell = @import("shared_cell.zig");
const arch_chat_vtable = @import("arch/chat_vtable.zig");
const arch_chat_registry = @import("arch/chat_registry.zig");
const chat_mod = @import("chat.zig");
const effort_mod = @import("effort.zig");
const reply_tags = @import("reply_tags.zig");
const tool_calls_mod = @import("tool_calls.zig");
const reply_mod = @import("reply.zig");

const text_chat_cells = .{
    arch_chat_vtable.table_cell,
    chat_mod.state_cell,
    chat_mod.refusal_tls,
    effort_mod.state_cell,
    reply_tags.work_tls,
    tool_calls_mod.tls_cell,
    reply_mod.autocorrect_cell,
};

fn keepShared() callconv(.c) void {
    shared_cell.keepAll(text_chat_cells);
    arch_chat_vtable.keepRegisterRaw();
}

comptime {
    shared_cell.validateRegistry(text_chat_cells);
    for (text_chat_cells) |Cell| {
        _ = &Cell.keep;
    }
    @export(&keepShared, .{ .name = "sushi_text_chat_keep_shared", .visibility = .hidden });
    arch_chat_registry.exportChatVtables();
    @import("text_chat_exports.zig").exportAll();
}
