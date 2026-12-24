// Host-tier test root (MLX-free): text, tokenizer, templates, chat, reply, and tool parsing.
// Run with: zig build test-host (or zig build test -Dtest-step=test-host-text)
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const tokenizer = @import("text/tokenizer.zig");
pub const arch_registry_test = @import("arch/chat_registry.zig");
pub const engram_backend = @import("engram_backend.zig");
pub const text_chat_backend = @import("text_chat_backend.zig");
pub const kv_cache_io_backend = @import("kv_cache_io_backend.zig");
pub const expert_io_tp_backend = @import("expert_io_tp_backend.zig");

comptime {
    @import("engine_digest_root.zig").exportAlways("");
    @import("arch/chat_registry.zig").exportChatAlways();
    _ = @import("test_note.zig");
}

test {
    _ = @import("chat_test.zig");
    _ = @import("reply_tags.zig");
    _ = @import("tool_syntax.zig");
    _ = @import("tool_schema.zig");
    _ = @import("tool_calls_test.zig");
    _ = @import("tool_calls/json_repair.zig");
    _ = @import("think_tags_test.zig");
    _ = @import("tool_reading.zig");
    _ = @import("reply.zig");
    _ = @import("reply_stream.zig");
    _ = @import("tool_progress.zig");
    _ = @import("format_corpus_test.zig");
    _ = @import("template_oracle_test.zig");
    _ = @import("template/template.zig");
    _ = @import("template/lexer.zig");
    _ = @import("template/parser.zig");
    _ = @import("template/value.zig");
    _ = @import("template/tojson.zig");
    _ = @import("template/builtins.zig");
    _ = @import("template/render.zig");
    _ = @import("template/ast.zig");
    _ = @import("template/facts.zig");
    _ = @import("tool_traffic_replay_test.zig");
    _ = @import("text/tokenize_cache.zig");
    _ = @import("text/segment_cache.zig");
    _ = @import("text/prompt_tok_cache.zig");
    _ = @import("text/prompt_tok_cache_test.zig");
    _ = @import("effort.zig");
    _ = @import("reasoning_protocol.zig");
    _ = @import("stop_sequences.zig");
    _ = @import("text/decode_constraints.zig");
    _ = @import("text/json_schema.zig");
    _ = @import("text/json_grammar.zig");
    _ = @import("text/token_mask.zig");
    _ = @import("text/regex.zig");
    _ = @import("text/tokenizer_test.zig");
    _ = @import("text/tokenizer_nfc.zig");
    _ = @import("text/tokenizer_deepseek.zig");
    _ = @import("text/tokenizer_o200k.zig");
    _ = @import("text/tokenizer_tekken.zig");
    _ = @import("text/pretok_json.zig");
    _ = @import("text/utf8_seq.zig");
    _ = @import("text/script_ban.zig");
    _ = @import("text/json_text.zig");
    _ = @import("text/row_grammar.zig");
    if (comptime @hasField(@import("arch/meta.zig").Tag, "glimmer")) { _ = @import("glimmer/glimmer_chat.zig"); } // arch:glimmer
}
