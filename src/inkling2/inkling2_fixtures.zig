//! Committed Inkling-2 reference fixtures (strictly MLX-free).
/// `thinkingmachines/Inkling-2-Small` `config.json`, as published.
pub const config = @embedFile("fixtures/inkling2_small.json");
/// `thinkingmachines/Inkling-2-Mini` `config.json`, as published.
pub const config_mini = @embedFile("fixtures/inkling2_mini.json");
/// The release's `chat_template.jinja`, as published.
pub const chat_template = @embedFile("fixtures/inkling2_chat_template.jinja");
/// The release's `tokenizer.json` `pre_tokenizer`, as published (o200k).
pub const pre_tokenizer = @embedFile("fixtures/inkling2_pre_tokenizer.json");
