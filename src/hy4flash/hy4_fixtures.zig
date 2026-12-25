//! Hy4.1-Flash's committed configs, zero-MLX, for its own tests and the shared ones (`arch_config.fixtureConfig`),
//! reached through its chat face.

/// The checkpoint's `config.json`.
pub const config = @embedFile("fixtures/hy_v4_flash.json");

/// The release's `chat_template.jinja`.
pub const template = @embedFile("fixtures/hy4_chat_template.jinja");
