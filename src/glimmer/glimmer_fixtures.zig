//! Text and vision geometry from Muse-Glimmer-1.5-30B config.json, plus committed o200k and Jinja2 oracle cases.
pub const config =
    \\{
    \\"architectures": ["MuseGlimmerForConditionalGeneration"],
    \\"model_type": "muse_glimmer",
    \\"image_token_id": 200092,
    \\"video_token_id": 200091,
    \\"text_config": {
    \\"model_type": "muse_glimmer_text",
    \\"hidden_size": 6656,
    \\"intermediate_size": 19968,
    \\"num_hidden_layers": 52,
    \\"num_attention_heads": 32,
    \\"num_key_value_heads": 2,
    \\"head_dim": 128,
    \\"vocab_size": 202048,
    \\"max_position_embeddings": 1048576,
    \\"sliding_window": 2048,
    \\"rms_norm_eps": 1e-05,
    \\"post_norm_eps": 1e-08,
    \\"qk_scale_factor": 3.87,
    \\"output_multiplier": 0.19611613513818404,
    \\"final_logit_softcapping": 20.0,
    \\"bos_token_id": 200000,
    \\"eos_token_id": 200001,
    \\"pad_token_id": 200018,
    \\"tie_word_embeddings": false
    \\}
    \\}
;

/// Release `chat_template.jinja` shipped with Muse-Glimmer-1.5-30B.
pub const chat_template = @embedFile("fixtures/chat_template.jinja");

/// HF `AutoTokenizer` o200k pre-tokenization and token-ID differential vectors (35 cases).
pub const o200k_cases = @embedFile("fixtures/glimmer_o200k_cases.json");

/// Python `jinja2` / HF `apply_chat_template` byte-exact differential vectors (10 cases).
pub const template_cases = @embedFile("fixtures/glimmer_template_cases.json");
