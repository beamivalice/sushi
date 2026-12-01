//! Committed Step-5-Preview reference fixtures (strictly MLX-free).
pub const config = @embedFile("fixtures/step5_vl.json");
pub const chat_template = @embedFile("fixtures/step5_chat_template.jinja");
pub const pre_tokenizer = @embedFile("fixtures/step5_pre_tokenizer.json");
pub const template_cases = @embedFile("fixtures/step5_template_cases.json");
pub const tensors = @embedFile("fixtures/step5_tensors.txt");
