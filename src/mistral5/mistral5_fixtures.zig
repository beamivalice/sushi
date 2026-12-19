//! Text and vision geometry from NemoChonk Nano-95B and Flash-422B params.json, and the chat oracle cases.
pub const config =
    \\{
    \\"dim": 3072,
    \\"n_layers": 72,
    \\"head_dim": 256,
    \\"hidden_dim": 12288,
    \\"n_heads": 16,
    \\"n_kv_heads": 1,
    \\"norm_eps": 1e-05,
    \\"vocab_size": 262144,
    \\"max_position_embeddings": 1048576,
    \\"nope": "nope",
    \\"dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "match_nope": true, "ssmax_scaling": false, "norm_eps": 1e-06, "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off", "fp8_indexer": true, "fp8_kv_cache": true},
    \\"moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1, "first_k_dense_replace": 0, "num_experts": 512, "num_experts_per_tok": 10, "num_expert_groups": 1, "num_expert_groups_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768, "expert_latent_rms_norm": true, "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": true, "router_bias_space": "score"},
    \\"vision_encoder": {"image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13, "intermediate_size": 6144, "num_hidden_layers": 30, "num_attention_heads": 16, "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": 2048, "num_channels": 3, "image_size": 1540, "max_image_size": 1540, "patch_size": 14, "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": true, "adapter_bias": false, "projector_gelu_tanh_approximate": true},
    \\"mtp": {"n_layers": 1, "depth": 3, "ragged_attention": null, "target_activation_layers": "-1", "norm_strategy": "megatron", "dspark": null, "is_moe": true, "nope": "nope", "shortcut_moe": true, "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "match_nope": true, "ssmax_scaling": false, "norm_eps": 1e-06, "sharing": null, "fp8_indexer": true, "fp8_kv_cache": false}},
    \\"hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    \\"layer_naming_convention": "megatron",
    \\"ffn_type": "squared_relu",
    \\"squared_relu_tanh_clamp_scale": 16.0,
    \\"unemb_logits_in_fp32": true,
    \\"gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": null}, "num_householder": 3},
    \\"residual": {"residual_discount": null, "wide_residual": {"num_residuals": 3, "wide_embedding": false, "write_init_scale": 0.01, "retention": {"init": 0.999, "max_forget": 0.1}}},
    \\"quantization": {"qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3", "qdynamic_act": true, "qscheme_weight": "BLOCK", "use_ue8m0_for_qscales": true, "block_size_out": 1, "block_size_in": 32, "quantize_kv_a": false, "qformat_act": "fp8_e4m3", "quantize_attn_projections": true, "quantize_indexer_q_projection": true}
    \\}
;

pub const flash_config =
    \\{
    \\"dim": 5632,
    \\"n_layers": 92,
    \\"head_dim": 256,
    \\"hidden_dim": 22528,
    \\"n_heads": 32,
    \\"n_kv_heads": 1,
    \\"norm_eps": 1e-05,
    \\"vocab_size": 262144,
    \\"max_position_embeddings": 1048576,
    \\"nope": "nope",
    \\"dsa": {"topk": 2048, "n_heads": 8, "head_dim": 128, "rope_head_dim": 0, "match_nope": true, "ssmax_scaling": false, "norm_eps": 1e-06, "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off", "fp8_indexer": true, "fp8_kv_cache": true},
    \\"moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1, "first_k_dense_replace": 0, "num_experts": 512, "num_experts_per_tok": 10, "num_expert_groups": 1, "num_expert_groups_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": 7168, "num_shared_experts": 1, "expert_latent_dim": 1536, "expert_latent_rms_norm": true, "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": true, "router_bias_space": "logit"},
    \\"vision_encoder": {"image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13, "intermediate_size": 6144, "num_hidden_layers": 30, "num_attention_heads": 16, "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": 2048, "num_channels": 3, "image_size": 1540, "max_image_size": 1540, "patch_size": 14, "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": true, "adapter_bias": false, "projector_gelu_tanh_approximate": true},
    \\"mtp": {"n_layers": 1, "depth": 3, "ragged_attention": null, "target_activation_layers": "-1", "norm_strategy": "megatron", "dspark": null, "is_moe": true, "nope": "nope", "dsa": {"topk": 2048, "n_heads": 8, "head_dim": 128, "rope_head_dim": 0, "match_nope": true, "ssmax_scaling": false, "norm_eps": 1e-06, "sharing": null, "fp8_indexer": true, "fp8_kv_cache": false}},
    \\"hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
    \\"layer_naming_convention": "megatron",
    \\"ffn_type": "squared_relu",
    \\"squared_relu_tanh_clamp_scale": 16.0,
    \\"unemb_logits_in_fp32": true,
    \\"gdp": {"n_qk_heads": 40, "n_v_heads": 40, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": -20.0}, "num_householder": 3},
    \\"residual": {"residual_discount": null, "wide_residual": {"num_residuals": 3, "wide_embedding": false, "write_init_scale": 0.01, "retention": {"init": 0.999, "max_forget": 0.1}}}
    \\}
;

/// mistral_common's renders of request-shaped conversations (`tests/dump_mistral5_template.py`).
pub const template_cases = @embedFile("fixtures/mistral5_template_cases.json");
