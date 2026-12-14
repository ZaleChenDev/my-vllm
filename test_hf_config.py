from transformers import AutoConfig

hf_config = AutoConfig.from_pretrained(
    "Qwen/Qwen3-0.6B",
    local_files_only=True,
)

print(type(hf_config))

print("模型类型",hf_config.model_type)

print("隐藏层大小",hf_config.hidden_size)

print("中间层维度", hf_config.intermediate_size)

print("Transformer 层数", hf_config.num_hidden_layers)

print("Query 头数量", hf_config.num_attention_heads)

print("KV 头数量", hf_config.num_key_value_heads)

print("每个头的维度", hf_config.head_dim)

print("最大位置长度", hf_config.max_position_embeddings)

print("词表大小", hf_config.vocab_size)

print("EOS Token ID", hf_config.eos_token_id)