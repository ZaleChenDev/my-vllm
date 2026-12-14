from pathlib import Path
from nanovllm.config import Config

repo=(
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B"
)

revision = (repo / "refs/main").read_text().strip()

model = str(repo / "snapshots" / revision)

print("模型路径", model)

config = Config(model=model)
print(config)

print("最大请求数量", config.max_num_seqs)

print("最大上下文长度", config.max_model_len)

print("GPU 显存利用率", config.gpu_memory_utilization)

print("缓存块大小", config.kvcache_block_size)

print("模型隐藏层维度", config.hf_config.hidden_size)

print("模型层数", config.hf_config.num_hidden_layers)

print("EOS", config.eos)

print("缓存块数量", config.num_kvcache_blocks)

config_a = Config(
    model=model,
    max_model_len=2048,
)

config_b = Config(
    model=model,
    max_model_len=50000,
)

print("配置 A", config_a.max_model_len)

print("配置 B", config_b.max_model_len)

assert config_a.max_model_len == 2048

assert config_b.max_model_len == 40960

try:
    config = Config(
        model=model,
        kvcache_block_size=128,
    )
except ValueError as e:
    print(e)

try:
    config = Config(
        model=model,
        gpu_memory_utilization=1.5,
    )
except ValueError as e:
    print(e)

try:
    config = Config(
        model=model,
        tensor_parallel_size=0,
    )
except ValueError as e:
    print(e)


try:
    config = Config(
        model=model,
        max_num_seqs=-10,
    )
except ValueError as e:
    print(e)

config = Config(model=model)

hf = config.hf_config

num_layers = hf.num_hidden_layers

num_kv_heads = hf.num_key_value_heads

head_dim = hf.head_dim

dtype_bytes = 2

token_bytes =(
    2
    * num_layers
    * num_kv_heads
    * head_dim
    * dtype_bytes
)

block_bytes =(
    token_bytes
    * config.kvcache_block_size
)

print("每个 Token 的 KV Cache", token_bytes / 1024, "KiB")

print("每个 Block 的 KV Cache", block_bytes / 1024**2, "MiB")