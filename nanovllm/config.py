from dataclasses import dataclass, field
from pathlib import Path

from transformers import AutoConfig,PretrainedConfig

@dataclass(slots=True)
class Config:
    model:str

    max_num_batched_tokens:int=16384
    max_num_seqs:int=512
    max_model_len:int=4096

    gpu_memory_utilization:float=0.9
    tensor_parallel_size:int=1
    enforce_eager:bool=False

    kvcache_block_size:int=256

    hf_config:PretrainedConfig=field(
        init=False,
        repr=False,
    )

    eos:int=field(default=-1,init=False)

    num_kvcache_blocks:int=field(
        default=-1,
        init=False,
    )

    def __post_init__(self):
        path = Path(self.model).expanduser()

        if not (path/"config.json").is_file():
            raise FileNotFoundError(path / "config.json")

        self.model = str(path)

        if min(
            self.max_num_seqs,
            self.max_num_batched_tokens,
            self.max_model_len,
        )<=0:
            raise ValueError("请求数和 Token 上限必须为正数")

        if not 0< self.gpu_memory_utilization <=1:
            raise ValueError("显存利用率必须在 (0, 1] 内")

        if not 1<=self.tensor_parallel_size <= 8:
            raise ValueError("张量并行度必须在 1 到 8 之间")

        if (
            self.kvcache_block_size <= 0
            or self.kvcache_block_size % 256 != 0
        ):
            raise ValueError("缓存块大小必须是 256 的正整数倍")

        self.hf_config = AutoConfig.from_pretrained(
            self.model,
            local_files_only=True,
        )

        self.max_model_len = min(
            self.max_model_len,
            self.hf_config.max_position_embeddings,
        )

    @property
    def kv_cache_bytes_per_token(self):
        return(
            2
            *self.hf_config.num_hidden_layers
            *self.hf_config.num_key_value_heads
            *self.hf_config.head_dim
            *2
        )

    @property
    def kv_cache_bytes_per_block(self):
        return (
            self.kv_cache_bytes_per_token
            *self.kvcache_block_size
        )


