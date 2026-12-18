from pathlib import Path

import torch
import torch.nn.functional as F

from safetensors import safe_open

from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3RotaryEmbedding,
)

from nanovllm.config import Config
from nanovllm.layers.linear import Linear
from nanovllm.layers.attention import Attention

repo = (
    Path.home()
    / ".cache/huggingface/hub"
    / "models--Qwen--Qwen3-0.6B"
)

model = (
    repo
    / "snapshots"
    / (repo / "refs/main").read_text().strip()
)

config = Config(
    model=str(model),
)

hf_config = config.hf_config

hf_config._attn_implementation = "eager"

reference = Qwen3Attention(
    hf_config,
    layer_idx= 0,
).float().eval()

token_ids = torch.tensor([
    10,
    20,
    30,
    40,
    50,
])

num_tokens = len(token_ids)

with safe_open(
    str(model / "model.safetensors"),
    framework="pt",
    device="cpu",
) as f:

    embedding_weight = f.get_tensor(
        "model.embed_tokens.weight"
    )

    x = embedding_weight.index_select(
        0,
        token_ids,
    ).float()

    input_norm_weight = f.get_tensor(
        "model.layers.0.input_layernorm.weight"
    ).float()

    state = {
        name: f.get_tensor(
            "model.layers.0.self_attn." + name
        ).float()
        for name in reference.state_dict()
    }

reference.load_state_dict(state)

for name, weight in state.items():
    print(name, weight.shape)

def rms_norm(x, weight):

    return F.rms_norm(
        x,
        (x.size(-1),),
        weight,
        hf_config.rms_norm_eps,
    )

def rotate(x,cos,sin):

    a,b = x.chunk(
        2,
        dim=-1,
    )

    rotated = torch.cat(
        [-b,a],
        dim=-1,
    )

    return (
        x*cos[0,:,None,:]
        + rotated*sin[0,:,None,:]
    )

with torch.no_grad():
    x = rms_norm(
        x,
        input_norm_weight,
    )

    positions = torch.arange(
        num_tokens,
    )[None,:]

    rotary_emb = Qwen3RotaryEmbedding(
        hf_config,
    )

    cos, sin = rotary_emb(
        x[None],
        positions,
    )

    mask = torch.full(
        (num_tokens, num_tokens),
        float("-inf"),
    ).triu(1)

    expected, _ = reference(
        x[None],
        position_embeddings=(cos, sin),
        attention_mask=mask[None, None],
    )

    num_heads = hf_config.num_attention_heads

    num_kv_heads = hf_config.num_key_value_heads

    head_dim = hf_config.head_dim

    q_size = num_heads * head_dim

    kv_size = num_kv_heads * head_dim

    sizes = (
        q_size,
        kv_size,
        kv_size,
    )

    qkv_proj = Linear(
        hf_config.hidden_size,
        sum(sizes),
    )

    qkv_weight = torch.cat(
        [
            state["q_proj.weight"],
            state["k_proj.weight"],
            state["v_proj.weight"],
        ],
        dim=0,
    )

    qkv_proj.weight.copy_(
        qkv_weight,
    )

    qkv = qkv_proj(x)

    print("QKV Shape", qkv.shape)

    q,k,v = qkv.split(
        sizes,
        dim=-1,
    )

    q = q.view(
        num_tokens,
        num_heads,
        head_dim,
    )

    k = k.view(
        num_tokens,
        num_kv_heads,
        head_dim,
    )

    v = v.view(
        num_tokens,
        num_kv_heads,
        head_dim,
    )

    q = rms_norm(
        q,
        state["q_norm.weight"],
    )

    k = rms_norm(
        k,
        state["k_norm.weight"],
    )

    q = rotate(q, cos, sin)

    k = rotate(k, cos, sin)


    print("Q Shape", q.shape)
    print("K Shape", k.shape)
    print("V Shape", v.shape)

    attention = Attention()

    output = attention(
        q,
        k,
        v,
    )

    print(
        "Attention Shape",
        output.shape,
    )

    output = output.flatten(1)

    print(
        "Flatten Shape",
        output.shape,
    )

    output = (
        output
        @ state["o_proj.weight"].T
    )

    print(
        "Output Shape",
        output.shape,
    )

    max_error = (
        output - expected[0]
    ).abs().max().item()

    print(
        "最大绝对误差",
        max_error,
    )

    torch.testing.assert_close(
        output,
        expected[0],
        atol=1e-4,
        rtol=1e-4,
    )

    print("真实 Qwen3 Attention 测试通过")