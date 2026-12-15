from pathlib import Path
from safetensors import safe_open

repo= (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B"
)

revision = (repo / "refs/main").read_text().strip()

model_path = repo / "snapshots" / revision

weight_path = model_path / "model.safetensors"

with safe_open(
    str(weight_path),
    framework="pt",
    device="cpu",
) as f:

    embedding = f.get_slice(
        "model.embed_tokens.weight"
    )

    q_proj = f.get_slice(
        "model.layers.0.self_attn.q_proj.weight"
    )

    print("Embedding 权重形状")

    print(embedding.get_shape())

    print("Q 投影权重形状")

    print(q_proj.get_shape())

    print("Token ID 1 的前五个数值")

    print(embedding[1:2, :5].float())

