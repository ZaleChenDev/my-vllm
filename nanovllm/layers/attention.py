import torch
from torch import nn

def attention_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    tq = q.size(-2)
    tk = k.size(-2)

    if not 0< tq <= tk or k.shape != v.shape:
        raise ValueError("检查 Q、K、V 的长度和形状")

    head_dim = q.size(-1)

    scale = head_dim ** -0.5

    scores = (q @ k.transpose(-2, -1)) * scale

    future = torch.ones(
        tq,
        tk,
        dtype=torch.bool,
        device=q.device,
    )

    future = future.triu(
        diagonal = tk - tq + 1,
    )

    scores = scores.masked_fill(
        future,
        float("-inf"),
    )

    weights = torch.softmax(
        scores.float(),
        dim=-1,
    ).to(v.dtype)

    output = weights @ v

    return output

class Attention(nn.Module):

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:

        num_heads = q.size(1)

        num_kv_heads = k.size(1)

        if (
            num_kv_heads == 0
            or num_heads % num_kv_heads != 0
        ):
            raise ValueError(
                "Q 头数必须能被 KV 头数整除"
            )

        groups = num_heads // num_kv_heads

        if groups > 1 :
            k = k.repeat_interleave(
                groups,
                dim=1,
            )

            v = v.repeat_interleave(
                groups,
                dim=1,
            )

        q = q.transpose(0, 1)

        k = k.transpose(0, 1)

        v = v.transpose(0, 1)

        output = attention_core(
            q,
            k,
            v,
        )

        output = output.transpose(0, 1)

        return output.contiguous()
