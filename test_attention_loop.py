import torch

from nanovllm.layers.attention import (
    Attention,
    attention_core,
)


def gqa_loop(q, k, v):

    num_heads = q.size(1)

    num_kv_heads = k.size(1)

    groups = num_heads // num_kv_heads

    outputs = []

    for h in range(num_heads):

        kv_h = h // groups

        q_head = q[:, h, :]

        k_head = k[:, kv_h, :]

        v_head = v[:, kv_h, :]

        print(
            f"Q Head {h}, "
            f"KV Head {kv_h}, "
            f"Q Shape {q_head.shape}, "
            f"K Shape {k_head.shape}"
        )

        output = attention_core(
            q_head,
            k_head,
            v_head,
        )

        outputs.append(output)

    return torch.stack(
        outputs,
        dim=1,
    )


torch.manual_seed(42)

q = torch.randn(12, 16, 64)

k = torch.randn(12, 4, 64)

v = torch.randn(12, 4, 64)


attention = Attention()

output_loop = gqa_loop(q, k, v)

output_parallel = attention(q, k, v)


print("循环版本")
print(output_loop.shape)

print("批量矩阵乘法版本")
print(output_parallel.shape)


torch.testing.assert_close(
    output_loop,
    output_parallel,
)

print("两种实现结果一致")