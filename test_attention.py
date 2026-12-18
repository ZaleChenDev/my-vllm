import torch

from nanovllm.layers.attention import attention_core

q = torch.tensor([
    [1., 0.],
    [0., 1.],
    [1., 2.],
])

k = torch.tensor([
    [1., 0.],
    [0., 2.],
    [1., -1.],
])

v = torch.tensor([
    [1., 2.],
    [3., 4.],
    [5., 6.],
])

output = attention_core(q,k,v)

print("Attention Output")
print(output)

expected = torch.tensor([
    [1.0000, 2.0000],
    [2.6089, 3.6089],
    [2.8421, 3.8421],
])


torch.testing.assert_close(
    output,
    expected,
    atol=1e-4,
    rtol=0,
)

assert output.shape == (3, 2)

print("单头 Attention 测试通过")

v_changed = v.clone()

v_changed[2] = torch.tensor([
    10000.,
    20000.,
])

output_changed = attention_core(
    q,
    k,
    v_changed,
)

print("修改前")
print(output)

print("修改后")
print(output_changed)

torch.testing.assert_close(
    output[:2],
    output_changed[:2],
)

print("Causal Mask 测试通过")

q_decode = q[-1:]

print(q_decode.shape)
print(k.shape)
print(v.shape)

decode_output = attention_core(
    q_decode,
    k,
    v,
)

print(decode_output)

torch.testing.assert_close(
    decode_output,
    output[-1:],
)

print("Decode 测试通过")

import torch.nn.functional as F
from nanovllm.layers.attention import Attention

torch.manual_seed(42)
attention = Attention()

for num_kv_heads in [4,2,1]:
    num_tokens = 5
    num_heads = 4
    head_dim = 8

    q = torch.randn(
        num_tokens,
        num_heads,
        head_dim,
    )

    k = torch.randn(
        num_tokens,
        num_kv_heads,
        head_dim,
    )

    v = torch.randn(
        num_tokens,
        num_kv_heads,
        head_dim,
    )

    output = attention(q, k, v)

    expected = F.scaled_dot_product_attention(
        q.transpose(0,1).unsqueeze(0),
        k.transpose(0,1).unsqueeze(0),
        v.transpose(0,1).unsqueeze(0),
        is_causal=True,
        enable_gqa = (num_kv_heads != num_heads),
    )

    expected = expected[0].transpose(0,1)

    torch.testing.assert_close(
        output,
        expected,
    )

    assert output.shape == (
        num_tokens,
        num_heads,
        head_dim,
    )

    print(
        f"Q Heads = {num_heads}, "
        f"KV Heads = {num_kv_heads}, "
        f"测试通过"
    )

    decode_output= attention(
        q[-1:],
        k,
        v,
    )

    torch.testing.assert_close(
        decode_output,
        output[-1:],
    )

    print("单 Token Decode 测试通过")

    chunk_output = attention(
        q[-2:],
        k,
        v,
    )

    torch.testing.assert_close(
        chunk_output,
        output[-2:],
    )

    print("多 Token 增量计算测试通过")
