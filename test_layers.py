import torch
from torch import nn

from nanovllm.layers.linear import Linear
from nanovllm.layers.embed_head import Embedding

ids = torch.tensor([1,2,1])

table = torch.tensor([
    [0., 0., 0.],
    [1., 2., 3.],
    [2., 0., 1.],
])

weight = torch.tensor([
    [1., 3., 5.],
    [2., 4., 6.],
])

bias = torch.tensor([1., -1.])

embed = Embedding(3, 3)

linear = Linear(3, 2, bias=True)

ref_embed = nn.Embedding(3, 3)

ref_linear = nn.Linear(3, 2, bias=True)

with torch.no_grad():
    embed.weight.copy_(table)
    linear.weight.copy_(weight)
    linear.bias.copy_(bias)

    ref_embed.load_state_dict(embed.state_dict())
    ref_linear.load_state_dict(linear.state_dict())

    x = embed(ids)
    y = linear(x)

    ref_x = ref_embed(ids)
    ref_y = ref_linear(ref_x)

print("Embedding 输出")

print(x)


print("Linear 输出")

print(y)

torch.testing.assert_close(x, ref_x)

torch.testing.assert_close(y, ref_y)


# 对照手算结果验证
expected = torch.tensor([
    [23., 27.],
    [8., 9.],
    [23., 27.],
])

torch.testing.assert_close(y, expected)

print("全部测试通过！")

from nanovllm.layers.embed_head import LMHead


lm_head = LMHead(
    hidden_size=3,
    vocab_size=5,
)

ref_head = nn.Linear(
    3,
    5,
    bias=False,
)


with torch.no_grad():
    lm_head.weight.copy_(ref_head.weight)

    x = torch.randn(2, 3)

    output = lm_head(x)

    ref_output = ref_head(x)


print("权重形状", lm_head.weight.shape)

print("输入形状", x.shape)

print("输出形状", output.shape)


assert output.shape == (2, 5)

torch.testing.assert_close(
    output,
    ref_output,
)

print("LMHead 测试通过！")