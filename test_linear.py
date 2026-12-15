import torch
from torch import nn

from nanovllm.layers.linear import Linear

x = torch.tensor([
    [1., 2., 3.],
    [2., 0., 1.],
])

weight= torch.tensor([
    [1., 3., 5. ],
    [2., 4., 6.],
])

bias = torch.tensor([1., -1.])

my_linear= Linear(3, 2, bias=True)

with torch.no_grad():
    my_linear.weight.copy_(weight)
    my_linear.bias.copy_(bias)

output = my_linear(x)

print("输入", x)

print("权重", my_linear.weight)

print("偏置", my_linear.bias)

print("输出", output)

print("输出形状", output.shape)

official_linear = nn.Linear(3, 2, bias=True)


with torch.no_grad():
    official_linear.weight.copy_(weight)
    official_linear.bias.copy_(bias)

    my_output = my_linear(x)

    official_output = official_linear(x)


print("自己实现的结果")

print(my_output)


print("PyTorch 的结果")

print(official_output)


torch.testing.assert_close(
    my_output,
    official_output,
)

print("Linear 测试全部通过！")