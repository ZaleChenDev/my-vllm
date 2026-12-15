import torch

scalar= torch.tensor(5)

vector= torch.tensor([1,2,3])

matrix= torch.tensor([
    [1,2,3],
    [4,5,6],
])

tensor= torch.tensor([
    [
        [1,2,3],
        [4,5,6],
    ],
    [
        [7,8,9],
        [10,11,12],
    ],
])

print("标量", scalar.shape)

print("向量", vector.shape)

print("矩阵", matrix.shape)

print("三维张量", tensor.shape)

print("维度数量",tensor.ndim)

print("元素总数", tensor.numel())

print("数据类型", tensor.dtype)

print("设备", tensor.device)

print("每个元素字节数",tensor.element_size())

x= torch.zeros(1024,dtype=torch.float32)

y= torch.zeros(1024,dtype=torch.float16)

z= torch.zeros(1024,dtype=torch.bfloat16)

print(x.numel()* x.element_size())

print(y.numel()* y.element_size())

print(z.numel()* z.element_size())

tensor_bytes = x.numel() * x.element_size()

a= torch.tensor([1.,2.,3.])

b= torch.tensor([4.,5.,6.])

print(torch.dot(a,b))

print(a@b)

x = torch.tensor([
    [1., 2., 3.],
    [2., 0., 1.],
])

w = torch.tensor([
    [1., 2.],
    [3., 4.],
    [5., 6.],
])

y= x@ w

print(y)

print(y.shape)

a = torch.tensor([
    [1., 2.],
    [3., 4.],
])

b = torch.tensor([
    [5., 6.],
    [7., 8.],
])

print(a* b)
print(a@ b)

b = torch.tensor([1.,-1.])

y = x@ w + b

import torch
from torch import nn


linear = nn.Linear(3, 2, bias=False)


with torch.no_grad():
    linear.weight.copy_(
        torch.tensor([
            [1., 3., 5.],
            [2., 4., 6.],
        ])
    )


x = torch.tensor([
    [1., 2., 3.],
])


print("原始权重")

print(linear.weight)


print("转置权重")

print(linear.weight.T)


print("原始权重形状", linear.weight.shape)

print("转置权重形状", linear.weight.T.shape)


print("原始权重步长", linear.weight.stride())

print("转置权重步长", linear.weight.T.stride())


print("原始权重内存地址", linear.weight.data_ptr())

print("转置权重内存地址", linear.weight.T.data_ptr())


print("原始权重是否连续", linear.weight.is_contiguous())

print("转置权重是否连续", linear.weight.T.is_contiguous())


print("PyTorch Linear 计算")

print(linear(x))


print("手动矩阵乘法")

print(x @ linear.weight.T)


torch.testing.assert_close(
    linear(x),
    x @ linear.weight.T,
)

assert (
    linear.weight.data_ptr()
    == linear.weight.T.data_ptr()
)

print("全部验证通过")

from torch import nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,x):
        return x* 2

model = MyModel()

x = torch.tensor([1.,2.,3.])

y= model(x)
print(y)

import torch


def rms_norm(x, eps=1e-6):
    mean_square = x.pow(2).mean(
        dim=-1,
        keepdim=True,
    )

    rms = torch.sqrt(mean_square + eps)

    return x / rms


q = torch.tensor([
    [3., 4.],
    [30., 40.],
    [300., 400.],
])


print("归一化之前")

print(q)


output = rms_norm(q)


print("归一化之后")

print(output)
