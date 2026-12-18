import torch

q = torch.tensor([
    [1.,0.],
    [0.,1.],
    [1.,2.],
])

k = torch.tensor([
    [1., 0.],
    [0., 2.],
    [1., -1.],
])

print("Q")
print(q)

print("K")
print(k)

print("K 转置")
print(k.T)

num_tokens=q.shape[0]
scores_loop= torch.zeros(num_tokens,num_tokens)

for i in range(num_tokens):
    for j in range(num_tokens):

        query = q[i]

        key = k[j]

        scores_loop[i,j] = torch.dot(
            query,
            key,
        )

print("循环计算的注意力分数")
print(scores_loop)

scores_matmul = q @ k.T
print("矩阵乘法计算的注意力分数")
print(scores_matmul)

excpeted = torch.tensor([
    [1., 0., 1.],
    [0., 2., -1.],
    [1., 4., -1.],
])

torch.testing.assert_close(
    scores_loop,
    scores_matmul,
)

torch.testing.assert_close(
    scores_matmul,
    excpeted,
)

assert scores_matmul.shape == (3, 3)

print("Attention Scores 测试通过！")

def my_softmax(x,dim=-1):
    max_values = x.amax(
        dim=dim,
        keepdim=True,
    )

    shifted_x = x - max_values

    exp_x = torch.exp(shifted_x)

    sum_exp_x = exp_x.sum(
        dim=dim,
        keepdim=True,
    )

    return exp_x / sum_exp_x

x = torch.tensor([
    [1., 2., 3.],
    [1000., 1001., 1002.],
])

output = my_softmax(x, dim=-1)

expected = torch.softmax(x, dim=-1)

torch.testing.assert_close(
    output,
    expected,
)

print(output)
