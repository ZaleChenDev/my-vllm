import torch

from nanovllm.layers.linear import Linear


# 两个 Token，每个 Token 有三个特征
x = torch.tensor([
    [1., 2., 3.],
    [4., 5., 6.],
])


# 三个独立的投影层
q_proj = Linear(3, 2)

k_proj = Linear(3, 2)

v_proj = Linear(3, 2)


# 手动指定 Q 权重
w_q = torch.tensor([
    [1., 0., 0.],
    [0., 1., 0.],
])


# 手动指定 K 权重
w_k = torch.tensor([
    [0., 1., 0.],
    [0., 0., 1.],
])


# 手动指定 V 权重
w_v = torch.tensor([
    [1., 1., 0.],
    [0., 1., 1.],
])


with torch.no_grad():
    q_proj.weight.copy_(w_q)

    k_proj.weight.copy_(w_k)

    v_proj.weight.copy_(w_v)

    q = q_proj(x)

    k = k_proj(x)

    v = v_proj(x)


print("输入 X")
print(x)

print("Query")
print(q)

print("Key")
print(k)

print("Value")
print(v)


print("Q Weight Shape", q_proj.weight.shape)

print("Q Shape", q.shape)

print("K Shape", k.shape)

print("V Shape", v.shape)


torch.testing.assert_close(
    q,
    torch.tensor([
        [1., 2.],
        [4., 5.],
    ]),
)

torch.testing.assert_close(
    k,
    torch.tensor([
        [2., 3.],
        [5., 6.],
    ]),
)

torch.testing.assert_close(
    v,
    torch.tensor([
        [3., 5.],
        [9., 11.],
    ]),
)

print("QKV 投影测试通过！")

# 将 Q、K、V 权重拼接

w_qkv = torch.cat(
    [w_q, w_k, w_v],
    dim=0,
)

print("融合后的权重")

print(w_qkv)

print("融合权重形状", w_qkv.shape)


# 一次性计算 QKV

qkv = x @ w_qkv.T

print("融合输出形状", qkv.shape)


# 拆分 Q、K、V

q_new, k_new, v_new = qkv.split(
    [2, 2, 2],
    dim=-1,
)


# 验证与原始计算结果一致

torch.testing.assert_close(q, q_new)

torch.testing.assert_close(k, k_new)

torch.testing.assert_close(v, v_new)


print("QKV 融合计算验证通过！")