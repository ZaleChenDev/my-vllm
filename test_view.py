import torch


num_tokens = 5

num_attention_heads = 4

num_key_value_heads = 2

head_dim = 3


q_size = num_attention_heads * head_dim

kv_size = num_key_value_heads * head_dim


# 创建模拟 QKV 数据

q = torch.arange(
    num_tokens * q_size
).view(num_tokens, q_size)

k = torch.arange(
    num_tokens * kv_size
).view(num_tokens, kv_size)

v = torch.arange(
    num_tokens * kv_size
).view(num_tokens, kv_size)


print("拆头前的 Q")

print(q)

print("Q 的形状", q.shape)

print("Q 的元素数量", q.numel())


# 拆分注意力头

q_heads = q.view(
    -1,
    num_attention_heads,
    head_dim,
)

k_heads = k.view(
    -1,
    num_key_value_heads,
    head_dim,
)

v_heads = v.view(
    -1,
    num_key_value_heads,
    head_dim,
)


print("拆头后的 Q")

print(q_heads)

print("拆头后的 Q 形状", q_heads.shape)

print("拆头后的元素数量", q_heads.numel())


print("K 形状", k_heads.shape)

print("V 形状", v_heads.shape)


assert q_heads.shape == (5, 4, 3)

assert k_heads.shape == (5, 2, 3)

assert v_heads.shape == (5, 2, 3)


assert q.numel() == q_heads.numel()

assert k.numel() == k_heads.numel()

assert v.numel() == v_heads.numel()


print("拆头实验全部通过！")