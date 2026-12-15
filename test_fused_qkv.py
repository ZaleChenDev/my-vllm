import torch

from nanovllm.layers.linear import Linear


# 固定随机种子，方便复现实验
torch.manual_seed(42)


# =========================
# 1. 模型配置
# =========================

num_tokens = 10

hidden_size = 16

num_attention_heads = 8

num_key_value_heads = 2

head_dim = 4


q_size = num_attention_heads * head_dim

kv_size = num_key_value_heads * head_dim


# =========================
# 2. 输入隐藏状态
# =========================

x = torch.randn(num_tokens, hidden_size)


# =========================
# 3. 创建三个独立的 Linear
# =========================

q_proj = Linear(hidden_size, q_size)

k_proj = Linear(hidden_size, kv_size)

v_proj = Linear(hidden_size, kv_size)


# 随机生成三组权重
with torch.no_grad():
    q_proj.weight.normal_()

    k_proj.weight.normal_()

    v_proj.weight.normal_()


# =========================
# 4. 分别计算 Q、K、V
# =========================

with torch.no_grad():
    q = q_proj(x)

    k = k_proj(x)

    v = v_proj(x)


print("独立计算结果")

print("Q", q.shape)

print("K", k.shape)

print("V", v.shape)


# =========================
# 5. 创建融合 Linear
# =========================

qkv_proj = Linear(
    hidden_size,
    q_size + kv_size + kv_size,
)


# 拼接原来的三个权重矩阵
with torch.no_grad():
    fused_weight = torch.cat(
        [
            q_proj.weight,
            k_proj.weight,
            v_proj.weight,
        ],
        dim=0,
    )

    qkv_proj.weight.copy_(fused_weight)


print("融合权重形状", qkv_proj.weight.shape)


# =========================
# 6. 一次矩阵乘法
# =========================

with torch.no_grad():
    qkv = qkv_proj(x)


print("融合输出形状", qkv.shape)


# =========================
# 7. 拆分 Q、K、V
# =========================

q_new, k_new, v_new = qkv.split(
    [q_size, kv_size, kv_size],
    dim=-1,
)


print("拆分后 Q", q_new.shape)

print("拆分后 K", k_new.shape)

print("拆分后 V", v_new.shape)


# =========================
# 8. 验证数值一致性
# =========================

torch.testing.assert_close(q, q_new)

torch.testing.assert_close(k, k_new)

torch.testing.assert_close(v, v_new)


# =========================
# 9. 拆分注意力头
# =========================

q_heads = q_new.view(
    -1,
    num_attention_heads,
    head_dim,
)

k_heads = k_new.view(
    -1,
    num_key_value_heads,
    head_dim,
)

v_heads = v_new.view(
    -1,
    num_key_value_heads,
    head_dim,
)


print("Q Heads", q_heads.shape)

print("K Heads", k_heads.shape)

print("V Heads", v_heads.shape)


print("QKV 融合测试全部通过！")