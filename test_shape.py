import torch

from nanovllm.layers.linear import Linear
from nanovllm.layers.embed_head import Embedding,LMHead

vocab_size = 10000

hidden_size = 512

num_attention_heads = 8

num_key_value_heads = 2

head_dim = 64

# =========================
# 2. 原始请求
# =========================

prompt_a = [10, 20]

prompt_b = [30, 40, 50]

prompt_c = [60, 70, 80, 90]

prompts = [prompt_a, prompt_b, prompt_c]


# =========================
# 3. 拼接请求
# =========================

input_ids = []

cu_seqlens = [0]

for prompt in prompts:
    input_ids.extend(prompt)

    cu_seqlens.append(
        cu_seqlens[-1] + len(prompt)
    )


input_ids = torch.tensor(input_ids)

print("输入 Token", input_ids)

print("输入形状", input_ids.shape)

print("序列边界", cu_seqlens)


# =========================
# 4. Embedding
# =========================

embedding = Embedding(
    vocab_size,
    hidden_size,
)

# 填入随机权重，便于验证数值
with torch.no_grad():
    embedding.weight.normal_(mean=0, std=0.02)

hidden_states = embedding(input_ids)

print("Embedding 权重", embedding.weight.shape)

print("Embedding 输出", hidden_states.shape)


# =========================
# 5. 计算 QKV 输出维度
# =========================

q_size = num_attention_heads * head_dim

kv_size = num_key_value_heads * head_dim

print("Q 输出特征数量", q_size)

print("KV 输出特征数量", kv_size)


# =========================
# 6. 创建 QKV 投影层
# =========================

q_proj = Linear(hidden_size, q_size)

k_proj = Linear(hidden_size, kv_size)

v_proj = Linear(hidden_size, kv_size)


with torch.no_grad():
    q_proj.weight.normal_(mean=0, std=0.02)

    k_proj.weight.normal_(mean=0, std=0.02)

    v_proj.weight.normal_(mean=0, std=0.02)


print("Q 权重", q_proj.weight.shape)

print("K 权重", k_proj.weight.shape)

print("V 权重", v_proj.weight.shape)


# =========================
# 7. 计算 QKV
# =========================

q = q_proj(hidden_states)

k = k_proj(hidden_states)

v = v_proj(hidden_states)


print("Q 输出", q.shape)

print("K 输出", k.shape)

print("V 输出", v.shape)


# =========================
# 8. 拆分注意力头
# =========================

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


print("Q 拆头后", q_heads.shape)

print("K 拆头后", k_heads.shape)

print("V 拆头后", v_heads.shape)


# =========================
# 9. 融合 QKV 权重
# =========================

w_qkv = torch.cat(
    [
        q_proj.weight,
        k_proj.weight,
        v_proj.weight,
    ],
    dim=0,
)

print("融合权重", w_qkv.shape)


qkv = hidden_states @ w_qkv.T

print("融合输出", qkv.shape)


q_new, k_new, v_new = qkv.split(
    [q_size, kv_size, kv_size],
    dim=-1,
)


torch.testing.assert_close(q, q_new)

torch.testing.assert_close(k, k_new)

torch.testing.assert_close(v, v_new)


# =========================
# 10. 验证 LMHead 形状
# =========================

lm_head = LMHead(
    hidden_size=hidden_size,
    vocab_size=vocab_size,
)

logits = lm_head(hidden_states)

print("LMHead 权重", lm_head.weight.shape)

print("Logits 输出", logits.shape)


# =========================
# 11. 自动验证
# =========================

assert input_ids.shape == (9,)

assert cu_seqlens == [0, 2, 5, 9]

assert hidden_states.shape == (9, 512)

assert q.shape == (9, 512)

assert k.shape == (9, 128)

assert v.shape == (9, 128)

assert q_heads.shape == (9, 8, 64)

assert k_heads.shape == (9, 2, 64)

assert v_heads.shape == (9, 2, 64)

assert w_qkv.shape == (768, 512)

assert qkv.shape == (9, 768)

assert logits.shape == (9, 10000)

print("全部维度验证通过！")