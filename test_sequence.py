from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence, SequenceStatus

params = SamplingParams(
    temperature=0.8,
    max_tokens=5,
)

prompt=[10,20,30]

seq = Sequence(prompt, params)

print("请求 ID", seq.seq_id)
print("当前状态", seq.status)
print("Token IDs", seq.token_ids)
print("最后一个 Token", seq.last_token)
print("总长度", len(seq))
print("输入长度", seq.num_prompt_tokens)
print("生成长度", seq.num_completion_tokens)
print("是否结束", seq.is_finished)

seq.status = SequenceStatus.RUNNING

seq.append_token(40)
seq.append_token(50)

print("当前状态", seq.status)
print("全部 Token", seq.token_ids)
print("输入 Token", seq.prompt_token_ids)
print("生成 Token", seq.completion_token_ids)
print("总长度", len(seq))
print("生成长度", seq.num_completion_tokens)
print("最后一个 Token", seq.last_token)

print("原始输入", prompt)
print("当前序列", seq.token_ids)

assert prompt == [10, 20, 30]

assert seq.token_ids == [10, 20, 30, 40, 50]

assert prompt is not seq.token_ids

seq_a = Sequence([101, 102])
seq_b = Sequence([201, 202])
seq_c = Sequence([301, 302])

print(seq_a.seq_id)
print(seq_b.seq_id)
print(seq_c.seq_id)

assert seq_a.seq_id != seq_b.seq_id
assert seq_b.seq_id != seq_c.seq_id
assert seq_a.seq_id != seq_c.seq_id

def simulate(seq:Sequence):
    seq.status = SequenceStatus.RUNNING

    model_outputs = [12,15,0,18,20,23]

    for token_id in model_outputs:
        seq.append_token(token_id)

        hit_eos = token_id == 0 and not seq.ignore_eos

        hit_limit = (
            seq.num_completion_tokens == seq.max_tokens
        )

        if hit_eos or hit_limit:
            seq.status = SequenceStatus.FINISHED
            break

prompt = [7, 8, 9]

a = Sequence(
    prompt,
    SamplingParams(max_tokens=5),
)

b = Sequence(
    prompt,
    SamplingParams(
        max_tokens=5,
        ignore_eos=True,
    ),
)

c = Sequence(
    prompt,
    SamplingParams(
        max_tokens=2,
        ignore_eos=True,
    ),
)

for seq in [a, b, c]:
    simulate(seq)

    print("----------------------")
    print("请求 ID", seq.seq_id)
    print("请求状态", seq.status.name)
    print("输入 Token", seq.prompt_token_ids)
    print("输出 Token", seq.completion_token_ids)
    print("生成长度", seq.num_completion_tokens)
    print("总长度", len(seq))

assert a.completion_token_ids == [12, 15, 0]

assert b.completion_token_ids == [12, 15, 0, 18, 20]

assert c.completion_token_ids == [12, 15]

assert a.is_finished
assert b.is_finished
assert c.is_finished

assert prompt == [7, 8, 9]

print("全部测试通过！")

seq1 = Sequence([10, 20, 30])
seq2 = Sequence([10, 20, 30])

seq1.token_ids.append(40)

seq2.append_token(40)

for seq in [seq1, seq2]:
    print("----------------")
    print("token_ids", seq.token_ids)
    print("last_token", seq.last_token)
    print("num_tokens", seq.num_tokens)
    print("len(seq)", len(seq))
    print("实际列表长度", len(seq.token_ids))
    print("生成数量", seq.num_completion_tokens)
    print("生成内容", seq.completion_token_ids)