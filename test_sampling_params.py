from nanovllm.sampling_params import SamplingParams

params1 = SamplingParams()

params2 = SamplingParams(
    temperature=0.7,
    max_tokens=128,
    ignore_eos=True,
)

print(params1)
print(params2)

print(params2.temperature)
print(params2.max_tokens)
print(params2.ignore_eos)

try:
    params3 = SamplingParams(temperature=0)
except ValueError as e:
    print(e)

try:
    params4 = SamplingParams(max_tokens=0)
except ValueError as e:
    print(e)


def simulate_generation(params):
    eos =0

    model_output = [21,0,35,42]

    generated = []

    for token_id in model_output:
        generated.append(token_id)

        if not params.ignore_eos and token_id == eos:
            break

        if len(generated) == params.max_tokens:
            break

    return generated

params_a = SamplingParams(max_tokens=3)

params_b = SamplingParams(
    max_tokens=3,
    ignore_eos=True,
)

params_c = SamplingParams(max_tokens=1)


print(simulate_generation(params_a))
print(simulate_generation(params_b))
print(simulate_generation(params_c))