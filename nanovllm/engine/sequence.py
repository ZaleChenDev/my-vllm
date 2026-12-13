from enum import Enum,auto
from itertools import count

from nanovllm.sampling_params import SamplingParams

class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()

class Sequence:
    counter = count()

    def __init__(
        self,
        token_ids:list[int],
        sampling_params:SamplingParams | None = None,
    ):
        if not token_ids:
            raise ValueError("输入至少需要一个 Token")

        if sampling_params is None:
            sampling_params = SamplingParams()

        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING

        self.token_ids = token_ids.copy()
        self.last_token = self.token_ids[-1]

        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = self.num_tokens

        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        return self.num_tokens

    def __getitem__(self,key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def remaining_tokens(self):
        return max(
            0,
            self.max_tokens - self.num_completion_tokens,
        )

    def append_token(self,token_id:int):
        self.token_ids.append(token_id)
        self.last_token=token_id
        self.num_tokens+=1

