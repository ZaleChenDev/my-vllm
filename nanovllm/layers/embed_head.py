import torch
from torch import nn

class Embedding(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
    ):
        super().__init__()

        self.weight = nn.Parameter(
            torch.zeros(vocab_size, embedding_dim)
        )

    def forward(self, token_ids):
        return self.weight.index_select(
            0,
            token_ids,
        )

class LMHead(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
    ):
        super().__init__()

        self.weight = nn.Parameter(
            torch.zeros(vocab_size, hidden_size)
        )

    def forward(self, hidden_states):
        return hidden_states @ self.weight.T