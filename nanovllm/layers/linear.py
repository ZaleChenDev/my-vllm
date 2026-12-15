import torch
from torch import nn

class Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool= False,
    ):
        super().__init__()

        self.weight = nn.Parameter(
            torch.zeros(out_features, in_features),
        )

        if bias:
            self.bias = nn.Parameter(
                torch.zeros(out_features),
            )
        else:
            self.register_parameter("bias", None)

    def forward(self,x):
        y = x@ self.weight.T

        if self.bias is not None:
            y = y + self.bias

        return y

