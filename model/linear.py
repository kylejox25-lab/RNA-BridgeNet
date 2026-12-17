from torch import nn


class Model(nn.Module):
    def __init__(self, in_dim=256):
        super().__init__()
        self.linear = nn.Linear(in_dim, 5)

    def forward(self, x):
        return self.linear(x)
