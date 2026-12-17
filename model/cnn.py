"""Length-preserving residual CNN for per-base regression."""
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, hidden, dilation, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.conv = nn.Sequential(
            nn.Conv1d(hidden, hidden // 2, 5, padding=2 * dilation, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden // 2, hidden, 3, padding=1),
        )

    def forward(self, x):
        h = self.norm(x.transpose(1, 2)).transpose(1, 2)
        return x + self.conv(h)


class Model(nn.Module):
    def __init__(self, in_dim=256, hidden=128, dropout=0.1):
        super().__init__()
        self.input = nn.Conv1d(in_dim, hidden, 1)
        self.blocks = nn.Sequential(*(
            ResidualBlock(hidden, d, dropout) for d in (1, 2, 4, 8, 16) * 2
        ))
        self.norm = nn.LayerNorm(hidden)
        self.output = nn.Conv1d(hidden, 5, 1)

    def forward(self, x):
        h = self.blocks(self.input(x.transpose(1, 2)))
        h = self.norm(h.transpose(1, 2))
        return self.output(h.transpose(1, 2)).transpose(1, 2)
