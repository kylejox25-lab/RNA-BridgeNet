"""Bidirectional sequence readout with one prediction per nucleotide."""
from torch import nn


class Model(nn.Module):
    def __init__(self, in_dim=256, hidden=128, depth=2, dropout=0.2):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.Dropout(dropout))
        self.lstm = nn.LSTM(256, hidden, depth, batch_first=True, bidirectional=True,
                            dropout=dropout if depth > 1 else 0)
        self.output = nn.Sequential(nn.LayerNorm(2 * hidden), nn.Linear(2 * hidden, 5))

    def forward(self, x):
        h, _ = self.lstm(self.input(x))
        return self.output(h)
