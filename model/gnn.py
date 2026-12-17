"""Directional backbone and optional RNA structure relations, without residuals."""
import torch
from torch import nn
from torch.nn import functional as F


RELATIONS = {"backbone": (), "pairing": ("pairing",), "bpp": ("bpp",), "all": ("pairing", "bpp")}


class GraphEncoder(nn.Module):
    def __init__(self, in_dim=256, hidden=256, depth=3, graph="all", dropout=0.15):
        super().__init__()
        self.relations = RELATIONS[graph]
        self.input = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear((3 + len(self.relations)) * hidden, hidden),
                          nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
            for _ in range(depth)
        )

    def forward(self, x, batch):
        h = self.input(x)
        for layer in self.layers:
            left = F.pad(h[:, :-1], (0, 0, 1, 0))
            right = F.pad(h[:, 1:], (0, 0, 0, 1))
            # Preserve the absolute probability mass of each BPP row.
            messages = [batch[key] @ h for key in self.relations]
            h = layer(torch.cat([h, left, right, *messages], dim=-1))
        return h


class Model(GraphEncoder):
    def __init__(self, in_dim=256, hidden=256, depth=3, graph="all", dropout=0.15):
        super().__init__(in_dim, hidden, depth, graph, dropout)
        self.output = nn.Sequential(nn.Linear(hidden, 128), nn.GELU(),
                                    nn.Dropout(dropout), nn.Linear(128, 5))

    def forward(self, x, batch):
        return self.output(super().forward(x, batch))
