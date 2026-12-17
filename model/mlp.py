from torch import nn


class Model(nn.Module):
    def __init__(self, in_dim=256, hidden=128, dropout=0.1, depth=3):
        super().__init__()
        layers = [nn.LayerNorm(in_dim)]
        for i in range(depth):
            layers.extend([nn.Linear(in_dim if i == 0 else hidden, hidden),
                           nn.GELU(), nn.Dropout(dropout)])
        self.mlp = nn.Sequential(*layers, nn.Linear(hidden, 5))

    def forward(self, x):
        return self.mlp(x)
