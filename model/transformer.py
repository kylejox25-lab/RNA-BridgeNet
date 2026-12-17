"""Per-layer, per-head RNA priors added before attention softmax."""
import math

import torch
from torch import nn
from torch.nn import functional as F


BIASES = ("position", "bpp", "pairing", "confidence")


def distance_bins(length, device):
    pos = torch.arange(length, device=device)
    delta = pos[None, :] - pos[:, None]
    magnitude = delta.abs().clamp_min(1).log2().long().clamp_max(6) + 1
    return 7 + delta.sign() * magnitude


def confident_pairs(p):
    # Include the unpaired state. Normalize slight row-sum overshoots.
    mass = p.sum(-1, keepdim=True)
    probs = torch.cat([p, (1 - mass).clamp_min(0)], -1) / mass.clamp_min(1)
    entropy = -torch.special.xlogy(probs, probs).sum(-1)
    certainty = (1 - entropy / math.log(max(2, p.size(-1)))).clamp(0, 1).sqrt()
    return p * certainty.unsqueeze(-1) * certainty.unsqueeze(-2)


class Block(nn.Module):
    def __init__(self, hidden, heads, dropout):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, hidden * 3)
        self.out = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden * 2),
                                 nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden * 2, hidden))

    def forward(self, x, bias):
        b, length, width = x.shape
        qkv = self.qkv(self.norm(x)).view(b, length, 3, self.heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        h = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None if bias is None else bias.to(q.dtype),
            dropout_p=self.dropout.p if self.training else 0.0)
        x = x + self.dropout(self.out(h.transpose(1, 2).reshape(b, length, width)))
        return x + self.dropout(self.ffn(x))


class Model(nn.Module):
    def __init__(self, in_dim=256, hidden=256, depth=2, heads=4, biases=BIASES, dropout=0.1):
        super().__init__()
        self.relations = tuple(k for k in ("bpp", "pairing")
                               if k in biases or (k == "bpp" and "confidence" in biases))
        self.input = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList(Block(hidden, heads, dropout) for _ in range(depth))
        self.output = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 5))
        self.weights = nn.ParameterDict({
            name: nn.Parameter(torch.zeros(depth, heads)) for name in biases if name != "position"
        })
        self.position = nn.Parameter(torch.zeros(depth, heads, 15)) if "position" in biases else None

    def forward(self, x, batch):
        x = self.input(x)
        bins = distance_bins(x.size(1), x.device) if self.position is not None else None
        matrices = {key: batch[key] for key in self.relations}
        if "confidence" in self.weights:
            matrices["confidence"] = confident_pairs(batch["bpp"])
        for i, layer in enumerate(self.layers):
            bias = self.position[i][:, bins] if bins is not None else None
            for name, weight in self.weights.items():
                term = weight[i, :, None, None] * matrices[name][:, None]
                bias = term if bias is None else bias + term
            x = layer(x, bias)
        return self.output(x)
