"""RibonanzaNet sequence encoder, adapted from Shujun-He/RibonanzaNet (MIT)."""

from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def load_pretrained(filename):
    state = torch.load(filename, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    # Only the original two-assay readout is replaced.
    if state["decoder.weight"].shape != (2, 256):
        raise ValueError("Expected the two-channel RibonanzaNet.pt base checkpoint")
    del state["decoder.weight"], state["decoder.bias"]
    return state


def resolve_head(spec):
    """Return a stable identifier for a head module or Python file."""
    spec = str(spec)
    path = Path(spec)
    return str(path.resolve()) if spec.endswith(".py") or path.is_file() else spec


def head_name(spec):
    """Short display name used for output columns and directories."""
    spec = str(spec)
    return Path(spec).stem if spec.endswith(".py") else spec.rsplit(".", 1)[-1]


def load_head(spec):
    """Load ``Model`` from a Python module or a standalone ``.py`` file."""
    spec = str(spec)
    path = Path(spec)
    if spec.endswith(".py") or path.is_file():
        path = path.resolve()
        spec_obj = spec_from_file_location(f"_rna_head_{path.stem}_{abs(hash(path))}", path)
        module = module_from_spec(spec_obj)
        spec_obj.loader.exec_module(module)
    else:
        module = import_module(spec)
    return module.Model


def load_ensemble(spec):
    """Load an ensemble-head module from a module path or Python file."""
    spec = str(spec)
    path = Path(spec)
    if spec.endswith(".py") or path.is_file():
        path = path.resolve()
        spec_obj = spec_from_file_location(f"_rna_ensemble_{path.stem}_{abs(hash(path))}", path)
        module = module_from_spec(spec_obj)
        spec_obj.loader.exec_module(module)
        return module
    return import_module(spec)


class OuterProduct(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj_down1 = nn.Linear(256, 32)
        self.proj_down2 = nn.Linear(32 * 32, 64)

    def forward(self, x):
        h = self.proj_down1(x)
        # Keep the original checkpoint's (j, i) feature order.
        pairs = torch.einsum("bid,bjc->bijcd", h, h)
        return self.proj_down2(pairs.flatten(-2))


class RelativePosition(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(17, 64)

    def forward(self, x):
        pos = torch.arange(x.size(1), device=x.device)
        bins = (pos[:, None] - pos[None, :]).clamp(-8, 8) + 8
        return self.linear(F.one_hot(bins, 17).float())


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_qs = nn.Linear(256, 256, bias=False)
        self.w_ks = nn.Linear(256, 256, bias=False)
        self.w_vs = nn.Linear(256, 256, bias=False)
        self.fc = nn.Linear(256, 256, bias=False)
        self.layer_norm = nn.LayerNorm(256, eps=1e-6)
        self.dropout = nn.Dropout(0.05)

    def forward(self, x, bias):
        q, k, v = (proj(x).unflatten(-1, (8, 32)).transpose(1, 2)
                   for proj in (self.w_qs, self.w_ks, self.w_vs))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype),
                                           dropout_p=0.1 if self.training else 0.0)
        y = self.fc(y.transpose(1, 2).flatten(-2))
        return self.layer_norm(x + self.dropout(y))


class TriangleUpdate(nn.Module):
    def __init__(self, equation):
        super().__init__()
        self.equation = equation
        self.norm = nn.LayerNorm(64)
        self.left_proj = nn.Linear(64, 64)
        self.right_proj = nn.Linear(64, 64)
        self.left_gate = nn.Linear(64, 64)
        self.right_gate = nn.Linear(64, 64)
        self.out_gate = nn.Linear(64, 64)
        self.to_out_norm = nn.LayerNorm(64)
        self.to_out = nn.Linear(64, 64)

    def forward(self, pair):
        z = self.norm(pair)
        left = self.left_proj(z) * self.left_gate(z).sigmoid()
        right = self.right_proj(z) * self.right_gate(z).sigmoid()
        update = torch.einsum(self.equation, left, right)
        return self.to_out(self.to_out_norm(update) * self.out_gate(z).sigmoid())


class Block(nn.Module):
    def __init__(self, kernel):
        super().__init__()
        self.conv = nn.Conv1d(256, 256, kernel, padding=kernel // 2)
        self.self_attn = Attention()
        self.norm1 = nn.LayerNorm(256)
        self.norm2 = nn.LayerNorm(256)
        self.norm3 = nn.LayerNorm(256)
        self.linear1 = nn.Linear(256, 1024)
        self.linear2 = nn.Linear(1024, 256)
        self.dropout = nn.Dropout(0.05)
        self.pairwise_norm = nn.LayerNorm(64)
        self.pairwise2heads = nn.Linear(64, 8, bias=False)
        self.outer_product_mean = OuterProduct()
        self.triangle_update_out = TriangleUpdate("bikd,bjkd->bijd")
        self.triangle_update_in = TriangleUpdate("bkjd,bkid->bijd")
        self.pair_transition = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 64)
        )

    def forward(self, x, pair, last):
        x = self.norm3(x + self.conv(x.transpose(1, 2)).transpose(1, 2))
        bias = self.pairwise2heads(self.pairwise_norm(pair)).permute(0, 3, 1, 2)
        x = self.norm1(x + self.dropout(self.self_attn(x, bias)))
        x = self.norm2(x + self.dropout(self.linear2(self.dropout(F.gelu(self.linear1(x))))))
        if last:  # No subsequent block consumes the final pair update.
            return x, pair

        pair = pair + self.outer_product_mean(x)
        for update in (self.triangle_update_out, self.triangle_update_in):
            row_mask = self.dropout(torch.ones_like(pair[:, :1]))
            pair = pair + update(pair) * row_mask
        return x, pair + self.pair_transition(pair)


class RibonanzaNet(nn.Module):
    """Equal-length RNA batches [B, L] -> per-base embeddings [B, L, 256]."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Embedding(5, 256, padding_idx=4)
        self.pos_encoder = RelativePosition()
        self.outer_product_mean = OuterProduct()
        self.transformer_encoder = nn.ModuleList(Block(k) for k in [5] * 8 + [1])

    def forward(self, sequence):
        x = self.encoder(sequence)
        pair = self.outer_product_mean(x) + self.pos_encoder(x)
        for i, layer in enumerate(self.transformer_encoder):
            x, pair = layer(x, pair, last=i == len(self.transformer_encoder) - 1)
        return x


class Regressor(nn.Module):
    def __init__(self, head, features="concat", pretrained=None, head_options=None):
        super().__init__()
        self.features = features
        self.cached = features != "ribo"
        self.encoder = nn.Identity() if features == "ernie" else RibonanzaNet()
        if pretrained is not None:
            self.encoder.load_state_dict(pretrained)
        self.projection = nn.Linear(768, 256) if features == "ernie" else nn.Identity()
        width = 1024 if features == "concat" else 256
        self.head = load_head(head)(in_dim=width, **(head_options or {}))
        self.relations = getattr(self.head, "relations", None)

    def forward(self, batch):
        if self.features == "ernie":
            x = self.projection(batch["ernie"].float())
        else:
            x = self.encoder(batch["sequence"])
            if self.features == "concat":
                ernie = F.layer_norm(batch["ernie"].float(), (768,))
                x = torch.cat([F.layer_norm(x, (256,)), ernie], dim=-1)
        return self.head(x, batch) if self.relations is not None else self.head(x)
