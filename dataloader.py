import json
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset


BASES = {base: i for i, base in enumerate("ACGU")}
TARGETS = ["reactivity", "deg_Mg_pH10", "deg_pH10", "deg_Mg_50C", "deg_50C"]
ERRORS = ["reactivity_error", "deg_error_Mg_pH10", "deg_error_pH10", "deg_error_Mg_50C", "deg_error_50C"]
SCORED = [0, 1, 3]
DATA_DIR = "data/raw"


def read_records(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_splits(rows, seed=42):
    seq = np.array([list(r["sequence"].encode()) for r in rows])
    distances = cdist(seq, seq, "hamming") * seq.shape[1]
    _, groups = connected_components(np.rint(distances) <= 10, directed=False)
    split = pd.DataFrame(rows, columns=["id", "SN_filter", "signal_to_noise"])
    split["cluster"] = groups
    strata = np.where(split.SN_filter == 1, 0, np.where(split.signal_to_noise > 1, 1, 2))
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    folds = np.empty(len(rows), dtype=int)
    for fold, (_, val) in enumerate(cv.split(seq, strata, groups)):
        folds[val] = fold
    split["fold"] = folds
    return split


def measurements(row, quality):
    # Only measured positions (68) have labels. Validation always uses raw labels.
    y = torch.tensor([row[k] for k in TARGETS], dtype=torch.float32).T
    valid = torch.isfinite(y)
    weight = valid.float()
    if quality == "q1":
        error = torch.tensor([row[k] for k in ERRORS], dtype=torch.float32).T
        bad = (error > 10) & (y < 1.5 * error)
        valid = valid & torch.isfinite(error) & (error >= 0) & ~bad
        weight = torch.where(valid, torch.log1p(1 / (error + 1e-6)), 0.0)
    return y.nan_to_num(), weight


def pairing_matrix(structure):
    matrix = torch.zeros(len(structure), len(structure))
    stack = []
    for j, symbol in enumerate(structure):
        if symbol == "(":
            stack.append(j)
        elif symbol == ")":
            i = stack.pop()
            matrix[i, j] = matrix[j, i] = 1
    return matrix


class RNAData(Dataset):
    def __init__(self, rows, quality=None, ernie_dir=None, data_dir=DATA_DIR, relations=()):
        self.ernie_dir = Path(ernie_dir) if ernie_dir else None
        self.bpp_dir = Path(data_dir) / "bpps" if "bpp" in relations else None
        self.samples = []
        for row in rows:
            if quality == "q0" and row["signal_to_noise"] < 1:
                continue
            item = {"id": row["id"], "sequence": torch.tensor([BASES[b] for b in row["sequence"]])}
            if "reactivity" in row:
                y, weight = measurements(row, quality)
                if quality and not weight.any():
                    continue
                item.update(target=y, weight=weight, clean=bool(row["SN_filter"]),
                            snr=float(row["signal_to_noise"]))
            if "pairing" in relations:
                item["pairing"] = pairing_matrix(row["structure"])
            self.samples.append(item)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        item = self.samples[index]
        if self.bpp_dir and "bpp" not in item:
            item["bpp"] = torch.from_numpy(np.load(self.bpp_dir / (item["id"] + ".npy"))).float()
        if self.ernie_dir and "ernie" not in item:
            path = self.ernie_dir / (item["id"] + ".npy")
            embedding = np.load(path)
            if embedding.shape != (len(item["sequence"]), 768):
                raise ValueError(f"Expected [L,768] without CLS/EOS in {path}")
            item["ernie"] = torch.from_numpy(embedding)
        return item


def train_loaders(rows, split, fold, cache, args, relations=()):
    train = [rows[i] for i in split.index[~split.fold.isin([fold, args.holdout])]]
    val = [rows[i] for i in split.index[split.fold == fold]]
    options = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                   pin_memory=args.device.startswith("cuda"), persistent_workers=args.num_workers > 0)
    data = dict(ernie_dir=cache, data_dir=args.data_dir, relations=relations)
    return (
        DataLoader(RNAData(train, args.quality, **data), shuffle=True,
                   generator=torch.Generator().manual_seed(args.seed + fold), **options),
        DataLoader(RNAData(val, **data), **options),
    )


def train_splits(rows, model_dir):
    """Reuse exact training assignments across sklearn versions and row orders."""
    split = pd.read_csv(Path(model_dir) / "splits.csv")
    ids = [r["id"] for r in rows]
    if (split.id.duplicated().any() or len(set(ids)) != len(ids)
            or set(split.id) != set(ids) or set(split.fold) != set(range(5))):
        raise ValueError("Training splits.csv must assign every training ID to one of five folds")
    return split.set_index("id").loc[ids].reset_index()


def test_loaders(rows, batch_size, ernie_dir=None, data_dir=DATA_DIR, relations=()):
    # No padding enters the pretrained pairwise layers.
    for _, group in groupby(sorted(rows, key=lambda r: r["seq_length"]), key=lambda r: r["seq_length"]):
        dataset = RNAData(group, ernie_dir=ernie_dir, data_dir=data_dir, relations=relations)
        yield DataLoader(dataset, batch_size=batch_size)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()}
