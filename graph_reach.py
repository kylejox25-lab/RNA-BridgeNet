"""Count graph neighbors accessible from scored positions, without fitting a model."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def graph_reach(data_dir, depth=6):
    totals = np.zeros((depth, 3))
    positions = 0
    with (data_dir / "train.json").open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            n, count = row["seq_length"], row["seq_scored"]
            positions += count
            i = np.arange(n)
            edges = abs(i[:, None] - i) <= 1
            stack = []
            for j, char in enumerate(row["structure"]):
                if char == "(":
                    stack.append(j)
                elif char == ")":
                    k = stack.pop()
                    edges[j, k] = edges[k, j] = True
            p = np.load(data_dir / "bpps" / (row["id"] + ".npy"))
            # Self loops make the count inclusive of all paths up to each depth.
            graphs = np.stack([edges, edges | (p >= .1), edges | (p > 0)]).astype("f")
            seen = graphs[:, :count]
            for d in range(depth):
                if d:
                    seen = (seen @ graphs > 0).astype("f")
                totals[d] += seen.sum(axis=(1, 2))
    table = pd.DataFrame(totals / positions, columns=["sequence_pair", "plus_bpp_ge_0.1", "plus_bpp_positive"])
    table.index = pd.RangeIndex(1, depth + 1, name="layers")
    print(f"{positions} scored positions, including the center base")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("raw"))
    parser.add_argument("--out", type=Path, default=Path("runs/graph_reach.csv"))
    args = parser.parse_args()
    result = graph_reach(args.data_dir)
    print(result.round(2))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    result.to_csv(args.out)
