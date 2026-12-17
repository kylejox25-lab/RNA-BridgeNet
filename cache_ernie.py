"""Run once inside the official ERNIE-RNA environment."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="ERNIE-RNA")
    parser.add_argument("--weight-file")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--input", nargs="+", type=Path, help="Explicit JSONL files instead of train/test")
    parser.add_argument("--output-dir", default="cache/ernie")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pending = []
    files = args.input or [Path(args.data_dir) / name for name in ("train.json", "test.json")]
    for filename in files:
        with filename.open(encoding="utf-8") as f:
            for row in map(json.loads, f):
                path = out / (row["id"] + ".npy")
                if args.overwrite or not path.exists():
                    pending.append((path, row["sequence"]))
    if not pending:
        return

    weight = Path(args.weight_file) if args.weight_file else repo / "checkpoint/ERNIE-RNA_checkpoint/ERNIE-RNA_pretrain.pt"
    if not weight.is_file():
        raise FileNotFoundError(f"Provide the official ERNIE-RNA checkpoint via --weight-file: {weight}")
    sys.path.insert(0, str(repo))
    from extract_embedding import (ErnieRNAOnestage, load_pretrained_ernierna,
                                   prepare_input_for_ernierna, seq_to_index)

    pretrained = load_pretrained_ernierna(str(weight), {"data": str(repo / "src/dict")})
    encoder = ErnieRNAOnestage(pretrained.encoder).to(args.device).eval()
    for i, (path, seq) in enumerate(pending, 1):
        ids, _ = seq_to_index([seq])
        one, two = prepare_input_for_ernierna(ids[0], len(seq))
        hidden = encoder(one.to(args.device), two.to(args.device), layer_idx=11)
        tokens = hidden[0, 0, 1:len(seq) + 1]
        np.save(path, tokens.half().cpu().numpy())
        if i % 100 == 0 or i == len(pending):
            print(f"Cached {i}/{len(pending)}", flush=True)


if __name__ == "__main__":
    main()
