"""Audit the Ribonanza CSV/ZIP and create a reproducible unlabeled benchmark sample."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/train_data.csv.zip"))
    parser.add_argument("--data-dir", type=Path, default=Path("raw"))
    parser.add_argument("--out", type=Path, default=Path("data/ribonanza"))
    parser.add_argument("--subset", choices=["OpenKnot","RFAM"], default="OpenKnot")
    parser.add_argument("--n", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cols = ["sequence_id", "sequence", "dataset_name", "experiment_type"]
    df = pd.read_csv(args.input, usecols=cols, dtype=str, keep_default_na=False)
    df["sequence"] = df.sequence.str.upper().str.replace("T", "U", regex=False)
    df["length"] = df.sequence.str.len()
    df.groupby(["dataset_name", "experiment_type", "length"]).size().to_csv(
        args.out / "sources.csv", header=["records"])
    audit = dict(records=len(df), unique_ids=df.sequence_id.nunique(), seed=args.seed)
    valid = df.sequence.str.fullmatch("[ACGU]+")
    audit["invalid_records"] = int((~valid).sum())
    unique = df[valid].drop_duplicates("sequence")
    audit["unique_valid"] = len(unique)
    audit["duplicate_valid_records"] = int(valid.sum()) - len(unique)
    unique.groupby("length").size().to_csv(args.out / "lengths.csv", header=["unique_sequences"])
    exclude = set()
    for name in ("train", "test"):
        with (args.data_dir / (name + ".json")).open(encoding="utf-8") as f:
            seqs = {json.loads(line)["sequence"] for line in f if line.strip()}
        audit["overlap_" + name] = int(unique.sequence.isin(seqs).sum())
        exclude.update(seqs)
    audit["subset"] = args.subset
    pool = df[valid & df.dataset_name.str.contains(args.subset, case=False)
              & ~df.sequence.isin(exclude)].drop_duplicates("sequence")
    audit[args.subset.lower()+"_available"] = len(pool)
    if not 0 < args.n <= len(pool):
        raise ValueError(f"Choose --n between 1 and {len(pool)}")
    sample = pool.sample(n=args.n, random_state=args.seed)
    audit["sample_lengths"] = {str(k): int(v) for k,v in sample.length.value_counts().items()}
    with (args.out / "sample.jsonl").open("w", encoding="utf-8") as f:
        for r in sample.itertuples():
            key = "rb_" + hashlib.sha256(r.sequence.encode()).hexdigest()[:20]
            row = dict(id=key, sequence=r.sequence, seq_length=r.length,
                       original_id=r.sequence_id, dataset_name=r.dataset_name)
            print(json.dumps(row), file=f)
    report = json.dumps(audit, indent=2)
    (args.out / "audit.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
