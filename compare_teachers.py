"""Fixed equal-weight blends. Post-deadline labels are used for reporting only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


SCORED = ["reactivity", "deg_Mg_pH10", "deg_Mg_50C"]


def read_prediction(path, template):
    frame = pd.read_csv(path, index_col="id_seqpos")
    if (not frame.index.is_unique or len(frame) != len(template)
            or set(frame.columns) != set(template.columns)):
        raise ValueError(f"Unexpected IDs or columns in {path}")
    frame = frame.loc[template.index, template.columns]
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"Invalid predictions in {path}")
    return frame


def evaluate(raw, predictions, out):
    test = {r["id"]: r for r in map(json.loads, (raw / "test.json").read_text().splitlines())}
    df = pd.read_csv(raw / "post_deadline_files/private_test_labels.csv")
    df = df.loc[df.test_filter == 1].reset_index(drop=True)
    if not df.id.is_unique or df.cluster_id.isna().any():
        raise ValueError("Expected unique RNA IDs with cluster IDs")
    length = 91  # Use test.json positions 0..90, not all 102 post-deadline values.
    ids = []
    for r in df.itertuples():
        sample = test[r.id]
        if (sample["sequence"] != r.sequence or sample["seq_scored"] != length
                or json.loads(r.seqpos)[:length] != list(range(length))):
            raise ValueError(f"Sequence or position mismatch for {r.id}")
        ids.extend(f"{r.id}_{i}" for i in range(length))
    y = np.stack([np.array([json.loads(s)[:length] for s in df[c]]) for c in SCORED], axis=-1)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite post-deadline labels")
    errors = {name: pred.loc[ids, SCORED].to_numpy().reshape(y.shape) - y
              for name, pred in predictions.items()}
    clusters, index = np.unique(df.cluster_id, return_inverse=True)
    print(f"{len(df)} RNAs, {len(clusters)} clusters, {len(ids)} positions")
    # Reuse paired cluster draws to quantify the change relative to Linear.
    rng = np.random.default_rng(42)
    draws = rng.integers(len(clusters), size=(2000, len(clusters)))
    counts = np.bincount(index)[draws].sum(1)
    scores, bootstrap = [], {}
    for name, error in errors.items():
        mse = np.zeros((len(clusters), 3))
        np.add.at(mse, index, (error ** 2).mean(1))
        bootstrap[name] = np.sqrt(mse[draws].sum(1) / counts[:, None]).mean(1)
        lo, hi = np.quantile(bootstrap[name] - bootstrap["linear"], [.025, .975])
        rmse = np.sqrt((error ** 2).mean((0, 1)))
        scores.append(dict(model=name, **dict(zip(SCORED, rmse)), MCRMSE=rmse.mean(),
                           first68=np.sqrt((error[:, :68] ** 2).mean((0, 1))).mean(),
                           last23=np.sqrt((error[:, 68:] ** 2).mean((0, 1))).mean(),
                           delta_lo=lo, delta_hi=hi))
    table = pd.DataFrame(scores).set_index("model")
    table["delta"] = table.MCRMSE - table.loc["linear", "MCRMSE"]
    print(table.round(6).to_string())
    table.to_csv(out / "comparison.csv")
    for i, target in enumerate(SCORED):
        corr = pd.DataFrame({name: err[:, :, i].ravel() for name, err in errors.items()}).corr()
        corr.to_csv(out / f"correlation_{target}.csv")
        print(target, "GNN/CNN error correlation:", round(corr.loc["gnn", "cnn"], 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linear", type=Path, default=Path("submission_linear_mean.csv"))
    parser.add_argument("--gnn", type=Path, default=Path("submission_cat_gnn.csv"))
    parser.add_argument("--cnn", type=Path, default=Path("submission_cat_cnn.csv"))
    parser.add_argument("--data-dir", type=Path, default=Path("raw"))
    parser.add_argument("--out", type=Path, default=Path("runs/linear_gnn_comparison"))
    parser.add_argument("--evaluate", action="store_true", help="Read released labels for retrospective evaluation")
    args = parser.parse_args()
    template = pd.read_csv(args.data_dir / "sample_submission.csv", index_col="id_seqpos")
    linear = read_prediction(args.linear, template)
    gnn = read_prediction(args.gnn, template)
    mixed = (linear + gnn) / 2
    args.out.mkdir(parents=True, exist_ok=True)
    mixed.to_csv(args.out / "submission_linear_gnn.csv", float_format="%.9g")
    if args.evaluate:
        cnn = read_prediction(args.cnn, template)
        evaluate(args.data_dir, dict(linear=linear, gnn=gnn, cnn=cnn,
                 linear_gnn=mixed, linear_cnn=(linear + cnn) / 2), args.out)


if __name__ == "__main__":
    main()
