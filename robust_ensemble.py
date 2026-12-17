"""Compare five-fold averaging with median/MAD outlier downweighting."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def read_predictions(path, template):
    frame = pd.read_csv(path, index_col="id_seqpos")
    if (not frame.index.is_unique or len(frame) != len(template)
            or not frame.index.isin(template.index).all()
            or set(frame.columns) != set(template.columns)):
        raise ValueError(f"{path}: IDs or targets do not match the submission template")
    values = frame.loc[template.index, template.columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: missing or non-finite predictions")
    return values


def mad_average(values, threshold, outlier_weight):
    """Aggregate [fold, position] predictions for one target."""
    distance = np.abs(values - np.median(values, axis=0))
    mad = np.median(distance, axis=0)
    # At least three folds agree when MAD is zero. Ignore tiny rounding differences.
    outlier = distance > np.maximum(threshold * 1.4826 * mad, 1e-6)
    weights = np.where(outlier, outlier_weight, 1.0)
    weights /= weights.sum(axis=0)
    return (values * weights).sum(axis=0), outlier, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs=5, required=True, metavar="CSV")
    parser.add_argument("--template", type=Path, default=Path("data/raw/sample_submission.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=3.5, help="Modified z-score cutoff")
    parser.add_argument("--outlier-weight", type=float, default=0.1,
                        help="Relative to a regular weight of 1. Use 0 to exclude outliers.")
    args = parser.parse_args()
    if not np.isfinite(args.threshold) or args.threshold < 1 or not 0 <= args.outlier_weight <= 1:
        parser.error("Use a finite threshold >= 1 and an outlier weight in [0, 1]")
    if len({path.resolve() for path in args.inputs}) != 5:
        parser.error("Provide five distinct fold files")
    out = args.output_dir
    if out.exists():
        parser.error(f"Choose a new output directory to avoid overwriting {out}")

    template = pd.read_csv(args.template, index_col="id_seqpos")
    if template.empty or not template.index.is_unique or template.index.hasnans:
        raise ValueError("Expected unique, nonempty template IDs")
    predictions = np.stack([read_predictions(path, template) for path in args.inputs])
    mean = predictions.mean(axis=0)
    robust = np.empty_like(mean)
    stats = []
    for j, target in enumerate(template.columns):
        robust[:, j], flagged, weights = mad_average(
            predictions[:, :, j], args.threshold, args.outlier_weight
        )
        for i, path in enumerate(args.inputs):
            stats.append(dict(file=str(path), target=target, threshold=args.threshold,
                              outlier_weight=args.outlier_weight, n=len(template),
                              flagged=flagged[i].sum(), flagged_rate=flagged[i].mean(),
                              mean_weight=weights[i].mean()))
        change = np.abs(robust[:, j] - mean[:, j]).mean()
        print(f"{target}: positions flagged={flagged.any(axis=0).mean():.2%}, "
              f"mean absolute change={change:.6f}")

    out.mkdir(parents=True)
    for name, values in [("mean", mean), ("mad", robust)]:
        frame = pd.DataFrame(values, index=template.index, columns=template.columns)
        frame.to_csv(out / f"submission_{name}.csv", mode="x")
    pd.DataFrame(stats).to_csv(out / "outlier_stats.csv", index=False, mode="x")
    print(f"Saved {len(template)} positions to {out}")


if __name__ == "__main__":
    main()
