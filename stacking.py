"""Stack aligned out-of-fold predictions without test labels or RNA features."""
import json
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dataloader import SCORED, TARGETS
from evaluate import plot_analysis

KEY = ["fold", "id", "seqpos"]
TRUTH = ["true_" + c for c in TARGETS]
METHODS = ("mean", "ridge", "ridge_xgb", "kmeans_ridge", "kmeans_ridge_xgb")


def read_oof(dirs, split, folds):
    expected = split[split.fold.isin(folds)].set_index("id")
    frames = []
    for name, root in dirs.items():
        df = pd.read_csv(root / "oof.csv").sort_values(KEY).reset_index(drop=True)
        if (df.duplicated(KEY).any() or set(df.id) != set(expected.index)
                or not df.fold.eq(df.id.map(expected.fold)).all()
                or not df.SN_filter.eq(df.id.map(expected.SN_filter)).all()
                or not np.isfinite(df[TARGETS]).all().all()):
            raise ValueError(f"{name}: invalid OOF folds, IDs, quality or predictions")
        if not frames:
            counts = df.groupby("id").seqpos.agg(["min", "max", "size"])
            if not ((counts["min"] == 0) & (counts["max"] == 67) & (counts["size"] == 68)).all():
                raise ValueError("Expected 68 measured positions for each training RNA")
        if frames and (not df[KEY].equals(frames[0][KEY])
                       or not np.allclose(df[TRUTH], frames[0][TRUTH], equal_nan=True)):
            raise ValueError(f"{name}: OOF positions or labels differ")
        frames.append(df)
    return frames[0].copy(), np.stack([f[TARGETS].to_numpy() for f in frames], axis=-1)


def cluster_features(x):
    x = np.asarray(x, dtype=np.float64)
    return np.column_stack((x.mean(1), x.std(1), x[:, :1] - x[:, 1:]))


class ClusterRidge:
    """One hard assignment per position and target, with a global fallback."""

    def __init__(self, x, y, ids, ridge, args, names):
        z = cluster_features(x)
        self.scaler = StandardScaler().fit(z)
        k = min(args.clusters, len(z))
        self.kmeans = KMeans(n_clusters=k, n_init=10, random_state=args.seed)
        labels = self.kmeans.fit_predict(self.scaler.transform(z))
        centers = self.scaler.inverse_transform(self.kmeans.cluster_centers_)
        columns = ["mean", "std"] + [f"{names[0]}_{h}" for h in names[1:]]
        self.regressors, self.profile = [], []
        for j, center in enumerate(centers):
            group = labels == j
            count = int(group.sum())
            n_rna = len(np.unique(ids[group]))
            fallback = count < 50 or n_rna < 5
            reg = ridge if fallback else Ridge(alpha=args.ridge_alpha).fit(x[group], y[group])
            self.regressors.append(reg)
            self.profile.append(dict(cluster=j, n_train=count, n_rna=n_rna, fallback=fallback,
                                     intercept=reg.intercept_, **dict(zip(columns, center)),
                                     **dict(zip(names, reg.coef_))))

    def labels(self, x):
        z = self.scaler.transform(cluster_features(x))
        return self.kmeans.predict(z)

    def predict(self, x):
        labels = self.labels(x)
        pred = np.empty(len(x))
        for j, reg in enumerate(self.regressors):
            group = labels == j
            if group.any():
                pred[group] = reg.predict(x[group])
        return pred


def cluster_residuals(x, y, ids, folds, args, names):
    """Within the outer training set, predict each RNA with other folds only."""
    residuals = np.empty_like(y)
    if len(np.unique(folds)) < 2:
        raise ValueError("Need at least two inner folds with valid labels")
    for fold in np.unique(folds):
        train = folds != fold
        ridge = Ridge(alpha=args.ridge_alpha).fit(x[train], y[train])
        local = ClusterRidge(x[train], y[train], ids[train], ridge, args, names)
        residuals[~train] = y[~train] - local.predict(x[~train])
    return residuals


def fit_models(x, y, ids, folds, args, names):
    from sklearn.base import clone
    from xgboost import XGBRegressor

    models = []
    for k in range(len(TARGETS)):
        valid = np.isfinite(y[:, k])
        features, target = x[valid, k], y[valid, k]
        ridge = Ridge(alpha=args.ridge_alpha).fit(features, target)
        dynamic = ClusterRidge(features, target, ids[valid], ridge, args, names)
        residual = target - ridge.predict(features)
        tree = XGBRegressor(n_estimators=args.trees, max_depth=args.depth,
                            learning_rate=args.learning_rate, min_child_weight=args.min_child_weight,
                            reg_lambda=args.reg_lambda, tree_method="hist", n_jobs=args.jobs,
                            random_state=args.seed, objective="reg:squarederror")
        tree.fit(features, residual)
        if args.chain_xgb:
            # Share a single corrector across clusters for each target.
            errors = cluster_residuals(features, target, ids[valid], folds[valid], args, names)
            dynamic.correction = clone(tree).fit(features, errors)
        models.append((ridge, tree, dynamic))
    return models


def predict_stack(models, x, method=None):
    """One source of truth for OOF, holdout and submissions."""
    pred = {"mean": x.mean(-1)}
    if method is None or method.startswith("ridge"):
        pred["ridge"] = np.column_stack([r.predict(x[:, k]) for k, (r, _, _) in enumerate(models)])
        if method != "ridge":
            delta = np.column_stack([t.predict(x[:, k]) for k, (_, t, _) in enumerate(models)])
            pred["ridge_xgb"] = pred["ridge"] + delta
    if method is None or method.startswith("kmeans"):
        pred["kmeans_ridge"] = np.column_stack([m.predict(x[:, k]) for k, (_, _, m) in enumerate(models)])
        if hasattr(models[0][2], "correction") and method != "kmeans_ridge":
            delta = np.column_stack([m.correction.predict(x[:, k]) for k, (_, _, m) in enumerate(models)])
            pred["kmeans_ridge_xgb"] = pred["kmeans_ridge"] + delta
    return pred if method is None else pred[method]


def cluster_report(fold, models, x, y, ridge, dynamic):
    rows = []
    for k, (target, (_, _, local)) in enumerate(zip(TARGETS, models)):
        labels = local.labels(x[:, k]) if len(x) else np.empty(0)
        for profile in local.profile:
            group = (labels == profile["cluster"]) & np.isfinite(y[:, k])
            row = dict(fold=fold, target=target, **profile, n_val=int(group.sum()))
            if group.any():
                for name, pred in [("global_rmse", ridge), ("local_rmse", dynamic)]:
                    row[name] = np.sqrt(np.mean((pred[group, k] - y[group, k]) ** 2))
                row["gain"] = row["global_rmse"] - row["local_rmse"]
            rows.append(row)
    return rows


def analyze(frame, x, predictions, out, names):
    y = frame[TRUTH].to_numpy()
    predictions = {**{h: x[:, :, j] for j, h in enumerate(names)}, **predictions}
    clean = frame.SN_filter.eq(1).to_numpy()
    stats, positions = [], []
    cols = [TARGETS[k] for k in SCORED]
    for name, pred in predictions.items():
        error = pd.DataFrame((pred[:, SCORED] - y[:, SCORED]) ** 2, columns=cols)
        error = error.loc[clean]
        for field, result in [("fold", stats), ("seqpos", positions)]:
            rmse = error.groupby(frame[field]).mean().pow(.5)
            if field == "fold":
                rmse.loc["pooled"] = error.mean().pow(.5)
            rmse["MCRMSE"] = rmse.mean(axis=1, skipna=False)
            result.append(rmse.rename_axis(field).reset_index().assign(model=name))
    table = pd.concat(stats, ignore_index=True)
    pooled = table[table.fold == "pooled"].set_index("model").drop(columns="fold")
    pooled["gain_vs_mean"] = pooled.loc["mean", "MCRMSE"] - pooled.MCRMSE
    pooled["gain_vs_ridge"] = pooled.loc["ridge", "MCRMSE"] - pooled.MCRMSE
    pooled["gain_vs_kmeans_ridge"] = pooled.loc["kmeans_ridge", "MCRMSE"] - pooled.MCRMSE
    pooled.to_csv(out / "scores.csv")
    pooled.sort_values("MCRMSE").assign(rank=lambda df: np.arange(1, len(df) + 1)).to_csv(
        out / "ranked_scores.csv"
    )
    table.to_csv(out / "fold_scores.csv", index=False)
    pd.concat(positions).to_csv(out / "position_scores.csv", index=False)
    corr = {TARGETS[k]: pd.DataFrame(x[clean, k] - y[clean, k, None], columns=names).corr()
            for k in SCORED}
    pd.concat(corr, names=["target", "model"]).to_csv(out / "error_correlations.csv")
    print(pooled.round(6).to_string())
    plot_analysis(out, pooled, corr)
    summary = {
        "best_method": str(pooled["MCRMSE"].idxmin()),
        "best_mcrmse": float(pooled["MCRMSE"].min()),
        "models": names,
        "scored_targets": cols,
        "n_rows": int(len(frame)),
        "n_clean_rows": int(clean.sum()),
    }
    (out / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def fit_stack(args, split, folds):
    out = args.stack_dir
    out.mkdir(parents=True, exist_ok=True)
    frame, x = read_oof(args.dirs, split, folds)
    names = args.model_names
    y = frame[TRUTH].to_numpy()
    clean = frame.SN_filter.eq(1).to_numpy()
    predictions = {}
    weights, importance, profiles = [], [], []

    # The meta-model for fold i never fits its own validation rows.
    for fold in [*folds, "full"]:
        val = frame.fold.eq(fold).to_numpy()
        train = clean & ~val
        with threadpool_limits(limits=args.jobs):
            models = fit_models(x[train], y[train], frame.id.to_numpy()[train], frame.fold.to_numpy()[train], args, names)
        for target, (reg, tree, local) in zip(TARGETS, models):
            weights.append(dict(fold=fold, target=target, intercept=reg.intercept_,
                                **dict(zip(names, reg.coef_))))
            for method, estimator in [("ridge_xgb", tree), ("kmeans_ridge_xgb", getattr(local, "correction", None))]:
                if estimator is not None:
                    importance.append(dict(method=method, fold=fold, target=target,
                                           **dict(zip(names, estimator.feature_importances_))))
        if fold == "full":
            joblib.dump(models, out / "models.joblib")
        else:
            joblib.dump(models, out / f"fold_{fold}.joblib")
            for name, values in predict_stack(models, x[val]).items():
                if name not in predictions:
                    predictions[name] = np.full_like(y, np.nan)
                predictions[name][val] = values
        check = clean & val
        profiles.extend(cluster_report(fold, models, x[check], y[check],
                                       predictions["ridge"][check], predictions["kmeans_ridge"][check]))
    if not all(np.isfinite(p).all() for p in predictions.values()):
        raise ValueError("Nonfinite stacked predictions")
    analyze(frame, x, predictions, out, names)
    pd.DataFrame(profiles).to_csv(out / "clusters.csv", index=False)
    pd.DataFrame(weights).to_csv(out / "ridge_weights.csv", index=False)
    pd.DataFrame(importance).to_csv(out / "xgb_importance.csv", index=False)
    frame[TARGETS] = predictions[args.method]
    frame.to_csv(out / "oof.csv", index=False)
    split.to_csv(out / "splits.csv", index=False)
    info = dict(ensemble=args.ensemble, method=args.method, features=args.features, clusters=args.clusters, stack_id=uuid4().hex,
                models={k: str(p.resolve()) for k, p in args.dirs.items()}, names=names,
                targets=TARGETS, folds=folds, holdout=args.holdout, seed=args.seed,
                ridge_alpha=args.ridge_alpha,
                xgb={k: models[0][1].get_params()[k] for k in ("n_estimators", "max_depth", "learning_rate", "min_child_weight", "reg_lambda")})
    (out / "config.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    return info
