"""Command-line entry point for model training, fitting and prediction."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from dataloader import make_splits, read_records, train_splits
from model.pretrain import head_name, resolve_head, load_ensemble
from stacking import METHODS, fit_stack

DEFAULT_HEADS = ("model.linear", "model.cnn", "model.gnn")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def parse_object(text):
    value = json.loads(text)
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return value


def serialize(value):
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, dict):
        return {str(k): serialize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serialize(v) for v in value]
    return value


def arguments(default_stage="all"):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--stage", choices=["train", "fit", "predict", "all"],
                   default=default_stage, help="Run one stage or the full pipeline")
    p.add_argument("--output-dir", type=Path, default=Path("runs/kmeans_ridge"), help="Experiment root")
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--output-dir", type=Path, default=Path("runs/kmeans_ridge"))
    root = pre.parse_known_args()[0].output_dir
    saved = read_json(root / "run.json")

    models = p.add_argument_group("models")
    models.add_argument("--heads", nargs="+", default=list(DEFAULT_HEADS),
                        help="Python modules or .py files implementing Model(in_dim=...)")
    models.add_argument("--head-dirs", nargs="+", type=Path, help="Directory per head, same order as --heads")
    models.add_argument("--head-options", type=parse_object, default={},
                        help="JSON object mapping a head module/file to its constructor options")
    models.add_argument("--features", choices=["concat", "ribo", "ernie"], default="concat")
    models.add_argument("--ensemble-models", nargs="+", help="Subset of --heads to fit")
    models.add_argument("--ensemble", default="model.ensemble.kmeans_ridge",
                        help="Ensemble head module or .py file")

    paths = p.add_argument_group("input and output paths")
    paths.add_argument("--data-dir", type=Path, default=Path("raw"))
    paths.add_argument("--ernie-dir", type=Path, default=Path("cache/ernie"))
    paths.add_argument("--weight-file", type=Path, default=Path("weights/RibonanzaNet.pt"))
    paths.add_argument("--stack-dir", type=Path, default=root / "stack")
    paths.add_argument("--submission", type=Path, default=root / "submission.csv")

    net = p.add_argument_group("training")
    net.add_argument("--seed", type=int, default=42)
    net.add_argument("--holdout", type=int, choices=range(5))
    net.add_argument("--epochs", type=int, default=25)
    net.add_argument("--freeze-epochs", type=int, default=3)
    net.add_argument("--patience", type=int, default=6)
    net.add_argument("--batch-size", type=int, default=4)
    net.add_argument("--accum", type=int, default=4)
    net.add_argument("--warmup-lr", type=float, default=1e-3)
    net.add_argument("--encoder-lr", type=float, default=1e-5)
    net.add_argument("--head-lr", type=float, default=1e-4)
    net.add_argument("--num-workers", type=int, default=0)
    net.add_argument("--inference-batch", type=int, default=4)
    net.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    stack = p.add_argument_group("stacking")
    stack.add_argument("--clusters", type=int, default=4)
    stack.add_argument("--ridge-alpha", type=float, default=10.)
    stack.add_argument("--trees", type=int, default=150)
    stack.add_argument("--depth", type=int, default=3)
    stack.add_argument("--learning-rate", type=float, default=.03)
    stack.add_argument("--min-child-weight", type=float, default=50.)
    stack.add_argument("--reg-lambda", type=float, default=10.)
    stack.add_argument("--jobs", type=int, default=4)

    p.set_defaults(**saved)
    a = p.parse_args()
    a.stack_dir = a.stack_dir or root / "stack"
    a.submission = a.submission or root / "submission.csv"
    saved_dirs = {resolve_head(k): Path(v) for k, v in saved.get("head_dir_map", {}).items()}
    a.head_options = {resolve_head(k): v for k, v in (a.head_options or {}).items()}
    a.ensemble_models = [resolve_head(h) for h in a.ensemble_models] if a.ensemble_models else None
    a.heads = [resolve_head(h) for h in (a.heads or DEFAULT_HEADS)]
    if len(a.heads) != len(set(a.heads)):
        p.error("Each head may appear only once")

    meta = read_json(a.stack_dir / "config.json") if a.stage == "predict" else {}
    if a.stage == "predict":
        if not meta:
            raise FileNotFoundError(f"Run fit first. No config in {a.stack_dir}")
        a.heads = list(meta["models"])
        a.features = meta["features"]
        a.ensemble = meta["ensemble"]
        a.holdout = meta.get("holdout", a.holdout)
        a.model_names = meta.get("names", [head_name(h) for h in meta["models"]])
        a.dirs = {h: Path(v) for h, v in meta["models"].items()}
        if a.head_dirs:
            if len(a.head_dirs) != len(a.dirs):
                p.error("Give one --head-dirs entry per ensemble model")
            a.dirs = dict(zip(a.dirs, a.head_dirs))
        a.ensemble_models = None
        a.head_dir_map = {**saved_dirs, **a.dirs}
    else:
        a.features = a.features or saved.get("features", "concat")
        a.ensemble = a.ensemble or "model.ensemble.kmeans_ridge"
        if a.head_dirs:
            if len(a.head_dirs) != len(a.heads):
                p.error("Give one --head-dirs entry per head")
            a.head_dir_map = {**saved_dirs, **dict(zip(a.heads, a.head_dirs))}
        else:
            a.head_dir_map = {**saved_dirs}
            for head in a.heads:
                a.head_dir_map.setdefault(head, root / head_name(head))
        a.model_names = [head_name(h) for h in a.heads]
        if a.ensemble_models:
            if len(a.ensemble_models) != len(set(a.ensemble_models)) or not set(a.ensemble_models) <= set(a.heads):
                p.error("--ensemble-models must be a subset of --heads")
        a.dirs = {h: a.head_dir_map[h] for h in a.heads}

    if len(set(a.model_names)) != len(a.model_names):
        p.error("Head names must be unique")
    outputs = [*a.dirs.values(), a.stack_dir, a.submission]
    if len(set(p.resolve() for p in outputs)) != len(outputs):
        p.error("Use different head, stack and prediction destinations")
    if min(a.clusters, a.batch_size, a.accum, a.epochs, a.inference_batch, a.trees,
           a.depth, a.jobs) < 1 or a.ridge_alpha < 0 or a.freeze_epochs < 0:
        p.error("Check model, training and ensemble counts")
    a.amp = a.device.startswith("cuda")
    a.quality = "q1"
    a.ensemble_module = load_ensemble(a.ensemble)
    a.method = a.ensemble_module.METHOD
    a.chain_xgb = a.method == "kmeans_ridge_xgb"
    if a.method not in METHODS:
        p.error(f"Ensemble head METHOD must be one of {METHODS}")
    config = serialize({k: v for k, v in vars(a).items()
                        if k not in ("stage", "output_dir", "device", "head_dirs", "ensemble_module",
                                     "ensemble_models", "dirs", "model_names")})
    return a, config, meta


def training_split(a, rows):
    split = None
    for head, root in a.dirs.items():
        if not (root / "splits.csv").is_file() and a.stage in ("train", "all"):
            continue
        part = train_splits(rows, root)
        if not part.SN_filter.eq([r["SN_filter"] for r in rows]).all():
            raise ValueError(f"SN_filter differs in {root}")
        if "cluster" in part and part.groupby("cluster").fold.nunique().max() > 1:
            raise ValueError(f"A similarity cluster spans several folds in {root}")
        if split is not None and not split.fold.equals(part.fold):
            raise ValueError("All heads must use identical RNA folds")
        split = part
        cfg = read_json(root / "config.json")
        if cfg and (cfg["head"] != head or cfg["features"] != a.features or cfg.get("holdout") != a.holdout
                    or cfg.get("seed", a.seed) != a.seed or cfg.get("head_options", {}) != a.head_options.get(head, {})):
            raise ValueError(f"Wrong head, features or options at {root}")
    return make_splits(rows, a.seed) if split is None else split


def check_splits(args):
    expected = pd.read_csv(args.stack_dir / "splits.csv").set_index("id").fold.sort_index()
    for root in args.dirs.values():
        actual = pd.read_csv(root / "splits.csv").set_index("id").fold.sort_index()
        if not expected.equals(actual):
            raise ValueError(f"Split mismatch in {root}")


def main(default_stage="all"):
    a, config, meta = arguments(default_stage)
    from predict import generate
    from train import train_models
    stage = a.stage
    folds = meta.get("folds") if stage == "predict" else [i for i in range(5) if i != a.holdout]
    print(f"{stage} | {a.features} | heads={a.heads} | ensemble={a.method}")
    print(f"stack={a.stack_dir} | output={a.submission}", flush=True)
    rows = read_records(a.data_dir / "train.json") if stage in ("train", "fit", "all") else None
    split = None
    if stage in ("train", "all"):
        a.dirs = {h: a.head_dir_map[h] for h in a.heads}
        split = training_split(a, rows)
        train_models(a, rows, split, folds)
    if stage in ("fit", "all"):
        heads = a.ensemble_models or a.heads
        a.dirs = {h: a.head_dir_map[h] for h in heads}
        a.model_names = [head_name(h) for h in heads]
        if split is None:
            split = training_split(a, rows)
        meta = fit_stack(a, split, folds)
    if stage in ("predict", "all"):
        if not meta:
            raise FileNotFoundError(f"Run fit first. No config in {a.stack_dir}")
        if stage == "predict":
            check_splits(a)
        a.stack_id = meta["stack_id"]
        generate(a, folds)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "run.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
