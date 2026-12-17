"""Predict test RNAs with the fitted ensemble."""
import joblib
import numpy as np
import pandas as pd
import torch

from dataloader import TARGETS, read_records, test_loaders, to_device
from model.pretrain import Regressor
from stacking import TRUTH, analyze, predict_stack


def load_model(path, args, head):
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = state["config"]
    if config["features"] != args.features or config["head"] != head:
        raise ValueError(f"Checkpoint head or feature mismatch at {path}")
    model = Regressor(head, args.features, head_options=config.get("head_options"))
    model.load_state_dict(state["model"])
    cache = args.ernie_dir if model.cached else None
    return model.to(args.device).eval(), cache


@torch.inference_mode()
def infer(path, rows, args, head):
    model, cache = load_model(path, args, head)
    predictions = {}
    for loader in test_loaders(rows, args.inference_batch, cache, args.data_dir, model.relations or ()):
        for batch in loader:
            with torch.autocast("cuda", enabled=args.amp):
                pred = model(to_device(batch, args.device)).float().cpu()
            if not torch.isfinite(pred).all():
                raise ValueError(f"Nonfinite predictions from {path}")
            predictions.update(zip(batch["id"], pred.numpy()))
    return predictions


def submission(args, rows, values, path):
    ids = [f"{r['id']}_{i}" for r in rows for i in range(r["seq_length"])]
    pred = pd.DataFrame(values, index=ids, columns=TARGETS)
    template = pd.read_csv(args.data_dir / "sample_submission.csv")
    template[TARGETS] = pred.loc[template.id_seqpos].to_numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    template.to_csv(path, index=False, float_format="%.9g")
    print(f"Saved {path}")


def inference_rows(rows):
    return [{k: r[k] for k in ("id", "sequence", "structure", "seq_length")} for r in rows]


def holdout_rows(args):
    if args.holdout is None:
        return []
    split = pd.read_csv(args.stack_dir / "splits.csv")
    ids = set(split.loc[split.fold == args.holdout, "id"])
    return [r for r in read_records(args.data_dir / "train.json") if r["id"] in ids]


def score_holdout(args, rows, results):
    frame = pd.DataFrame({"id": np.repeat([r["id"] for r in rows], 68),
                          "seqpos": np.tile(np.arange(68), len(rows)),
                          "SN_filter": np.repeat([r["SN_filter"] for r in rows], 68),
                          "fold": args.holdout})
    frame[TRUTH] = np.concatenate([np.array([r[t] for t in TARGETS]).T for r in rows])
    x = np.mean([item[0] for item in results], axis=0)
    predictions = {name: np.mean([p[name] for _, p in results], axis=0) for name in results[0][1]}
    out = args.output_dir / "holdout"
    out.mkdir(exist_ok=True)
    analyze(frame, x, predictions, out, args.model_names)
    frame[TARGETS] = predictions[args.method]
    frame.to_csv(out / "predictions.csv", index=False)


def generate(args, folds):
    test = read_records(args.data_dir / "test.json")
    held = holdout_rows(args)
    inputs = test + inference_rows(held)
    final = joblib.load(args.stack_dir / "models.joblib")
    outputs, results = [], []
    for fold in folds:
        print(f"Predicting fold {fold}", flush=True)
        base = {head: infer(root / f"fold_{fold}" / "best.pt", inputs, args, head)
                for head, root in args.dirs.items()}
        x = np.stack([np.concatenate([base[h][r["id"]] for r in test]) for h in args.dirs], axis=-1)
        if held:
            hx = np.stack([np.concatenate([base[h][r["id"]][:68] for r in held]) for h in args.dirs], axis=-1)
            results.append((hx, predict_stack(final, hx)))
        outputs.append(predict_stack(final, x, args.method))
    if held:
        score_holdout(args, held, results)
    submission(args, test, np.mean(outputs, axis=0), args.submission)


if __name__ == "__main__":
    from run import main
    main("predict")
